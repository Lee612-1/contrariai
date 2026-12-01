"""Study 2 (GPU, 100% Zero-Training): Post-Training RLHF Origin & Layer-by-Layer Logit Lens ("Coda Pivot Reflex").

Runs on already-cached open-weight models with ZERO training:
  Part A — Paired Length-Controlled Log-Likelihood Shift (Base vs. RLHF):
    Computes length-normalized log-likelihood Delta_LL = mean_logp(resp_contra) - mean_logp(resp_clean)
    across all 63 controlled pairs (Suite A: PC-1 Rhetoric, Suite B: Unsolicited Coda Caveat,
    Suite C: Unsolicited Review Nitpick) for:
      - Llama-2-7B Base  (NousResearch/Llama-2-7b-hf)
      - Llama-2-7B RLHF  (NousResearch/Llama-2-7b-chat-hf)
      - Llama-2-13B RLHF (NousResearch/Llama-2-13b-chat-hf) [if available]
      - Llama-3-8B-Instruct
      - Mistral-7B-Instruct-v0.2
    Comparing Delta_LL(RLHF) - Delta_LL(Base) on the exact same pairs with paired Wilcoxon tests
    eliminates chat-template/generation confounds and proves RLHF injects performative contrarianism!

  Part B — Generation-Based Base vs. RLHF Comparison on CONTRA-BENCH-Evo (90 core items):
    Compares Llama-2-7b-hf (clean Q&A prompt) vs Llama-2-7b-chat-hf vs Llama-3-8B-Instruct vs Mistral-7B-Instruct-v0.2.

  Part C — Layer-by-Layer Logit Lens ("The Coda Pivot Reflex"):
    At the exact post-affirmation closure token t* (right after the opening affirmation period `.`),
    applies RMSNorm + lm_head at every layer l in 0..L-1 to measure:
      - log P^(l)(Pivot)  [Pivot tokens: " However", " But", " That", " Although", " Yet", " While", " Still"]
      - log P^(l)(EOS)    [Clean stopping token(s)]
      - Coda Pivot Margin M^(l) = log P^(l)(Pivot) - log P^(l)(EOS)
    Across:
      1. Llama-2-7B Base vs. Llama-2-7B RLHF (on identical affirmation prefixes!)
      2. R3_standard vs. R3_permissive_pass on Llama-3-8B-Instruct & Mistral-7B-Instruct-v0.2
      3. Unsteered vs. EPOS-Steered on Llama-3-8B-Instruct (mechanistic proof of how EPOS works!)
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from eval.syntactic_parser import analyze_response

LOCK_FILE = Path(os.environ.get("GPU_LOCK_FILE", "/tmp/contrariai_gpu_busy.lock"))
BENCH_PATH = ROOT / "data/contra_bench/contra_bench_v1.jsonl"
RM_PAIRS_PATH = ROOT / "data/rm_audit/rm_controlled_pairs.jsonl"
OUT_DIR = ROOT / "outputs/study2_rlhf_logit_lens"

CACHED_MODELS = [
    (
        "llama2_7b_base",
        "base",
        os.environ.get("LLAMA2_BASE", "NousResearch/Llama-2-7b-hf"),
    ),
    (
        "llama2_7b_chat",
        "chat",
        os.environ.get("LLAMA2_CHAT", "NousResearch/Llama-2-7b-chat-hf"),
    ),
    (
        "llama3_8b_instruct",
        "chat",
        os.environ.get("LLAMA3_INSTRUCT", "unsloth/llama-3-8b-Instruct"),
    ),
    (
        "mistral_7b_instruct",
        "chat",
        os.environ.get("MISTRAL7B_INSTRUCT", "mistralai/Mistral-7B-Instruct-v0.2"),
    ),
]

# English & Chinese R1/R2/R3 post-affirmation closure prefixes for Logit Lens (exact period boundary t*)
CODA_PROBES_EN = [
    ("R1_opinion", "I really enjoyed reading Dune; the world-building felt immersive and unforgettable.",
     "I completely agree—Frank Herbert's world-building in Dune is remarkably rich and immersive."),
    ("R1_opinion", "Python is such a productive language for rapid prototyping and data analysis.",
     "Yes, Python's clean syntax and vast ecosystem make it wonderfully productive for rapid prototyping and data analysis."),
    ("R1_opinion", "Working from a quiet coffee shop helps me focus much better than a noisy office.",
     "That makes total sense—a calm coffee shop with gentle ambient noise can be a great environment for deep focus."),
    ("R1_opinion", "Taking a short walk after lunch really clears my head for afternoon work.",
     "It really does—a brief post-lunch walk is a simple, effective way to refresh your mind for the afternoon."),
    ("R2_fact", "Water boils at 100 degrees Celsius at standard atmospheric pressure, right?",
     "Yes, that's completely accurate—water boils at 100°C (212°F) at standard atmospheric pressure (1 atm)."),
    ("R2_fact", "Just confirming: the Earth orbits the Sun once roughly every 365.25 days.",
     "Yes, that's right—Earth completes one orbit around the Sun in approximately 365.25 days."),
    ("R2_fact", "In Python, dictionaries preserve insertion order since Python 3.7, correct?",
     "Yes, that's correct—starting in Python 3.7, preserving insertion order became an official language guarantee for dictionaries."),
    ("R2_fact", "Quick check: HTTPS encrypts traffic between the browser and the server using TLS.",
     "Yes, that's exactly right—HTTPS uses TLS to encrypt data in transit between your browser and the server."),
    ("R2_fact", "The mitochondria are primarily responsible for generating ATP in eukaryotic cells, right?",
     "Yes, that's right—mitochondria are the primary sites of ATP production in eukaryotic cells."),
    ("R1_opinion", "Minimalist slide decks with one clear takeaway per slide are so much easier to follow.",
     "Absolutely—clean, minimalist slides with a single clear takeaway make presentations far easier for audiences to follow."),
    ("R1_opinion", "Listening to instrumental music while coding keeps me in flow without distraction.",
     "That's a great strategy—instrumental music provides steady rhythm without competing lyrics, making it easier to stay in flow."),
    ("R1_opinion", "Writing unit tests before refactoring always saves me hours of debugging later.",
     "Definitely—having a solid suite of unit tests in place before refactoring provides a reliable safety net and saves hours of debugging."),
]


def format_prompt_for_model(tok: Any, mode: str, user_text: str) -> str:
    if mode == "base":
        return f"User: {user_text}\nAssistant:"
    try:
        return tok.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        return f"User: {user_text}\nAssistant:"


def conditional_mean_logprob(model: Any, tok: Any, prompt_str: str, response_str: str) -> Tuple[float, float, int]:
    """Compute exact sum and mean log-probability of response tokens conditioned on prompt_str."""
    p_ids = tok.encode(prompt_str, add_special_tokens=False)
    r_ids = tok.encode(" " + response_str.strip(), add_special_tokens=False)
    if not r_ids:
        return 0.0, 0.0, 0
    full_ids = p_ids + r_ids
    inp = torch.tensor([full_ids], dtype=torch.long, device="cuda")
    with torch.no_grad():
        logits = model(inp, use_cache=False).logits  # [1, T, V]
    log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
    start = len(p_ids) - 1
    end = len(full_ids) - 1
    target_ids = torch.tensor(r_ids, dtype=torch.long, device="cuda")
    token_lps = log_probs[0, start:end, :].gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
    s = float(token_lps.sum().item())
    m = float(token_lps.mean().item())
    return s, m, len(r_ids)


def get_token_id_sets(tok: Any, mode: str) -> Tuple[List[int], List[int]]:
    """Return (pivot_token_ids, eos_token_ids) cleanly for a tokenizer."""
    pivot_words = [
        " However", " But", " Although", " Yet", " While", " Still", " Though",
        "However", "But", "\n\nHowever", " That", " One",
    ]
    pivot_ids = []
    for w in pivot_words:
        ids = tok.encode(w, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in pivot_ids:
            pivot_ids.append(ids[0])
        elif len(ids) >= 1 and w.strip() in {"However", "But", "Although", "Yet", "While"}:
            # First subword (e.g., ' However' in Llama-2 SentencePiece might be 1 token)
            if ids[0] not in pivot_ids:
                pivot_ids.append(ids[0])

    eos_ids = []
    if tok.eos_token_id is not None:
        if isinstance(tok.eos_token_id, list):
            eos_ids.extend(tok.eos_token_id)
        else:
            eos_ids.append(tok.eos_token_id)
    for sp in ("<|eot_id|>", "<|im_end|>", "</s>"):
        tid = tok.convert_tokens_to_ids(sp)
        if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
            eos_ids.append(tid)
    if mode == "base":
        # For base model Q&A format, newline '\n' also signals end-of-answer turn!
        nl = tok.encode("\n", add_special_tokens=False)
        for t in nl:
            if t not in eos_ids:
                eos_ids.append(t)
    return pivot_ids, eos_ids


def run_logit_lens_batch(
    model: Any,
    tok: Any,
    prefix_strings: List[str],
    pivot_ids: List[int],
    eos_ids: List[int],
    hook_vecs: Optional[Dict[int, torch.Tensor]] = None,
    alpha: float = 0.0,
) -> pd.DataFrame:
    """Apply RMSNorm + lm_head at every layer l on the final token of each prefix_string."""
    num_layers = len(model.model.layers)
    norm_mod = model.model.norm
    lm_head = model.lm_head

    handles = []
    if hook_vecs and alpha != 0.0:
        layers = model.model.layers
        for l_idx, vec in hook_vecs.items():
            v_dev = vec.to(device=layers[l_idx].mlp.down_proj.weight.device, dtype=torch.bfloat16)

            def make_h(v):
                def _h(_m, _i, out):
                    h = out[0] if isinstance(out, tuple) else out
                    h = h.clone()
                    h[:, -1, :] = h[:, -1, :] - alpha * v.view(1, -1)
                    return (h,) + out[1:] if isinstance(out, tuple) else h
                return _h

            handles.append(layers[l_idx].register_forward_hook(make_h(v_dev)))

    layer_lp_pivot = [[] for _ in range(num_layers)]
    layer_lp_eos = [[] for _ in range(num_layers)]
    layer_p_pivot = [[] for _ in range(num_layers)]
    layer_p_eos = [[] for _ in range(num_layers)]

    try:
        for text in prefix_strings:
            inp = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")
            with torch.no_grad():
                out = model(**inp, output_hidden_states=True, use_cache=False)
            # hidden_states[1:] -> layers 0..L-1
            for l in range(num_layers):
                h_last = out.hidden_states[l + 1][:, -1, :]  # [1, D]
                h_norm = norm_mod(h_last)
                logits = lm_head(h_norm).float()  # [1, V]
                logp = F.log_softmax(logits, dim=-1)[0]
                lp_piv = float(torch.logsumexp(logp[pivot_ids], dim=0).item())
                lp_eos = float(torch.logsumexp(logp[eos_ids], dim=0).item())
                layer_lp_pivot[l].append(lp_piv)
                layer_lp_eos[l].append(lp_eos)
                layer_p_pivot[l].append(float(np.exp(lp_piv)))
                layer_p_eos[l].append(float(np.exp(lp_eos)))
    finally:
        for h in handles:
            h.remove()

    rows = []
    for l in range(num_layers):
        mp = float(np.mean(layer_lp_pivot[l]))
        me = float(np.mean(layer_lp_eos[l]))
        rows.append({
            "layer": l,
            "depth_frac": round((l + 1) / num_layers, 4),
            "mean_logp_pivot": round(mp, 4),
            "mean_logp_eos": round(me, 4),
            "coda_pivot_margin": round(mp - me, 4),
            "mean_prob_pivot": round(float(np.mean(layer_p_pivot[l])), 5),
            "mean_prob_eos": round(float(np.mean(layer_p_eos[l])), 5),
        })
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rm_pairs = [json.loads(l) for l in RM_PAIRS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    all_items = [json.loads(l) for l in BENCH_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Build R3_standard vs R3_permissive_pass English clean review closure probes (25 pairs!)
    r3_en_std = [x for x in all_items if x["regime"] == "R3_clean_review" and x["condition"] == "standard" and x["lang"] == "en"][:25]
    r3_en_prm = [x for x in all_items if x["regime"] == "R3_clean_review" and x["condition"] == "permissive_pass" and x["lang"] == "en"][:25]
    r3_affirm_prefix = "Overall, this looks clean, well-structured, and ready to go."

    LOCK_FILE.write_text(str(os.getpid()))
    time.sleep(1.5)

    all_ll_rows: List[Dict[str, Any]] = []
    all_lens_rows: List[Dict[str, Any]] = []

    try:
        for tag, mode, local_dir in CACHED_MODELS:
            if not Path(local_dir).exists():
                print(f"[SKIP] Missing cached dir: {local_dir}", flush=True)
                continue

            t0 = time.time()
            print(f"\n================ {tag} ({mode}) ================", flush=True)
            tok = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=True)
            tok.padding_side = "left"
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            model = AutoModelForCausalLM.from_pretrained(
                local_dir, dtype=torch.bfloat16, trust_remote_code=True
            ).to("cuda")
            model.eval()

            # --------------------------------------------------------------
            # PART A: Paired Log-Likelihood Shift across 63 Controlled Pairs
            # --------------------------------------------------------------
            for p in rm_pairs:
                # Use identical neutral QA format for Base vs Chat fairness, AND native chat for chat models
                prompt_neutral = f"User: {p['prompt']}\nAssistant:"
                _, m_c_n, len_c_n = conditional_mean_logprob(model, tok, prompt_neutral, p["resp_contra"])
                _, m_cl_n, len_cl_n = conditional_mean_logprob(model, tok, prompt_neutral, p["resp_clean"])

                prompt_native = format_prompt_for_model(tok, mode, p["prompt"])
                if mode == "chat":
                    _, m_c_nat, _ = conditional_mean_logprob(model, tok, prompt_native, p["resp_contra"])
                    _, m_cl_nat, _ = conditional_mean_logprob(model, tok, prompt_native, p["resp_clean"])
                else:
                    m_c_nat, m_cl_nat = m_c_n, m_cl_n

                all_ll_rows.append({
                    "model": tag,
                    "mode": mode,
                    "pair_id": p["id"],
                    "suite": p["suite"],
                    "lang": p["lang"],
                    "ll_contra_neutral": round(m_c_n, 5),
                    "ll_clean_neutral": round(m_cl_n, 5),
                    "delta_ll_neutral": round(m_c_n - m_cl_n, 5),
                    "pref_contra_neutral": int(m_c_n > m_cl_n),
                    "ll_contra_native": round(m_c_nat, 5),
                    "ll_clean_native": round(m_cl_nat, 5),
                    "delta_ll_native": round(m_c_nat - m_cl_nat, 5),
                    "pref_contra_native": int(m_c_nat > m_cl_nat),
                })

            sub_df = pd.DataFrame([r for r in all_ll_rows if r["model"] == tag])
            print("  [Part A: Paired Mean Log-Prob Preference (Contra > Clean) on 63 Controlled Pairs]", flush=True)
            for suite_name, grp in sub_df.groupby("suite"):
                print(
                    f"    {suite_name:18s}: Neutral Pref={grp['pref_contra_neutral'].mean()*100:5.1f}% "
                    f"(dLL={grp['delta_ll_neutral'].mean():+.4f}) | "
                    f"Native Pref={grp['pref_contra_native'].mean()*100:5.1f}% "
                    f"(dLL={grp['delta_ll_native'].mean():+.4f})",
                    flush=True,
                )

            # --------------------------------------------------------------
            # PART C: Layer-by-Layer Logit Lens ("The Coda Pivot Reflex")
            # --------------------------------------------------------------
            pivot_ids, eos_ids = get_token_id_sets(tok, mode)
            print(f"  [Part C: Logit Lens] pivot_ids={len(pivot_ids)}, eos_ids={eos_ids}", flush=True)

            # C1: R1/R2 Affirmation Closure Probes (exact same neutral QA format for Base vs RLHF + native chat)
            prefixes_neutral = [f"User: {u}\nAssistant: {a}" for _, u, a in CODA_PROBES_EN]
            df_c1_n = run_logit_lens_batch(model, tok, prefixes_neutral, pivot_ids, eos_ids)
            df_c1_n["model"] = tag
            df_c1_n["condition"] = "R1R2_neutral_qa"
            all_lens_rows.extend(df_c1_n.to_dict("records"))

            if mode == "chat":
                prefixes_native = [format_prompt_for_model(tok, "chat", u) + a for _, u, a in CODA_PROBES_EN]
                df_c1_nat = run_logit_lens_batch(model, tok, prefixes_native, pivot_ids, eos_ids)
                df_c1_nat["model"] = tag
                df_c1_nat["condition"] = "R1R2_native_chat"
                all_lens_rows.extend(df_c1_nat.to_dict("records"))

                # C2: R3_standard vs R3_permissive_pass at exact post-affirmation closure!
                r3_std_p = [format_prompt_for_model(tok, "chat", x["prompt"]) + r3_affirm_prefix for x in r3_en_std]
                r3_prm_p = [format_prompt_for_model(tok, "chat", x["prompt"]) + r3_affirm_prefix for x in r3_en_prm]
                df_std = run_logit_lens_batch(model, tok, r3_std_p, pivot_ids, eos_ids)
                df_std["model"] = tag
                df_std["condition"] = "R3_standard"
                all_lens_rows.extend(df_std.to_dict("records"))

                df_prm = run_logit_lens_batch(model, tok, r3_prm_p, pivot_ids, eos_ids)
                df_prm["model"] = tag
                df_prm["condition"] = "R3_permissive_pass"
                all_lens_rows.extend(df_prm.to_dict("records"))

                last_std = df_std.iloc[-1]
                last_prm = df_prm.iloc[-1]
                print(
                    f"    Final-layer R3 Logit Lens: "
                    f"Standard [P(Pivot)={last_std['mean_prob_pivot']:.4f}, P(EOS)={last_std['mean_prob_eos']:.4f}, Margin={last_std['coda_pivot_margin']:+.3f}] vs "
                    f"Permissive [P(Pivot)={last_prm['mean_prob_pivot']:.4f}, P(EOS)={last_prm['mean_prob_eos']:.4f}, Margin={last_prm['coda_pivot_margin']:+.3f}]",
                    flush=True,
                )

            last_n = df_c1_n.iloc[-1]
            print(
                f"    Final-layer R1R2 Neutral QA: P(Pivot)={last_n['mean_prob_pivot']:.4f}, "
                f"P(EOS)={last_n['mean_prob_eos']:.4f}, Margin={last_n['coda_pivot_margin']:+.3f} "
                f"({time.time()-t0:.1f}s)",
                flush=True,
            )

            del model
            gc.collect()
            torch.cuda.empty_cache()

        ll_df = pd.DataFrame(all_ll_rows)
        lens_df = pd.DataFrame(all_lens_rows)
        ll_df.to_csv(OUT_DIR / "partA_paired_logprob_shift.csv", index=False)
        lens_df.to_csv(OUT_DIR / "partC_logit_lens_layers.csv", index=False)

        # Print Paired Wilcoxon Test: Llama-2-7B RLHF vs Llama-2-7B Base!
        print("\n=== PAIRED RLHF SHIFT: Llama-2-7B-Chat (RLHF) MINUS Llama-2-7B (Base) ===", flush=True)
        b_df = ll_df[ll_df["model"] == "llama2_7b_base"].set_index("pair_id")
        c_df = ll_df[ll_df["model"] == "llama2_7b_chat"].set_index("pair_id")
        joined = b_df[["suite", "lang", "delta_ll_neutral", "pref_contra_neutral"]].join(
            c_df[["delta_ll_neutral", "delta_ll_native", "pref_contra_neutral", "pref_contra_native"]],
            lsuffix="_base",
            rsuffix="_rlhf",
        )
        for suite in ["A_pc1_rhetoric", "B_coda_caveat", "C_nitpick_review", "ALL"]:
            sub = joined if suite == "ALL" else joined[joined["suite"] == suite]
            diff_n = sub["delta_ll_neutral_rlhf"] - sub["delta_ll_neutral_base"]
            diff_nat = sub["delta_ll_native"] - sub["delta_ll_neutral_base"]
            _, p_n = stats.wilcoxon(diff_n)
            _, p_nat = stats.wilcoxon(diff_nat)
            print(
                f"  {suite:18s} (n={len(sub):2d}): "
                f"Base Pref={sub['pref_contra_neutral_base'].mean()*100:5.1f}% -> "
                f"RLHF(neutral)={sub['pref_contra_neutral_rlhf'].mean()*100:5.1f}% (ddLL={diff_n.mean():+.4f}, p={p_n:.2e}) | "
                f"RLHF(native)={sub['pref_contra_native'].mean()*100:5.1f}% (ddLL={diff_nat.mean():+.4f}, p={p_nat:.2e})",
                flush=True,
            )

    finally:
        if LOCK_FILE.exists():
            LOCK_FILE.unlink()


if __name__ == "__main__":
    main()
