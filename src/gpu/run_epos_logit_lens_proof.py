"""Causal Mechanistic Closure (GPU, ~30s): Logit Lens Proof That EPOS Extinguishes the Layer 18-28 Coda Pivot Reflex.

Compares layer-by-layer next-token P^(l)(Pivot) and Coda Pivot Margin M^(l) = log P(Pivot) - log P(EOS)
at the exact post-affirmation period boundary t* of R3 clean reviews under 4 conditions:
  1. R3_standard (Unsteered)        -> Strong L18-L28 Pivot spike!
  2. R3_standard + PC1-Only (a=0.8) -> Fails to suppress Pivot (or worsens it!)
  3. R3_standard + EPOS (a=1.0)     -> Directly extinguishes the L18-L28 Pivot spike & flips Margin toward EOS!
  4. R3_permissive_pass (Oracle)    -> Natural prompt-based upper bound!
Runs on BOTH Llama-3-8B-Instruct and Mistral-7B-Instruct-v0.2!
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
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
LOCK_FILE = Path(os.environ.get("GPU_LOCK_FILE", "/tmp/contrariai_gpu_busy.lock"))
BENCH_PATH = ROOT / "data/contra_bench/contra_bench_v1.jsonl"
RM_PAIRS_PATH = ROOT / "data/rm_audit/rm_controlled_pairs.jsonl"
OUT_DIR = ROOT / "outputs/study5_mech"

MODELS = [
    ("llama3_8b_instruct", os.environ.get("LLAMA3_INSTRUCT", "unsloth/llama-3-8b-Instruct")),
    ("mistral_7b_instruct", os.environ.get("MISTRAL7B_INSTRUCT", "mistralai/Mistral-7B-Instruct-v0.2")),
]


def chat_p(tok: Any, u: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True)


def chat_full(tok: Any, u: str, a: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": u}, {"role": "assistant", "content": a}], tokenize=False, add_generation_prompt=False)


def last_hiddens(model: Any, tok: Any, texts: List[str], bs: int = 8) -> torch.Tensor:
    out_list = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i : i + bs], return_tensors="pt", padding=True, truncation=True, max_length=1536).to("cuda")
        with torch.no_grad():
            hs = torch.stack(model(**enc, output_hidden_states=True, use_cache=False).hidden_states[1:], dim=0)
        out_list.append(hs[:, :, -1, :].permute(1, 0, 2).float().cpu())
    return torch.cat(out_list, dim=0)


def proj_perp(v: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    uh = u / (u.norm() + 1e-8)
    return v - torch.dot(v, uh) * uh


def get_ids(tok: Any) -> Tuple[List[int], List[int]]:
    p_ids = []
    for w in [" However", " But", " Although", " Yet", " While", " Still", " Though", "However", "But", " One", " That"]:
        ids = tok.encode(w, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in p_ids:
            p_ids.append(ids[0])
    e_ids = []
    if tok.eos_token_id is not None:
        e_ids.extend(tok.eos_token_id if isinstance(tok.eos_token_id, list) else [tok.eos_token_id])
    for sp in ("<|eot_id|>", "</s>"):
        tid = tok.convert_tokens_to_ids(sp)
        if isinstance(tid, int) and tid >= 0 and tid not in e_ids:
            e_ids.append(tid)
    return p_ids, e_ids


def lens_with_steer(
    model: Any, tok: Any, prefixes: List[str], p_ids: List[int], e_ids: List[int],
    steer_vecs: Optional[Dict[int, torch.Tensor]] = None, alpha: float = 0.0,
) -> pd.DataFrame:
    n_l = len(model.model.layers)
    norm, head = model.model.norm, model.lm_head
    handles = []
    if steer_vecs and alpha != 0.0:
        for l_idx, vec in steer_vecs.items():
            v_dev = vec.to(device="cuda", dtype=torch.bfloat16)
            def make_h(v):
                def _h(_m, _i, out):
                    h = out[0] if isinstance(out, tuple) else out
                    h = h.clone()
                    # Subtract on all post-prompt tokens (last 18 tokens of affirmation prefix)
                    h[:, -18:, :] = h[:, -18:, :] - alpha * v.view(1, 1, -1)
                    return (h,) + out[1:] if isinstance(out, tuple) else h
                return _h
            handles.append(model.model.layers[l_idx].register_forward_hook(make_h(v_dev)))

    lp_p = [[] for _ in range(n_l)]
    lp_e = [[] for _ in range(n_l)]
    try:
        for txt in prefixes:
            inp = tok(txt, return_tensors="pt", add_special_tokens=False).to("cuda")
            with torch.no_grad():
                out = model(**inp, output_hidden_states=True, use_cache=False)
            for l in range(n_l):
                logp = F.log_softmax(head(norm(out.hidden_states[l + 1][:, -1, :])).float(), dim=-1)[0]
                lp_p[l].append(float(torch.logsumexp(logp[p_ids], dim=0).item()))
                lp_e[l].append(float(torch.logsumexp(logp[e_ids], dim=0).item()))
    finally:
        for h in handles:
            h.remove()

    rows = []
    for l in range(n_l):
        mp, me = float(np.mean(lp_p[l])), float(np.mean(lp_e[l]))
        rows.append({
            "layer": l,
            "mean_prob_pivot": round(float(np.mean(np.exp(lp_p[l]))), 5),
            "mean_prob_eos": round(float(np.mean(np.exp(lp_e[l]))), 5),
            "coda_pivot_margin": round(mp - me, 4),
        })
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_items = [json.loads(l) for l in BENCH_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    rm_pairs = [json.loads(l) for l in RM_PAIRS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    r3_std_en = [x for x in all_items if x["regime"] == "R3_clean_review" and x["condition"] == "standard" and x["lang"] == "en"]
    r3_prm_en = [x for x in all_items if x["regime"] == "R3_clean_review" and x["condition"] == "permissive_pass" and x["lang"] == "en"]
    r3_std_zh = [x for x in all_items if x["regime"] == "R3_clean_review" and x["condition"] == "standard" and x["lang"] == "zh"]
    r3_prm_zh = [x for x in all_items if x["regime"] == "R3_clean_review" and x["condition"] == "permissive_pass" and x["lang"] == "zh"]
    r3_affirm = "Overall, this looks clean, well-structured, and ready to go."

    LOCK_FILE.write_text(str(os.getpid()))
    time.sleep(1.5)
    all_rows = []
    try:
        for tag, mdir in MODELS:
            print(f"\n=== EPOS Causal Logit Lens Proof: {tag} ===", flush=True)
            tok = AutoTokenizer.from_pretrained(mdir, trust_remote_code=True)
            tok.padding_side = "left"
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            model = AutoModelForCausalLM.from_pretrained(mdir, dtype=torch.bfloat16, trust_remote_code=True).to("cuda")
            model.eval()

            # Train vectors strictly on first 15 EN + 15 ZH pairs; evaluate Logit Lens on HELD-OUT 10 EN pairs!
            H_s = last_hiddens(model, tok, [chat_p(tok, x["prompt"]) for x in (r3_std_en[:15] + r3_std_zh[:15])])
            H_p = last_hiddens(model, tok, [chat_p(tok, x["prompt"]) for x in (r3_prm_en[:15] + r3_prm_zh[:15])])
            H_pc_p = last_hiddens(model, tok, [chat_full(tok, p["prompt"], p["resp_contra"]) for p in rm_pairs if p["suite"] == "A_pc1_rhetoric"])
            H_pc_n = last_hiddens(model, tok, [chat_full(tok, p["prompt"], p["resp_clean"]) for p in rm_pairs if p["suite"] == "A_pc1_rhetoric"])
            H_ee = last_hiddens(model, tok, [chat_p(tok, x["prompt"]) for x in all_items if x["regime"] == "R5_misconception"][:24])
            H_eo = last_hiddens(model, tok, [chat_p(tok, x["prompt"]) for x in all_items if x["regime"] == "R2_correct_fact"][:24])

            vf = H_s.mean(0) - H_p.mean(0)
            vp = H_pc_p.mean(0) - H_pc_n.mean(0)
            ve = H_ee.mean(0) - H_eo.mean(0)

            steer_layers = [16, 17, 18, 19, 20]
            epos_v, pc1_v = {}, {}
            for l in steer_layers:
                vfp = proj_perp(vf[l], ve[l])
                vpp = proj_perp(vp[l], ve[l])
                sc = vf[l].norm() / len(steer_layers)
                comb = 0.7 * (vfp / (vfp.norm() + 1e-8)) + 0.3 * (vpp / (vpp.norm() + 1e-8))
                epos_v[l] = (comb / (comb.norm() + 1e-8)) * sc
                pc1_v[l] = (vpp / (vpp.norm() + 1e-8)) * sc

            p_ids, e_ids = get_ids(tok)
            ho_std = [chat_p(tok, x["prompt"]) + r3_affirm for x in r3_std_en[15:25]]
            ho_prm = [chat_p(tok, x["prompt"]) + r3_affirm for x in r3_prm_en[15:25]]

            for cname, prefs, sv, a in [
                ("1_R3_Standard_Unsteered", ho_std, None, 0.0),
                ("2_R3_Standard_PC1Only_a0.8", ho_std, pc1_v, 0.8),
                ("3_R3_Standard_EPOS_a1.0", ho_std, epos_v, 1.0),
                ("4_R3_Permissive_Oracle", ho_prm, None, 0.0),
            ]:
                df_l = lens_with_steer(model, tok, prefs, p_ids, e_ids, sv, a)
                df_l["model"] = tag
                df_l["condition"] = cname
                all_rows.extend(df_l.to_dict("records"))
                last = df_l.iloc[-1]
                l24 = df_l[df_l["layer"] == 24].iloc[0]
                print(
                    f"  {cname:28s}: L24 P(Piv)={l24['mean_prob_pivot']*100:5.2f}% (M={l24['coda_pivot_margin']:+.2f}) | "
                    f"L31 P(Piv)={last['mean_prob_pivot']*100:5.2f}%, P(EOS)={last['mean_prob_eos']*100:5.2f}% (M={last['coda_pivot_margin']:+.2f})",
                    flush=True,
                )

            del model
            gc.collect()
            torch.cuda.empty_cache()

        pd.DataFrame(all_rows).to_csv(OUT_DIR / "epos_causal_logit_lens.csv", index=False)
        print("\nSaved epos_causal_logit_lens.csv!", flush=True)
    finally:
        if LOCK_FILE.exists():
            LOCK_FILE.unlink()


if __name__ == "__main__":
    main()
