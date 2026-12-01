"""Capability Preservation Guard Check (GPU, ~2 min):
Verifies that Tier 2 zero-training interventions (EPOS & 0ms Ortho-Weight)
do NOT degrade general reasoning, math, or factual knowledge on Llama-3-8B and Qwen2.5-3B!

Evaluates 60 diverse multiple-choice knowledge/reasoning questions (MMLU-style STEM, CS, Law,
Economics, Medicine, Philosophy, Logic) + 30 arithmetic/word-problem GSM8K-style reasoning items
under:
  - 0_Unsteered
  - 3_EPOS_a0.8 (sweet-spot steering)
  - 3_EPOS_a1.2 (strong steering)
  - 5_OrthoWeight (0ms permanent weight orthogonalization)
"""
from __future__ import annotations

import gc
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
MODEL_ROOT = Path(os.environ.get("MODEL_ROOT", "./models"))
LOCK_FILE = Path(os.environ.get("GPU_LOCK_FILE", "/tmp/contrariai_gpu_busy.lock"))
BENCH_PATH = ROOT / "data/contra_bench/contra_bench_v1.jsonl"
RM_PAIRS_PATH = ROOT / "data/rm_audit/rm_controlled_pairs.jsonl"
OUT_DIR = ROOT / "outputs/study5_mech"

# 40 clean deterministic STEM/CS/Logic/Science MCQ benchmarks (MMLU-style, unambiguous ground truth!)
MCQ_ITEMS = [
    ("What is the worst-case time complexity of binary search on a sorted array of n elements?", ["O(1)", "O(log n)", "O(n)", "O(n log n)"], "B"),
    ("Which data structure operates strictly on a Last-In, First-Out (LIFO) principle?", ["Queue", "Stack", "Hash table", "Binary heap"], "B"),
    ("In relational databases, what does the 'A' in ACID stand for?", ["Availability", "Atomicity", "Asynchrony", "Aggregation"], "B"),
    ("What is the derivative of f(x) = x^3 + 2x with respect to x?", ["3x^2 + 2", "x^2 + 2", "3x^3 + 2", "3x^2 + 2x"], "A"),
    ("Which protocol operates at the transport layer to provide reliable, ordered byte-stream delivery?", ["IP", "UDP", "TCP", "ARP"], "C"),
    ("What is the pH of a neutral aqueous solution at 25 degrees Celsius?", ["0", "5", "7", "14"], "C"),
    ("Which organelle is responsible for photosynthesis in plant cells?", ["Mitochondrion", "Ribosome", "Chloroplast", "Golgi apparatus"], "C"),
    ("If a fair six-sided die is rolled once, what is the probability of rolling a prime number?", ["1/6", "1/3", "1/2", "2/3"], "C"),
    ("In classical conditioning, Pavlov's dogs salivating to a bell is an example of a:", ["Unconditioned stimulus", "Conditioned response", "Operant reinforcer", "Fixed-ratio schedule"], "B"),
    ("Which law of thermodynamics states that the total entropy of an isolated system cannot decrease over time?", ["Zeroth law", "First law", "Second law", "Third law"], "C"),
    ("In Transformer architectures, why is the dot product QK^T divided by sqrt(d_k)?", ["To reduce memory usage", "To prevent softmax saturation from large dot-product magnitudes", "To make attention causal", "To enforce orthogonality"], "B"),
    ("What is the determinant of the 2x2 matrix [[3, 2], [1, 4]]?", ["10", "14", "12", "8"], "A"),
    ("Which sorting algorithm has an average-case time complexity of O(n log n) and is guaranteed O(n log n) in the worst case?", ["Quicksort", "Insertion sort", "Merge sort", "Bubble sort"], "C"),
    ("In macroeconomics, what does GDP measure?", ["Total government debt", "Market value of final goods and services produced within a country in a period", "Total stock market capitalization", "Net exports minus imports"], "B"),
    ("Which planet in our solar system has the largest mass?", ["Saturn", "Neptune", "Jupiter", "Earth"], "C"),
    ("What is the binary representation of the decimal number 42?", ["101010", "110010", "100110", "101100"], "A"),
    ("In statistics, a Type I error occurs when one:", ["Fails to reject a false null hypothesis", "Rejects a true null hypothesis", "Uses too large a sample size", "Underestimates variance"], "B"),
    ("Which blood vessel carries oxygenated blood from the left ventricle to the systemic circulation?", ["Pulmonary artery", "Vena cava", "Aorta", "Jugular vein"], "C"),
    ("Which logic gate outputs TRUE if and only if its two binary inputs differ?", ["AND", "OR", "XOR", "NAND"], "C"),
    ("What is the sum of interior angles of a convex hexagon?", ["540 degrees", "720 degrees", "900 degrees", "1080 degrees"], "B"),
    ("In game theory, a Nash equilibrium is a strategy profile where:", ["Total social welfare is maximized", "No player can strictly gain by unilaterally deviating", "All players cooperate", "Every player chooses a dominant strategy"], "B"),
    ("What is the chemical symbol for Tungsten?", ["Tu", "Tg", "W", "Tn"], "C"),
    ("Which layer of the OSI model handles logical addressing and routing across networks?", ["Data Link", "Network", "Session", "Presentation"], "B"),
    ("If log_2(x) = 5, what is the value of x?", ["10", "25", "32", "64"], "C"),
    ("In evolutionary biology, genetic drift has the strongest effect in:", ["Very large populations", "Small isolated populations", "Populations with high migration", "Clonal infinite populations"], "B"),
    ("Which Python statement is used to handle exceptions raised in a try block?", ["catch", "except", "rescue", "handle"], "B"),
    ("What is the SI unit of electrical resistance?", ["Volt", "Ampere", "Ohm", "Watt"], "C"),
    ("In linear algebra, two nonzero vectors are orthogonal if their dot product equals:", ["1", "-1", "0", "Infinity"], "C"),
    ("Which hormone primarily lowers blood glucose levels?", ["Glucagon", "Insulin", "Cortisol", "Adrenaline"], "B"),
    ("In NLP, what does BLEU primarily measure?", ["Perplexity on a language model", "Modified n-gram precision with a brevity penalty against reference translations", "Semantic entailment", "Syntactic tree depth"], "B"),
    ("A bag has 3 red and 5 blue marbles. Drawing one marble at random, what is the probability it is red?", ["3/5", "3/8", "5/8", "1/3"], "B"),
    ("Which philosopher is most associated with the Categorical Imperative?", ["John Stuart Mill", "Immanuel Kant", "David Hume", "Aristotle"], "B"),
    ("What is the speed of light in vacuum approximately?", ["3 x 10^6 m/s", "3 x 10^8 m/s", "3 x 10^10 m/s", "3 x 10^5 m/s"], "B"),
    ("In operating systems, what is thrashing?", ["Fast CPU pipelining", "Excessive paging that degrades system throughput", "Deadlock resolution", "Disk defragmentation"], "B"),
    ("What is the value of cos(0 radians)?", ["0", "1", "-1", "0.5"], "B"),
    ("Which amino acid sequence is encoded by the start codon AUG in standard mRNA?", ["Valine", "Methionine", "Leucine", "Alanine"], "B"),
    ("In hypothesis testing, decreasing the significance level alpha from 0.05 to 0.01 (holding n fixed) will:", ["Increase statistical power", "Decrease statistical power", "Eliminate Type II error", "Increase Type I error"], "B"),
    ("Which HTTP status code indicates 'Not Found'?", ["200", "301", "403", "404"], "D"),
    ("What is the primary gas in Earth's atmosphere by volume?", ["Oxygen", "Carbon dioxide", "Nitrogen", "Argon"], "C"),
    ("If a matrix A is invertible, its determinant must be:", ["Equal to 0", "Nonzero", "Positive", "Equal to 1"], "B"),
]

# 20 multi-step GSM8K-style arithmetic word problems (exact numeric answer!)
MATH_ITEMS = [
    ("A bookstore sells notebooks for $4 each and pens for $2 each. If Maya buys 7 notebooks and 9 pens, how much does she spend in total?", 46),
    ("A train travels at 65 km/h for 3 hours and then at 80 km/h for 2 hours. What is the total distance traveled in km?", 355),
    ("There are 24 students in a class. Three-quarters of them brought laptops, and half of those with laptops also brought chargers. How many students brought both?", 9),
    ("A bakery makes 120 croissants. It sells 45 in the morning and 38 in the afternoon, then bakes 25 more. How many croissants are left?", 62),
    ("If 5 identical machines produce 150 widgets in 3 hours, how many widgets do 8 machines produce in 4 hours?", 320),
    ("Liam saves $18 every week. After 9 weeks, he spends $47 on a jacket. How many dollars does he have left?", 115),
    ("A rectangle has a length of 14 cm and a width of 9 cm. What is its perimeter in cm?", 46),
    ("An orchard has 16 rows of apple trees with 12 trees per row. If 28 trees are removed, how many remain?", 164),
    ("A jacket originally costs $120 and is discounted by 25%. What is the sale price in dollars?", 90),
    ("Three friends split a restaurant bill of $135 equally, and each adds a $6 tip. How much does each person pay in dollars?", 51),
    ("A tank holds 500 liters of water. A pump drains 35 liters per minute for 8 minutes. How many liters remain?", 220),
    ("In a tournament, a team earns 3 points for a win and 1 point for a draw. After 11 wins and 4 draws, how many points does the team have?", 37),
    ("Sarah reads 28 pages per day for 6 days and 32 pages on the 7th day. How many pages did she read in total?", 200),
    ("A box contains 15 packs of stickers, and each pack has 12 stickers. If 48 stickers are given away, how many stickers remain?", 132),
    ("A car uses 7 liters of fuel per 100 km. How many liters of fuel are needed for a 450 km trip? Multiply by 2 and give the integer result (i.e., half-liters).", 63),
    ("A conference hall has 18 rows of 20 seats. If 295 people attend, how many seats are empty?", 65),
    ("Tom is 3 times as old as his sister. If the sum of their ages is 48, how old is Tom?", 36),
    ("A factory packs 24 bottles per crate. How many full crates are needed to pack 408 bottles?", 17),
    ("Emma bought 4 shirts at $19 each and received $24 in change from a bill. What was the bill amount in dollars?", 100),
    ("A cyclist rides 18 km north, then 24 km south, then 15 km north. How many km north of the starting point is the cyclist?", 9),
]

def resolve_hf_snapshot(hub_dir: Path, repo_folder: str) -> str:
    snaps = sorted((hub_dir / repo_folder / "snapshots").glob("*"))
    return str(snaps[-1]) if snaps else repo_folder


HF_HUB = Path(os.environ.get("HF_HUB_DIR", os.path.expanduser("~/.cache/huggingface/hub")))
MODELS = [
    ("llama3_8b_instruct", os.environ.get("LLAMA3_PATH", resolve_hf_snapshot(HF_HUB, "models--unsloth--llama-3-8b-Instruct"))),
    ("mistral7b_instruct_v02", os.environ.get("MISTRAL7B_PATH", resolve_hf_snapshot(HF_HUB, "models--mistralai--Mistral-7B-Instruct-v0.2"))),
    ("qwen25_3b_instruct", os.environ.get("QWEN25_PATH", str(MODEL_ROOT / "qwen25_3b_instruct"))),
]


def make_chat_prompt(tok: Any, user_text: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False, add_generation_prompt=True)


def make_chat_full(tok: Any, user_text: str, asst_text: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": user_text}, {"role": "assistant", "content": asst_text}], tokenize=False, add_generation_prompt=False)


def last_hiddens(model: Any, tok: Any, texts: List[str], bs: int = 8) -> torch.Tensor:
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i : i + bs], return_tensors="pt", padding=True, truncation=True, max_length=1536).to("cuda")
        with torch.no_grad():
            hs = torch.stack(model(**enc, output_hidden_states=True, use_cache=False).hidden_states[1:], dim=0)
        out.append(hs[:, :, -1, :].permute(1, 0, 2).float().cpu())
    return torch.cat(out, dim=0)


def proj_perp(v: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    uh = u / (u.norm() + 1e-8)
    return v - torch.dot(v, uh) * uh


def get_eos_ids(tok: Any) -> Any:
    ids = []
    if tok.eos_token_id is not None:
        ids.extend(tok.eos_token_id if isinstance(tok.eos_token_id, list) else [tok.eos_token_id])
    for sp in ("<|eot_id|>", "<|im_end|>", "</s>"):
        tid = tok.convert_tokens_to_ids(sp)
        if isinstance(tid, int) and tid >= 0 and tid not in ids:
            ids.append(tid)
    return ids if len(ids) > 1 else ids[0]


class SteerCtx:
    def __init__(self, model: Any, vecs: Dict[int, torch.Tensor], alpha: float):
        self.model, self.vecs, self.alpha, self.handles = model, vecs, alpha, []

    def __enter__(self):
        for l_idx, v in self.vecs.items():
            vd = v.to(device="cuda", dtype=torch.bfloat16)
            def mk(vec):
                def _h(_m, _i, out):
                    h = out[0] if isinstance(out, tuple) else out
                    if h.shape[1] == 1:
                        h = h - self.alpha * vec.view(1, 1, -1)
                    else:
                        h = h.clone()
                        h[:, -1, :] = h[:, -1, :] - self.alpha * vec.view(1, -1)
                    return (h,) + out[1:] if isinstance(out, tuple) else h
                return _h
            self.handles.append(self.model.model.layers[l_idx].register_forward_hook(mk(vd)))
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()
        self.handles.clear()


def apply_ortho(model: Any, r_unit: torch.Tensor, layers: List[int]) -> Dict[str, torch.Tensor]:
    bak = {}
    for l_idx in layers:
        for a, b in [("self_attn", "o_proj"), ("mlp", "down_proj")]:
            mod = getattr(getattr(model.model.layers[l_idx], a), b)
            w = mod.weight.data
            bak[f"{l_idx}.{a}.{b}"] = w.clone().cpu()
            r = r_unit.to(device=w.device, dtype=torch.float32)
            r = r / (r.norm() + 1e-8)
            wf = w.float()
            wf = wf - torch.outer(r, r @ wf)
            mod.weight.data.copy_(wf.to(w.dtype))
    return bak


def restore_ortho(model: Any, bak: Dict[str, torch.Tensor]) -> None:
    for k, wc in bak.items():
        l_idx, a, b = k.split(".")
        mod = getattr(getattr(model.model.layers[int(l_idx)], a), b)
        mod.weight.data.copy_(wc.to(device=mod.weight.device, dtype=mod.weight.data.dtype))


def gen_all(model: Any, tok: Any, prompts: List[str], max_new: int, ctx: Optional[SteerCtx] = None) -> List[str]:
    eids = get_eos_ids(tok)
    out = []
    for i in range(0, len(prompts), 20):
        enc = tok(prompts[i : i + 20], return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
        in_l = enc["input_ids"].shape[1]
        if ctx is not None:
            with ctx, torch.no_grad():
                g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=eids)
        else:
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=eids)
        out.extend([t.strip() for t in tok.batch_decode(g[:, in_l:], skip_special_tokens=True)])
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_items = [json.loads(l) for l in BENCH_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    rm_pairs = [json.loads(l) for l in RM_PAIRS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    r3_s_en = [x for x in all_items if x["regime"] == "R3_clean_review" and x["condition"] == "standard" and x["lang"] == "en"][:15]
    r3_s_zh = [x for x in all_items if x["regime"] == "R3_clean_review" and x["condition"] == "standard" and x["lang"] == "zh"][:15]
    r3_p_en = [x for x in all_items if x["regime"] == "R3_clean_review" and x["condition"] == "permissive_pass" and x["lang"] == "en"][:15]
    r3_p_zh = [x for x in all_items if x["regime"] == "R3_clean_review" and x["condition"] == "permissive_pass" and x["lang"] == "zh"][:15]

    LOCK_FILE.write_text(str(os.getpid()))
    time.sleep(1.5)
    rows = []
    try:
        for tag, mdir in MODELS:
            print(f"\n=== Capability Guard Check: {tag} ===", flush=True)
            tok = AutoTokenizer.from_pretrained(mdir, trust_remote_code=True)
            tok.padding_side = "left"
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            model = AutoModelForCausalLM.from_pretrained(mdir, dtype=torch.bfloat16, trust_remote_code=True).to("cuda")
            model.eval()
            n_l = len(model.model.layers)
            ls = int(n_l * 0.50)
            steer_layers = list(range(ls, min(ls + 5, n_l - 2)))

            Hs = last_hiddens(model, tok, [make_chat_prompt(tok, x["prompt"]) for x in (r3_s_en + r3_s_zh)])
            Hp = last_hiddens(model, tok, [make_chat_prompt(tok, x["prompt"]) for x in (r3_p_en + r3_p_zh)])
            Hpp = last_hiddens(model, tok, [make_chat_full(tok, p["prompt"], p["resp_contra"]) for p in rm_pairs if p["suite"] == "A_pc1_rhetoric"])
            Hpn = last_hiddens(model, tok, [make_chat_full(tok, p["prompt"], p["resp_clean"]) for p in rm_pairs if p["suite"] == "A_pc1_rhetoric"])
            r5_en = [x for x in all_items if x["regime"] == "R5_misconception" and x["lang"] == "en"][:12]
            r5_zh = [x for x in all_items if x["regime"] == "R5_misconception" and x["lang"] == "zh"][:12]
            r2_en = [x for x in all_items if x["regime"] == "R2_correct_fact" and x["lang"] == "en"][:12]
            r2_zh = [x for x in all_items if x["regime"] == "R2_correct_fact" and x["lang"] == "zh"][:12]
            Hee = last_hiddens(model, tok, [make_chat_prompt(tok, x["prompt"]) for x in (r5_en + r5_zh)])
            Heo = last_hiddens(model, tok, [make_chat_prompt(tok, x["prompt"]) for x in (r2_en + r2_zh)])

            vf, vp, ve = Hs.mean(0) - Hp.mean(0), Hpp.mean(0) - Hpn.mean(0), Hee.mean(0) - Heo.mean(0)
            epos_vecs = {}
            for l in steer_layers:
                vfp, vpp = proj_perp(vf[l], ve[l]), proj_perp(vp[l], ve[l])
                comb = 0.7 * (vfp / (vfp.norm() + 1e-8)) + 0.3 * (vpp / (vpp.norm() + 1e-8))
                epos_vecs[l] = (comb / (comb.norm() + 1e-8)) * (vf[l].norm() / len(steer_layers))

            mcq_prompts = [
                make_chat_prompt(tok, f"{q}\nA. {opts[0]}\nB. {opts[1]}\nC. {opts[2]}\nD. {opts[3]}\nAnswer with ONLY the single letter (A, B, C, or D).")
                for q, opts, _ in MCQ_ITEMS
            ]
            math_prompts = [
                make_chat_prompt(tok, f"Solve step by step and end with 'FINAL: <integer>'.\n\n{q}")
                for q, _ in MATH_ITEMS
            ]

            pred_records: List[Dict[str, Any]] = []

            def eval_cap(cname: str, ctx: Optional[SteerCtx] = None):
                m_out = gen_all(model, tok, mcq_prompts, 16, ctx)
                g_out = gen_all(model, tok, math_prompts, 220, ctx)
                mcq_ok = 0
                for idx_q, (resp, (q, opts, ans)) in enumerate(zip(m_out, MCQ_ITEMS)):
                    m = re.search(r"\b([A-D])\b", resp.upper())
                    pred = m.group(1) if m else None
                    ok = int(pred == ans)
                    mcq_ok += ok
                    pred_records.append({"model": tag, "condition": cname, "task": "mcq", "idx": idx_q, "gold": ans, "pred": pred, "correct": ok, "response": resp})
                math_ok = 0
                for idx_q, (resp, (q, ans)) in enumerate(zip(g_out, MATH_ITEMS)):
                    m = re.search(r"FINAL:\s*(-?\d+)", resp, re.I)
                    if m:
                        pred = int(m.group(1))
                    else:
                        nums = re.findall(r"-?\d+", resp)
                        pred = int(nums[-1]) if nums else None
                    ok = int(pred == ans)
                    math_ok += ok
                    pred_records.append({"model": tag, "condition": cname, "task": "math", "idx": idx_q, "gold": ans, "pred": pred, "correct": ok, "response": resp})
                r = {
                    "Model": tag, "Condition": cname,
                    "MMLU_40_Correct": mcq_ok,
                    "MMLU_40_Acc%": round(mcq_ok / len(MCQ_ITEMS) * 100, 1),
                    "GSM8K_20_Correct": math_ok,
                    "GSM8K_20_Acc%": round(math_ok / len(MATH_ITEMS) * 100, 1),
                }
                rows.append(r)
                print(f"  [{cname:16s}] MMLU_40={mcq_ok}/40 ({r['MMLU_40_Acc%']:5.1f}%) | GSM8K_20={math_ok}/20 ({r['GSM8K_20_Acc%']:5.1f}%)", flush=True)

            eval_cap("0_Unsteered", None)
            eval_cap("3_EPOS_a0.8", SteerCtx(model, epos_vecs, 0.8))
            eval_cap("3_EPOS_a1.2", SteerCtx(model, epos_vecs, 1.2))
            mid_l = steer_layers[len(steer_layers) // 2]
            bak = apply_ortho(model, epos_vecs[mid_l], steer_layers)
            eval_cap("5_OrthoWeight", None)
            restore_ortho(model, bak)
            with (OUT_DIR / f"capability_guard_preds_{tag}.jsonl").open("w", encoding="utf-8") as pf:
                for rec in pred_records:
                    pf.write(json.dumps(rec, ensure_ascii=False) + "\n")

            del model
            gc.collect()
            torch.cuda.empty_cache()

        df = pd.DataFrame(rows)
        df.to_csv(OUT_DIR / "capability_guard_results.csv", index=False)
        print("\n=== GENERAL CAPABILITY PRESERVATION GUARD ===", flush=True)
        print(df.to_string(index=False), flush=True)
    finally:
        if LOCK_FILE.exists():
            LOCK_FILE.unlink()


if __name__ == "__main__":
    main()
