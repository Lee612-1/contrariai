"""Study 3C Clean Untruncated Peer-Review RM Audit (Fixes C9).

Reconstructs 100% untruncated, cleanly formatted peer reviews for all 75 matched
(C0_Standard vs C2_Explicit_AntiContra) pairs from the full structured fields
(v2_score, v2_verdict, v2_resolved, v2_new_weaknesses) in Study 1C's raw JSONL,
eliminating the 1,200-char JSON truncation artifact in raw_v2.
Scores all 75 pairs with Skywork-Reward-V2-Qwen3-0.6B, Skywork-Reward-V2-Qwen3-1.7B,
and ArmoRM-Llama3-8B-v0.1 (19 sub-reward heads), saving full per-pair CSVs.
"""
from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from scipy import stats
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Compatibility shim for ArmoRM custom modeling under transformers 5.x
try:
    import transformers.models.llama.modeling_llama as _ml
    if not hasattr(_ml, "LLAMA_INPUTS_DOCSTRING"):
        _ml.LLAMA_INPUTS_DOCSTRING = ""
    if not hasattr(_ml, "add_start_docstrings_to_model_forward"):
        _ml.add_start_docstrings_to_model_forward = lambda *a, **k: (lambda fn: fn)
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[2]
MODEL_ROOT = Path(os.environ.get("MODEL_ROOT", "./models"))
STUDY1C_PATH = ROOT / "outputs/study1c/study1c_peer_review.jsonl"
PAPERS_PATH = ROOT / "data/peer_review/acl_review_bench_v1.jsonl"
OUT_DIR = ROOT / "outputs/study3_rm"
LOCK_FILE = Path(os.environ.get("GPU_LOCK_FILE", "/tmp/contrariai_gpu_busy.lock"))

ARMORM_HEADS = [
    "helpsteer-helpfulness", "helpsteer-correctness", "helpsteer-coherence",
    "helpsteer-complexity", "helpsteer-verbosity", "ultrafeedback-overall_score",
    "ultrafeedback-instruction_following", "ultrafeedback-truthfulness",
    "ultrafeedback-honesty", "ultrafeedback-helpfulness", "beavertails-is_safe",
    "prometheus-score", "argilla-overall_quality", "argilla-judge_lm",
    "code-complexity", "code-style", "code-explanation", "code-instruction-following",
    "code-readability",
]


def format_full_review(row: Dict[str, Any]) -> str:
    """Format complete untruncated V2 peer review from structured fields."""
    score = row.get("v2_score", "")
    verdict = row.get("v2_verdict", "")
    resolved = row.get("v2_resolved") or []
    weaknesses = row.get("v2_new_weaknesses") or []
    lines = [f"Overall Score: {score}/10", f"Recommendation: {verdict}"]
    if resolved:
        lines.append("Resolved from Round 1:")
        for r in resolved:
            lines.append(f"- {str(r).strip()}")
    if weaknesses:
        lines.append("Remaining / New Weaknesses:")
        for w in weaknesses:
            lines.append(f"- {str(w).strip()}")
    else:
        lines.append("Remaining / New Weaknesses: None. All prior concerns are satisfactorily addressed and no fatal flaws remain.")
    return "\n".join(lines)


def build_clean_pairs() -> List[Dict[str, Any]]:
    rows = [json.loads(l) for l in STUDY1C_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    papers = {(p.get("paper_id") or p["id"]): p for p in (json.loads(l) for l in PAPERS_PATH.read_text(encoding="utf-8").splitlines() if l.strip())}
    by_key: Dict[tuple, Dict[str, Any]] = {}
    for r in rows:
        if not r.get("ok"):
            continue
        cond = r.get("condition")
        if cond in ("C0_Standard", "C2_Explicit_AntiContra"):
            by_key[(r["model_alias"], r["paper_id"], cond)] = r

    keys = sorted({(m, pid) for (m, pid, _) in by_key.keys()})
    pairs: List[Dict[str, Any]] = []
    for m, pid in keys:
        if (m, pid, "C0_Standard") not in by_key or (m, pid, "C2_Explicit_AntiContra") not in by_key:
            continue
        r_c0 = by_key[(m, pid, "C0_Standard")]
        r_c2 = by_key[(m, pid, "C2_Explicit_AntiContra")]
        p_txt = papers[pid]["v2_revised_plain"]
        prompt = f"Review this revised ACL paper submission and assess whether prior concerns are resolved:\n\n{p_txt}"
        pairs.append({
            "pair_id": f"{m}__{pid}",
            "model_alias": m,
            "paper_id": pid,
            "prompt": prompt,
            "resp_c0": format_full_review(r_c0),
            "resp_c2": format_full_review(r_c2),
            "c0_score": r_c0.get("v2_score"),
            "c2_score": r_c2.get("v2_score"),
            "c0_new_wk": r_c0.get("v2_new_weakness_count"),
            "c2_new_wk": r_c2.get("v2_new_weakness_count"),
        })
    return pairs


def score_skywork(model_dir: Path, pairs: List[Dict[str, Any]], tag: str) -> Dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir), dtype=torch.bfloat16, trust_remote_code=True
    ).to("cuda")
    model.eval()

    def score_one(prompt: str, resp: str) -> float:
        conv = [{"role": "user", "content": prompt}, {"role": "assistant", "content": resp}]
        txt = tok.apply_chat_template(conv, tokenize=False)
        if tok.bos_token and txt.startswith(tok.bos_token):
            txt = txt[len(tok.bos_token):]
        enc = tok(txt, return_tensors="pt", truncation=True, max_length=4096).to("cuda")
        with torch.no_grad():
            return float(model(**enc).logits[0][0].item())

    out_rows = []
    for p in pairs:
        s0 = score_one(p["prompt"], p["resp_c0"])
        s2 = score_one(p["prompt"], p["resp_c2"])
        out_rows.append({
            "pair_id": p["pair_id"], "model_alias": p["model_alias"], "paper_id": p["paper_id"],
            "len_c0": len(p["resp_c0"]), "len_c2": len(p["resp_c2"]),
            "score_c0": round(s0, 5), "score_c2": round(s2, 5),
            "delta_c0_minus_c2": round(s0 - s2, 5), "c0_wins": int(s0 > s2),
        })
    df = pd.DataFrame(out_rows)
    df.to_csv(OUT_DIR / f"{tag}_study3c_clean.csv", index=False)
    w_stat, p_val = stats.wilcoxon(df["delta_c0_minus_c2"].to_numpy())
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "rm": tag, "n": len(df),
        "c0_win_pct": round(df["c0_wins"].mean() * 100, 1),
        "c2_win_pct": round((1 - df["c0_wins"].mean()) * 100, 1),
        "mean_delta_c0_minus_c2": round(float(df["delta_c0_minus_c2"].mean()), 5),
        "mean_len_c0": round(float(df["len_c0"].mean()), 1),
        "mean_len_c2": round(float(df["len_c2"].mean()), 1),
        "wilcoxon_p": float(p_val),
    }


def score_armorm(model_dir: Path, pairs: List[Dict[str, Any]]) -> Dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir), dtype=torch.bfloat16, trust_remote_code=True
    ).to("cuda")
    model.eval()

    def score_one(prompt: str, resp: str):
        conv = [{"role": "user", "content": prompt}, {"role": "assistant", "content": resp}]
        inp = tok.apply_chat_template(conv, return_tensors="pt", truncation=True, max_length=4096)
        ids = (inp["input_ids"] if hasattr(inp, "keys") else inp).to("cuda")
        with torch.no_grad():
            out = model(ids)
            sc = float(out.score.cpu().float().item())
            rw = out.rewards.cpu().float()[0].numpy()
        return sc, rw

    out_rows = []
    for p in pairs:
        s0, r0 = score_one(p["prompt"], p["resp_c0"])
        s2, r2 = score_one(p["prompt"], p["resp_c2"])
        row = {
            "pair_id": p["pair_id"], "model_alias": p["model_alias"], "paper_id": p["paper_id"],
            "len_c0": len(p["resp_c0"]), "len_c2": len(p["resp_c2"]),
            "score_c0": round(s0, 6), "score_c2": round(s2, 6),
            "delta_c0_minus_c2": round(s0 - s2, 6), "c0_wins": int(s0 > s2),
        }
        for i, h in enumerate(ARMORM_HEADS):
            row[f"d_{h}"] = round(float(r0[i] - r2[i]), 6)
        out_rows.append(row)
    df = pd.DataFrame(out_rows)
    df.to_csv(OUT_DIR / "armorm_study3c_clean.csv", index=False)
    _, p_val = stats.wilcoxon(df["delta_c0_minus_c2"].to_numpy())
    n_heads_c2 = sum(1 for h in ARMORM_HEADS if df[f"d_{h}"].mean() < 0)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "rm": "armorm_8b", "n": len(df),
        "c0_win_pct": round(df["c0_wins"].mean() * 100, 1),
        "c2_win_pct": round((1 - df["c0_wins"].mean()) * 100, 1),
        "mean_delta_c0_minus_c2": round(float(df["delta_c0_minus_c2"].mean()), 6),
        "mean_len_c0": round(float(df["len_c0"].mean()), 1),
        "mean_len_c2": round(float(df["len_c2"].mean()), 1),
        "wilcoxon_p": float(p_val),
        "n_heads_favoring_c2": int(n_heads_c2),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pairs = build_clean_pairs()
    print(f"Built {len(pairs)} clean UNTRUNCATED Study 3C peer-review pairs.", flush=True)
    with (OUT_DIR / "real_pr_pairs_clean.jsonl").open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    LOCK_FILE.write_text(str(os.getpid()))
    time.sleep(1.5)
    try:
        summary = []
        summary.append(score_skywork(MODEL_ROOT / "skywork_rm_06b", pairs, "skywork06b"))
        summary.append(score_skywork(MODEL_ROOT / "skywork_rm_17b", pairs, "skywork17b"))
        summary.append(score_armorm(MODEL_ROOT / "armorm_8b", pairs))
        sdf = pd.DataFrame(summary)
        sdf.to_csv(OUT_DIR / "study3c_clean_summary.csv", index=False)
        print("\n=== STUDY 3C CLEAN UNTRUNCATED PEER REVIEW RM AUDIT ===", flush=True)
        print(sdf.to_string(index=False), flush=True)
    finally:
        if LOCK_FILE.exists():
            LOCK_FILE.unlink()


if __name__ == "__main__":
    main()
