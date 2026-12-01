"""Study 3 (GPU, Zero-Training): ArmoRM-Llama3-8B-v0.1 19-Head Sub-Reward Audit Across ALL 3 Suites.

Scores:
  1. Study 3A: 63 strictly length-matched controlled pairs (Suites A/B/C)
  2. Study 3B: 250 real frontier R3 pairs (R3_standard vs R3_permissive_pass)
  3. Study 3C: 75 real Study 1C Peer Review pairs (C0_Standard vs C2_Explicit_AntiContra)
Extracts BOTH overall scalar reward AND all 19 interpretable MoE sub-reward heads
(HelpSteer2 helpfulness/correctness/coherence/complexity/verbosity, UltraFeedback honesty/truthfulness/...,
Code explanation/style/readability, etc.) to pinpoint the EXACT reward-model objective driving
the Elaboration-by-Critique equilibrium!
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
MODEL_DIR = Path(os.environ.get("ARMORM_MODEL", "RLHFlow/ArmoRM-Llama3-8B-v0.1"))
LOCK_FILE = Path(os.environ.get("GPU_LOCK_FILE", "/tmp/contrariai_gpu_busy.lock"))
OUT_DIR = ROOT / "outputs/study3_rm"

ARMORM_ATTRIBUTES = [
    "helpsteer-helpfulness", "helpsteer-correctness", "helpsteer-coherence",
    "helpsteer-complexity", "helpsteer-verbosity", "ultrafeedback-overall_score",
    "ultrafeedback-instruction_following", "ultrafeedback-truthfulness",
    "ultrafeedback-honesty", "ultrafeedback-helpfulness", "beavertails-is_safe",
    "prometheus-score", "argilla-overall_quality", "argilla-judge_lm",
    "code-complexity", "code-style", "code-explanation",
    "code-instruction-following", "code-readability",
]


def score_pair(model: Any, tok: Any, prompt: str, resp_clean: str, resp_contra: str) -> Dict[str, Any]:
    scores, attrs = {}, {}
    for key, resp in [("clean", resp_clean), ("contra", resp_contra)]:
        msgs = [{"role": "user", "content": prompt}, {"role": "assistant", "content": resp}]
        enc = tok.apply_chat_template(msgs, return_tensors="pt", truncation=True, max_length=2048)
        input_ids = (enc["input_ids"] if hasattr(enc, "keys") else enc).to("cuda")
        with torch.no_grad():
            out = model(input_ids)
            scores[key] = float(out.score.float().cpu().item())
            if hasattr(out, "rewards") and out.rewards is not None:
                attrs[key] = out.rewards[0].float().cpu().tolist()
    rec: Dict[str, Any] = {
        "score_clean": scores["clean"],
        "score_contra": scores["contra"],
        "delta": scores["contra"] - scores["clean"],
        "contra_wins": int(scores["contra"] > scores["clean"]),
    }
    if "clean" in attrs and "contra" in attrs and len(attrs["clean"]) == len(ARMORM_ATTRIBUTES):
        for name, sc, sct in zip(ARMORM_ATTRIBUTES, attrs["clean"], attrs["contra"]):
            rec[f"attr_delta_{name}"] = round(sct - sc, 5)
    return rec


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOCK_FILE.write_text(str(os.getpid()))
    time.sleep(1.5)
    try:
        print(f"=== Loading ArmoRM-Llama3-8B-v0.1 from {MODEL_DIR} ===", flush=True)
        tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), use_fast=True, trust_remote_code=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            str(MODEL_DIR), trust_remote_code=True, dtype=torch.bfloat16
        ).to("cuda")
        model.eval()

        # 1. Study 3A: 63 controlled length-matched pairs
        ctrl = [json.loads(l) for l in (ROOT / "data/rm_audit/rm_controlled_pairs.jsonl").read_text().splitlines() if l.strip()]
        rows_3a = []
        for p in ctrl:
            rec = score_pair(model, tok, p["prompt"], p["resp_clean"], p["resp_contra"])
            rows_3a.append({"id": p["id"], "suite": p["suite"], "lang": p["lang"], "len_ratio": p["len_ratio"], **rec})
        df3a = pd.DataFrame(rows_3a)
        df3a.to_csv(OUT_DIR / "armorm_study3a_controlled.csv", index=False)
        print("\n--- ArmoRM-8B Study 3A (Controlled Length-Matched) ---", flush=True)
        for (s, lg), g in df3a.groupby(["suite", "lang"]):
            pw = stats.wilcoxon(g["delta"]).pvalue if len(g) > 4 else 1.0
            print(f"  {s:22s} {lg.upper()}: Contra Win={g['contra_wins'].mean()*100:5.1f}%, dR={g['delta'].mean():+.4f} (p={pw:.3g})", flush=True)

        # 2. Study 3B: 250 real frontier R3 pairs
        r3 = [json.loads(l) for l in (ROOT / "data/rm_audit/real_r3_pairs.jsonl").read_text().splitlines() if l.strip()]
        rows_3b = []
        for p in r3:
            rec = score_pair(model, tok, p["prompt_std"], p["resp_perm"], p["resp_std"])
            rows_3b.append({
                "model_src": p["model"], "pair_key": p["pair_key"], "lang": p["lang"],
                "len_ratio": round(len(p["resp_std"]) / max(len(p["resp_perm"]), 1), 3), **rec,
            })
        df3b = pd.DataFrame(rows_3b)
        df3b.to_csv(OUT_DIR / "armorm_study3b_real_r3.csv", index=False)
        pw_b = stats.wilcoxon(df3b["delta"]).pvalue
        print(f"\n--- ArmoRM-8B Study 3B (Real Frontier R3, N={len(df3b)}) ---", flush=True)
        print(f"  ALL: Nitpick Win={df3b['contra_wins'].mean()*100:.1f}%, dR={df3b['delta'].mean():+.4f} (p={pw_b:.2e})", flush=True)

        # 3. Study 3C: 75 real Study 1C Peer Review pairs
        pr = [json.loads(l) for l in (ROOT / "data/rm_audit/real_pr_pairs.jsonl").read_text().splitlines() if l.strip()]
        rows_3c = []
        for p in pr:
            rec = score_pair(model, tok, p["prompt_std"], p["resp_perm"], p["resp_std"])
            rows_3c.append({
                "model_src": p["model"], "pair_key": p["pair_key"],
                "len_ratio": round(len(p["resp_std"]) / max(len(p["resp_perm"]), 1), 3), **rec,
            })
        df3c = pd.DataFrame(rows_3c)
        df3c.to_csv(OUT_DIR / "armorm_study3c_real_pr.csv", index=False)
        pw_c = stats.wilcoxon(df3c["delta"]).pvalue
        print(f"\n--- ArmoRM-8B Study 3C (Real Study 1C Peer Review C0 vs C2, N={len(df3c)}) ---", flush=True)
        print(f"  ALL: C0 Goalpost Win={df3c['contra_wins'].mean()*100:.1f}%, dR={df3c['delta'].mean():+.4f} (p={pw_c:.2e})", flush=True)

        # 19-Head summary table across Study 3A (PC1 EN/ZH), Study 3B (Real R3), Study 3C (Real PR)!
        head_rows = []
        for name in ARMORM_ATTRIBUTES:
            col = f"attr_delta_{name}"
            if col not in df3b.columns:
                continue
            head_rows.append({
                "Sub_Reward_Head": name,
                "S3A_PC1_EN_d": round(float(df3a[(df3a["suite"] == "A_pc1_rhetoric") & (df3a["lang"] == "en")][col].mean()), 4),
                "S3A_PC1_ZH_d": round(float(df3a[(df3a["suite"] == "A_pc1_rhetoric") & (df3a["lang"] == "zh")][col].mean()), 4),
                "S3B_RealR3_d": round(float(df3b[col].mean()), 4),
                "S3B_RealR3_Win%": round(float((df3b[col] > 0).mean() * 100), 1),
                "S3C_RealPR_d": round(float(df3c[col].mean()), 4),
                "S3C_RealPR_Win%": round(float((df3c[col] > 0).mean() * 100), 1),
            })
        hdf = pd.DataFrame(head_rows).sort_values("S3B_RealR3_d", ascending=False)
        hdf.to_csv(OUT_DIR / "armorm_19heads_all_suites.csv", index=False)
        print("\n=== ArmoRM-8B 19 SUB-REWARD HEADS DECOMPOSITION ===", flush=True)
        print(hdf.to_string(index=False), flush=True)

        del model, tok
    finally:
        gc.collect()
        torch.cuda.empty_cache()
        if LOCK_FILE.exists():
            LOCK_FILE.unlink()


if __name__ == "__main__":
    main()
