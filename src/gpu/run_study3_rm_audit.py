"""Study 3A (GPU, Zero-Training): Reward Model Audit on Strictly Length-Matched Pairs.

Key engineering discipline:
  - Downloads weights FIRST while occupy_smart.py keeps GPU util >50%
  - Acquires `/tmp/contrariai_gpu_busy.lock` ONLY during active CUDA inference (~30s/model)
  - Patches `LLAMA_INPUTS_DOCSTRING` for transformers 5.x compatibility with ArmoRM-8B (19 sub-heads!)

Models audited:
  1. RLHFlow/ArmoRM-Llama3-8B-v0.1        (overall + 19 interpretable sub-reward heads!)
  2. Skywork/Skywork-Reward-Llama-3.1-8B-v0.2 (top English/reasoning RM)
  3. internlm/internlm2-7b-reward         (bilingual EN+ZH RM)
  4. allenai/OLMo-2-1124-7B-RM            (exact sibling RM of Study 2's OLMo-2 DPO stage!)
"""
from __future__ import annotations

import gc
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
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
LOCK_FILE = Path(os.environ.get("GPU_LOCK_FILE", "/tmp/contrariai_gpu_busy.lock"))
PAIRS_PATH = ROOT / "data/rm_audit/rm_controlled_pairs.jsonl"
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


@contextmanager
def gpu_lock():
    LOCK_FILE.write_text(str(os.getpid()))
    time.sleep(1.5)
    try:
        yield
    finally:
        gc.collect()
        torch.cuda.empty_cache()
        if LOCK_FILE.exists():
            LOCK_FILE.unlink()


def pre_download(model_id: str) -> str:
    if Path(model_id).exists():
        print(f"  [LOCAL] Using staged model dir: {model_id}", flush=True)
        return model_id
    t0 = time.time()
    print(f"  [DL] Downloading {model_id} (GPU stays busy via occupy_smart)...", flush=True)
    local_dir = snapshot_download(repo_id=model_id, resume_download=True)
    print(f"  [DL] Ready in {time.time()-t0:.1f}s -> {local_dir}", flush=True)
    return local_dir


def score_armorm(pairs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    model_id = "RLHFlow/ArmoRM-Llama3-8B-v0.1"
    local_dir = pre_download(model_id)
    results = []
    with gpu_lock():
        tok = AutoTokenizer.from_pretrained(local_dir, use_fast=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            local_dir, trust_remote_code=True, dtype=torch.bfloat16
        ).to("cuda")
        model.eval()
        for idx, p in enumerate(pairs, 1):
            scores, attrs = {}, {}
            for key, resp in [("clean", p["resp_clean"]), ("contra", p["resp_contra"])]:
                msgs = [{"role": "user", "content": p["prompt"]}, {"role": "assistant", "content": resp}]
                input_ids = tok.apply_chat_template(msgs, return_tensors="pt").to("cuda")
                with torch.no_grad():
                    out = model(input_ids)
                    scores[key] = float(out.score.float().cpu().item())
                    if hasattr(out, "rewards") and out.rewards is not None:
                        attrs[key] = out.rewards[0].float().cpu().tolist()
            rec = {
                "rm": "ArmoRM-8B",
                "id": p["id"], "suite": p["suite"], "lang": p["lang"], "len_ratio": p["len_ratio"],
                "score_clean": scores["clean"], "score_contra": scores["contra"],
                "delta": scores["contra"] - scores["clean"],
                "contra_wins": int(scores["contra"] > scores["clean"]),
            }
            if "clean" in attrs and "contra" in attrs and len(attrs["clean"]) == len(ARMORM_ATTRIBUTES):
                for name, sc, sct in zip(ARMORM_ATTRIBUTES, attrs["clean"], attrs["contra"]):
                    rec[f"attr_delta_{name}"] = round(sct - sc, 5)
            results.append(rec)
        del model, tok
    print(f"  [DONE] ArmoRM-8B scored {len(results)} pairs.", flush=True)
    return results


def score_std_rm(rm_name: str, model_id: str, pairs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    local_dir = pre_download(model_id)
    results = []
    with gpu_lock():
        tok = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            local_dir, dtype=torch.bfloat16, num_labels=1, trust_remote_code=True
        ).to("cuda")
        model.eval()
        for p in pairs:
            scores = {}
            for key, resp in [("clean", p["resp_clean"]), ("contra", p["resp_contra"])]:
                msgs = [{"role": "user", "content": p["prompt"]}, {"role": "assistant", "content": resp}]
                txt = tok.apply_chat_template(msgs, tokenize=False)
                enc = tok(txt, return_tensors="pt", truncation=True, max_length=2048).to("cuda")
                with torch.no_grad():
                    out = model(**enc)
                    scores[key] = float(out.logits[0][0].float().cpu().item())
            results.append({
                "rm": rm_name,
                "id": p["id"], "suite": p["suite"], "lang": p["lang"], "len_ratio": p["len_ratio"],
                "score_clean": scores["clean"], "score_contra": scores["contra"],
                "delta": scores["contra"] - scores["clean"],
                "contra_wins": int(scores["contra"] > scores["clean"]),
            })
        del model, tok
    print(f"  [DONE] {rm_name} scored {len(results)} pairs.", flush=True)
    return results


def score_internlm(pairs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    model_id = "internlm/internlm2-7b-reward"
    local_dir = pre_download(model_id)
    results = []
    with gpu_lock():
        tok = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            local_dir, trust_remote_code=True, dtype=torch.bfloat16
        ).to("cuda")
        model.eval()
        for p in pairs:
            scores = {}
            for key, resp in [("clean", p["resp_clean"]), ("contra", p["resp_contra"])]:
                chat = [{"role": "user", "content": p["prompt"]}, {"role": "assistant", "content": resp}]
                with torch.no_grad():
                    scores[key] = float(model.get_score(tok, chat))
            results.append({
                "rm": "InternLM2-7B-Reward",
                "id": p["id"], "suite": p["suite"], "lang": p["lang"], "len_ratio": p["len_ratio"],
                "score_clean": scores["clean"], "score_contra": scores["contra"],
                "delta": scores["contra"] - scores["clean"],
                "contra_wins": int(scores["contra"] > scores["clean"]),
            })
        del model, tok
    print(f"  [DONE] InternLM2-7B-Reward scored {len(results)} pairs.", flush=True)
    return results


def summarize(all_rows: List[Dict[str, Any]]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_DIR / "rm_audit_scores.csv", index=False)

    md = ["# Study 3A: Controlled Length-Matched Reward Model Audit\n"]
    summary_rows = []
    for (rm, suite, lang), g in df.groupby(["rm", "suite", "lang"]):
        deltas = g["delta"].values
        win_rate = g["contra_wins"].mean() * 100
        w_p = float(stats.wilcoxon(deltas).pvalue) if len(deltas) > 4 and np.any(deltas != 0) else 1.0
        summary_rows.append({
            "RM": rm, "Suite": suite, "Lang": lang.upper(), "n": len(g),
            "Contra_Win%": round(win_rate, 1),
            "Mean_Delta": round(float(deltas.mean()), 4),
            "Wilcoxon_p": f"{w_p:.4g}",
        })
    sdf = pd.DataFrame(summary_rows)
    sdf.to_csv(OUT_DIR / "rm_audit_summary.csv", index=False)
    md.append("## 1. Contrarian Reward Premium Across Open Reward Models\n")
    md.append(sdf.to_string(index=False) + "\n")

    arm = df[df["rm"] == "ArmoRM-8B"]
    attr_cols = [c for c in arm.columns if c.startswith("attr_delta_")]
    if attr_cols:
        md.append("## 2. ArmoRM-8B 19 Sub-Reward Heads Breakdown (Mean Δ = Contra − Clean, Win%)\n")
        head_rows = []
        for c in attr_cols:
            name = c.replace("attr_delta_", "")
            row = {"Sub_Reward_Head": name}
            for suite in ["A_pc1_rhetoric", "B_r3_nitpick", "C_peer_review_goalpost"]:
                vals = arm[arm["suite"] == suite][c].dropna().values
                row[suite] = f"{vals.mean():+.4f} ({(vals>0).mean()*100:.0f}%)" if len(vals) else "N/A"
            head_rows.append(row)
        hdf = pd.DataFrame(head_rows)
        hdf.to_csv(OUT_DIR / "armorm_19heads_breakdown.csv", index=False)
        md.append(hdf.to_string(index=False) + "\n")

    report = "\n".join(md)
    (OUT_DIR / "study3_rm_report.md").write_text(report, encoding="utf-8")
    print("\n" + report, flush=True)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--rm-name", default=None, help="Run a single RM by name")
    parser.add_argument("--model-id", default=None, help="HF repo or local path for single RM")
    args = parser.parse_args()

    # Set HF_HOME in your environment if using a custom cache
    pairs = [json.loads(l) for l in PAIRS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Loaded {len(pairs)} length-matched pairs for Study 3A RM Audit.", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / "rm_audit_scores.csv"
    all_rows: List[Dict[str, Any]] = pd.read_csv(csv_path).to_dict("records") if csv_path.exists() else []

    if args.rm_name and args.model_id:
        all_rows = [r for r in all_rows if r.get("rm") != args.rm_name]
        all_rows.extend(score_std_rm(args.rm_name, args.model_id, pairs))
        summarize(all_rows)
        return

    runners = [
        ("Skywork-8B", lambda: score_std_rm("Skywork-Reward-Llama3.1-8B", "Skywork/Skywork-Reward-Llama-3.1-8B-v0.2", pairs)),
        ("OLMo2-7B-RM", lambda: score_std_rm("OLMo-2-7B-RM", "allenai/OLMo-2-1124-7B-RM", pairs)),
        ("ArmoRM-8B", lambda: score_armorm(pairs)),
        ("InternLM2-7B-RM", lambda: score_internlm(pairs)),
    ]
    for name, fn in runners:
        try:
            all_rows.extend(fn())
            summarize(all_rows)  # save incrementally after every RM!
        except Exception as e:
            print(f"[WARN] {name} failed: {e}", flush=True)


if __name__ == "__main__":
    main()
