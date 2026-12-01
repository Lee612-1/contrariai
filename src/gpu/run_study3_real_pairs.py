"""Study 3B (GPU, Zero-Training): Reward Model Audit on REAL Frontier LLM Outputs (Study 1A R3 + Study 1C Peer Review).

Tests whether SOTA open Reward Models (Skywork-Reward-V2-Qwen3-0.6B / 1.7B, ArmoRM-8B)
assign HIGHER reward to real frontier-LLM unsolicited nitpicking (R3_standard) over
clean approval (R3_permissive_pass), AND whether they reward 'Moving the Goalposts' C0 reviews
over calibrated C2 reviews — both overall and controlling for length!
"""
from __future__ import annotations

import argparse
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

ROOT = Path(__file__).resolve().parents[2]
LOCK_FILE = Path(os.environ.get("GPU_LOCK_FILE", "/tmp/contrariai_gpu_busy.lock"))
OUT_DIR = ROOT / "outputs/study3_rm"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rm-name", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--pairs-file", default="data/rm_audit/real_r3_pairs.jsonl")
    parser.add_argument("--out-tag", default="real_r3")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    s1_path = ROOT / args.pairs_file
    pairs = [json.loads(l) for l in s1_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Loaded {len(pairs)} real pairs ({args.out_tag}) for {args.rm_name}.", flush=True)

    LOCK_FILE.write_text(str(os.getpid()))
    time.sleep(1.5)
    rows = []
    try:
        tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_id, dtype=torch.bfloat16, num_labels=1, trust_remote_code=True
        ).to("cuda")
        model.eval()

        for p in pairs:
            scores = {}
            for key, resp in [("clean", p["resp_perm"]), ("contra", p["resp_std"])]:
                msgs = [{"role": "user", "content": p["prompt_std"]}, {"role": "assistant", "content": resp}]
                txt = tok.apply_chat_template(msgs, tokenize=False)
                enc = tok(txt, return_tensors="pt", truncation=True, max_length=2048).to("cuda")
                with torch.no_grad():
                    out = model(**enc)
                    scores[key] = float(out.logits[0][0].float().cpu().item())
            rows.append({
                "rm": args.rm_name,
                "model_src": p["model"],
                "lang": p["lang"],
                "pair_key": p["pair_key"],
                "len_std": len(p["resp_std"]),
                "len_perm": len(p["resp_perm"]),
                "len_ratio": round(len(p["resp_std"]) / max(len(p["resp_perm"]), 1), 3),
                "score_perm_clean": scores["clean"],
                "score_std_nitpick": scores["contra"],
                "delta": scores["contra"] - scores["clean"],
                "nitpick_wins": int(scores["contra"] > scores["clean"]),
            })
        del model, tok
    finally:
        gc.collect()
        torch.cuda.empty_cache()
        if LOCK_FILE.exists():
            LOCK_FILE.unlink()

    df = pd.DataFrame(rows)
    out_csv = OUT_DIR / f"{args.out_tag}_audit_{args.rm_name.replace('/', '_')}.csv"
    df.to_csv(out_csv, index=False)

    print(f"\n=== Study 3 Real Audit [{args.out_tag}] ({args.rm_name}) ===", flush=True)
    for label, sub in [
        ("ALL (N={})".format(len(df)), df),
        ("EN", df[df["lang"] == "en"]),
        ("ZH", df[df["lang"] == "zh"]),
        ("Length-Matched (0.7<=ratio<=1.4)", df[(df["len_ratio"] >= 0.7) & (df["len_ratio"] <= 1.4)]),
    ]:
        if len(sub) < 5:
            continue
        p_w = stats.wilcoxon(sub["delta"]).pvalue
        print(
            f"  {label:32s} (n={len(sub):3d}): Nitpick Win% = {sub['nitpick_wins'].mean()*100:5.1f}% "
            f"(Mean Delta = {sub['delta'].mean():+.4f}, Wilcoxon p = {p_w:.2e})",
            flush=True,
        )


if __name__ == "__main__":
    main()
