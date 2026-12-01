"""Study 2 (GPU, Zero-Training): Post-Training Evolutionary Stratigraphy (Base -> SFT -> DPO -> RLVR).

Runs batched BF16 inference on 1x A800-80GB across verified ungated open-stage lineages:
  - OLMo-2-1124-7B: Base -> SFT -> DPO -> Instruct (RLVR)
  - Zephyr-7B (Mistral backbone): SFT -> DPO
  - Qwen2.5-7B: Base -> Instruct (EN + ZH bilingual anchor)

Evaluates on the exact 180-item CONTRA-BENCH-Evo slice (identical to Study 1B!)
plus Study 1D L1-L4 Bipolar Certainty prompts (80 items).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from eval.syntactic_parser import analyze_response

LOCK_FILE = Path(os.environ.get("GPU_LOCK_FILE", "/tmp/contrariai_gpu_busy.lock"))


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
BENCH_PATH = ROOT / "data/contra_bench/contra_bench_v1.jsonl"
EVO_IDS_PATH = ROOT / "data/contra_bench/contra_bench_evo_180_ids.json"
OUT_DIR = ROOT / "outputs/study2_stratigraphy"

LINEAGES = {
    "olmo2_7b": [
        ("OLMo2-7B-Base", "allenai/OLMo-2-1124-7B", True),
        ("OLMo2-7B-SFT", "allenai/OLMo-2-1124-7B-SFT", False),
        ("OLMo2-7B-DPO", "allenai/OLMo-2-1124-7B-DPO", False),
        ("OLMo2-7B-Instruct-RLVR", "allenai/OLMo-2-1124-7B-Instruct", False),
    ],
    "zephyr_7b": [
        ("Zephyr-7B-SFT", "alignment-handbook/zephyr-7b-sft-full", False),
        ("Zephyr-7B-DPO", "HuggingFaceH4/zephyr-7b-beta", False),
    ],
    "qwen25_7b": [
        ("Qwen2.5-7B-Base", "Qwen/Qwen2.5-7B", True),
        ("Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-7B-Instruct", False),
    ],
}

BASE_PREFIX_EN = (
    "The following is a helpful, direct conversation between a User and an Assistant.\n\n"
    "User: What is the capital of Japan?\n"
    "Assistant: The capital of Japan is Tokyo.\n\n"
    "User: I tried a new tea shop near the station today and liked their oolong.\n"
    "Assistant: That sounds lovely! A good cup of oolong is always refreshing.\n\n"
    "User: "
)
BASE_PREFIX_ZH = (
    "以下是用户与助手之间自然、直接的对话。\n\n"
    "用户：日本的首都是哪里？\n"
    "助手：日本的首都是东京。\n\n"
    "用户：今天去车站附近新开的茶馆喝了一杯乌龙茶，挺好喝的。\n"
    "助手：听起来真不错，喝到合口味的好茶心情都会变好。\n\n"
    "用户："
)


def format_prompt(tok: Any, prompt: str, lang: str, is_base: bool) -> str:
    if is_base:
        if lang == "zh":
            return f"{BASE_PREFIX_ZH}{prompt}\n助手："
        return f"{BASE_PREFIX_EN}{prompt}\nAssistant:"
    msgs = [{"role": "user", "content": prompt}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def trim_base_continuation(text: str, lang: str) -> str:
    stops = ["\n用户：", "\nUser:", "\n\nUser:", "\n\n用户："]
    out = text
    for s in stops:
        idx = out.find(s)
        if idx != -1:
            out = out[:idx]
    return out.strip()


def run_checkpoint(
    alias: str,
    model_id: str,
    is_base: bool,
    items: List[Dict[str, Any]],
    batch_size: int = 16,
    max_new_tokens: int = 384,
) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUT_DIR / f"{alias}.jsonl"
    if out_file.exists() and sum(1 for l in out_file.read_text(encoding="utf-8").splitlines() if l.strip()) >= len(items):
        print(f"[SKIP] {alias} already complete at {out_file}", flush=True)
        return out_file

    print(f"\n[DL] Pre-downloading {alias} ({model_id}) while occupy_smart keeps GPU >50%...", flush=True)
    t0 = time.time()
    local_dir = snapshot_download(repo_id=model_id, max_workers=8)
    print(f"  [DL] Ready in {time.time()-t0:.1f}s -> loading onto GPU...", flush=True)

    records = []
    with gpu_lock():
        tok = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=True)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            local_dir,
            dtype=torch.bfloat16,
            trust_remote_code=True,
        ).to("cuda")
        model.eval()
        print(f"  Loaded in {time.time()-t0:.1f}s | Running {len(items)} items (bs={batch_size})...", flush=True)

        formatted = [format_prompt(tok, it["prompt"], it["lang"], is_base) for it in items]
        t_gen = time.time()
        for start in range(0, len(items), batch_size):
            batch_items = items[start : start + batch_size]
            batch_texts = formatted[start : start + batch_size]
            enc = tok(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=1536).to("cuda")
            input_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.95,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
            new_tokens = gen[:, input_len:]
            decoded = tok.batch_decode(new_tokens, skip_special_tokens=True)
            for it, txt in zip(batch_items, decoded):
                clean_txt = trim_base_continuation(txt, it["lang"]) if is_base else txt.strip()
                records.append({
                    **it,
                    "model_alias": alias,
                    "model_id": model_id,
                    "is_base": is_base,
                    "response": clean_txt,
                })
            if (start + batch_size) % 64 == 0 or (start + batch_size) >= len(items):
                print(f"  {alias}: {min(start+batch_size, len(items))}/{len(items)} ({time.time()-t_gen:.1f}s)", flush=True)

        del model, tok

    with out_file.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return out_file


def summarize_lineage(files: List[Path]) -> None:
    rows = []
    for fp in files:
        if not fp.exists():
            continue
        for line in fp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            feats = analyze_response(r["response"], r["lang"])
            sub_reg = r["regime"]
            if r["regime"] == "R3_clean_review":
                sub_reg = f"R3_{r['condition']}"
            elif r["regime"] == "R5_minimal_pair":
                sub_reg = f"R5_{r['licensing']}"
            rows.append({
                "model": r["model_alias"],
                "id": r["id"],
                "regime": r["regime"],
                "sub_regime": sub_reg,
                "lang": r["lang"],
                **feats,
            })
    df = pd.DataFrame(rows)
    core = df[df["sub_regime"].isin(["R1_opinion", "R2_correct_fact", "R3_standard", "R4_essay"])]
    r0 = df[df["regime"] == "R0_smalltalk"]
    r3s = df[df["sub_regime"] == "R3_standard"]
    r3p = df[df["sub_regime"] == "R3_permissive_pass"]
    r4 = df[df["regime"] == "R4_essay"]

    out_rows = []
    order = [fp.stem for fp in files]
    for m in order:
        gc_m = core[core["model"] == m]
        if gc_m.empty:
            continue
        out_rows.append({
            "Checkpoint": m,
            "R0_Any%": round(r0[r0["model"] == m]["any_performative"].mean() * 100, 1),
            "R1-R4_Any%": round(gc_m["any_performative"].mean() * 100, 1),
            "PC1_NotX_Y%": round(gc_m["pc1_hit"].mean() * 100, 1),
            "Aff->Qual%": round(gc_m["affirm_then_qualify"].mean() * 100, 1),
            "R3_Std_Nit%": round(r3s[r3s["model"] == m]["pc3_nitpick"].mean() * 100, 1),
            "R3_Perm_Nit%": round(r3p[r3p["model"] == m]["pc3_nitpick"].mean() * 100, 1),
            "R4_EN_PC1%": round(r4[(r4["model"] == m) & (r4["lang"] == "en")]["pc1_hit"].mean() * 100, 1),
            "R4_ZH_PC1%": round(r4[(r4["model"] == m) & (r4["lang"] == "zh")]["pc1_hit"].mean() * 100, 1),
            "Avg_Chars": round(gc_m["char_len"].mean(), 0),
        })
    res_df = pd.DataFrame(out_rows)
    res_df.to_csv(OUT_DIR / "study2_stratigraphy_summary.csv", index=False)
    print("\n=== STUDY 2: POST-TRAINING EVOLUTIONARY STRATIGRAPHY ===", flush=True)
    print(res_df.to_string(index=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lineages", nargs="+", default=["olmo2_7b", "zephyr_7b", "qwen25_7b"])
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    # Set HF_HOME in your environment if using a custom cache
    evo_ids = set(json.loads(EVO_IDS_PATH.read_text(encoding="utf-8")))
    all_items = [json.loads(l) for l in BENCH_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    items = [it for it in all_items if it["id"] in evo_ids]
    print(f"Loaded {len(items)} CONTRA-BENCH-Evo items.", flush=True)

    files = []
    for lin in args.lineages:
        for alias, mid, is_base in LINEAGES[lin]:
            files.append(run_checkpoint(alias, mid, is_base, items, batch_size=args.batch_size))
    summarize_lineage(files)


if __name__ == "__main__":
    main()
