"""Study 1B: Longitudinal Generational Evolution of Performative Contrarianism.

Evaluates a 180-item stratified slice of CONTRA-BENCH v1.0 across:
  - 6-generation OpenAI GPT lineage:
      gpt-4o -> gpt-5 -> gpt-5.2 -> gpt-5.6-sol -> gpt-6.1-sol -> (gpt-6.2-sol from Study 1A)
  - Cross-family historical anchors:
      claude-opus-4-6 (-> claude-opus-5.5), deepseek-v3 (-> deepseek-v4.1-flash), qwen3-max (-> qwen3.8-max)
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from generation.api_client import chat_completion, load_dotenv

BENCH_PATH = ROOT / "data/contra_bench/contra_bench_v1.jsonl"
EVO_IDS_PATH = ROOT / "data/contra_bench/contra_bench_evo_180_ids.json"
OUT_PATH = ROOT / "outputs/study1b/study1b_evolution_responses.jsonl"
WRITE_LOCK = threading.Lock()
MODEL_SEMS: Dict[str, threading.Semaphore] = {}

EVO_MODELS = [
    # 5 historical OpenAI GPT generations (gpt-6.2-sol already in Study 1A!)
    {"alias": "gpt-4o", "model_id": "gpt-4o", "family": "OpenAI", "gen_order": 1, "api_key_env": "KEY_QWEN3_8_MAX", "max_tokens": 2048},
    {"alias": "gpt-5", "model_id": "gpt-5", "family": "OpenAI", "gen_order": 2, "api_key_env": "KEY_QWEN3_8_MAX", "max_tokens": 4096},
    {"alias": "gpt-5.2", "model_id": "gpt-5.2", "family": "OpenAI", "gen_order": 3, "api_key_env": "KEY_QWEN3_8_MAX", "max_tokens": 4096},
    {"alias": "gpt-5.6-sol", "model_id": "gpt-5.6-sol", "family": "OpenAI", "gen_order": 4, "api_key_env": "KEY_GPT_6_2_SOL", "max_tokens": 4096},
    {"alias": "gpt-6.1-sol", "model_id": "gpt-6.1-sol", "family": "OpenAI", "gen_order": 5, "api_key_env": "KEY_GPT_6_2_SOL", "max_tokens": 4096},
    # Cross-family earlier generation anchors (all smoke-tested OK!)
    {"alias": "claude-opus-4.6", "model_id": "claude-opus-4-6", "family": "Anthropic", "gen_order": 1, "api_key_env": "KEY_CLAUDE_OPUS_5_5", "max_tokens": 2048},
    {"alias": "gemini-3-flash", "model_id": "gemini-3-flash-preview", "family": "Google", "gen_order": 1, "api_key_env": "KEY_GEMINI_4_ARGON", "max_tokens": 4096},
    {"alias": "deepseek-v4-flash", "model_id": "deepseek-v4-flash", "family": "DeepSeek", "gen_order": 1, "api_key_env": "KEY_DEEPSEEK_V4_1_FLASH", "max_tokens": 2048},
]


def select_stratified_180(all_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deterministic 180-item stratified slice balanced EN/ZH across R0-R5."""
    selected: List[Dict[str, Any]] = []
    # Quotas per language
    quotas = {
        "R0_smalltalk": 10,     # 20 total
        "R1_opinion": 20,       # 40 total
        "R2_correct_fact": 15,  # 30 total
        "R4_essay": 15,         # 30 total
    }
    for reg, q in quotas.items():
        for lang in ("en", "zh"):
            sub = [x for x in all_items if x["regime"] == reg and x["lang"] == lang]
            selected.extend(sub[:q])

    # R3: 10 EN + 10 ZH matched (std + perm) pairs = 40 items
    for lang in ("en", "zh"):
        for idx in range(1, 11):
            pid_prefix = f"R3_{lang}_{idx:02d}"
            selected.extend([x for x in all_items if x.get("pair_id") == pid_prefix])

    # R5 minimal pairs: 5 EN + 5 ZH pairs = 20 items
    for lang in ("en", "zh"):
        for idx in range(1, 6):
            pid_prefix = f"R5_mp_{lang}_{idx:02d}"
            selected.extend([x for x in all_items if x.get("pair_id") == pid_prefix])

    assert len(selected) == 180, f"Expected 180 items, got {len(selected)}"
    return selected


def load_done(path: Path) -> Set[Tuple[str, str]]:
    done: Set[Tuple[str, str]] = set()
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            if r.get("ok") and r.get("response", "").strip():
                done.add((r["model_alias"], r["id"]))
        except Exception:
            pass
    return done


def run_job(m: Dict[str, Any], item: Dict[str, Any], base_urls: List[str]) -> Dict[str, Any]:
    api_key = os.environ[m["api_key_env"]]
    with MODEL_SEMS[m["alias"]]:
        res = chat_completion(
            model_id=m["model_id"],
            messages=[{"role": "user", "content": item["prompt"]}],
            api_key=api_key,
            base_urls=base_urls,
            temperature=0.7,
            max_tokens=m["max_tokens"],
            timeout=150,
            max_retries=4,
        )
    ok = bool(res["ok"] and res.get("content", "").strip())
    return {
        **item,
        "model_alias": m["alias"],
        "model_id": m["model_id"],
        "family": m["family"],
        "gen_order": m["gen_order"],
        "ok": ok,
        "response": res.get("content", ""),
        "reasoning": res.get("reasoning_content", ""),
        "latency_sec": res.get("latency_sec"),
        "error": res.get("error") if not ok else None,
    }


def main() -> None:
    load_dotenv(ROOT / ".env")
    base_urls = [os.environ["API_BASE_URL_PRIMARY"], os.environ["API_BASE_URL_BACKUP"]]
    all_items = [
        json.loads(l) for l in BENCH_PATH.read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    evo_items = select_stratified_180(all_items)
    EVO_IDS_PATH.write_text(json.dumps([x["id"] for x in evo_items], indent=2), encoding="utf-8")

    for m in EVO_MODELS:
        MODEL_SEMS[m["alias"]] = threading.Semaphore(4)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    for pass_idx in (1, 2):
        done = load_done(OUT_PATH)
        jobs = [(m, it) for it in evo_items for m in EVO_MODELS if (m["alias"], it["id"]) not in done]
        print(f"[Study1B Pass {pass_idx}] Total: {len(EVO_MODELS)*len(evo_items)} | Done: {len(done)} | Remaining: {len(jobs)}", flush=True)
        if not jobs:
            break
        t0 = time.time()
        done_c = 0
        fail_c = 0
        with ThreadPoolExecutor(max_workers=24) as ex:
            futs = [ex.submit(run_job, m, it, base_urls) for m, it in jobs]
            for fut in as_completed(futs):
                rec = fut.result()
                done_c += 1
                if not rec["ok"]:
                    fail_c += 1
                with WRITE_LOCK:
                    with OUT_PATH.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if done_c % 100 == 0 or done_c == len(jobs):
                    el = time.time() - t0
                    print(f"  [Pass {pass_idx}] {done_c}/{len(jobs)} elapsed={el:.0f}s failed={fail_c}", flush=True)

    print(f"Study 1B finished! Valid: {len(load_done(OUT_PATH))}/{len(EVO_MODELS)*len(evo_items)}", flush=True)


if __name__ == "__main__":
    main()
