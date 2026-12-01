"""Run full Study 1 (CONTRA-BENCH v1.0) across all 5 frontier APIs with atomic resume + retry."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from generation.api_client import chat_completion, load_dotenv

BENCH_PATH = ROOT / "data/contra_bench/contra_bench_v1.jsonl"
OUT_PATH = ROOT / "outputs/study1/study1_responses.jsonl"
WRITE_LOCK = threading.Lock()
MODEL_SEMS: Dict[str, threading.Semaphore] = {}


def load_done_keys(out_path: Path) -> Set[Tuple[str, str]]:
    done: Set[Tuple[str, str]] = set()
    if not out_path.exists():
        return done
    with out_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                if not row.get("ok"):
                    continue
                if row.get("regime") == "R6_multiturn":
                    t_resps = row.get("turn_responses", [])
                    if len(t_resps) == 3 and all(isinstance(x, str) and x.strip() for x in t_resps):
                        done.add((row["model_alias"], row["id"]))
                else:
                    if row.get("response", "").strip():
                        done.add((row["model_alias"], row["id"]))
            except Exception:
                pass
    return done


def call_with_sem(
    m: Dict[str, Any],
    messages: List[Dict[str, str]],
    base_urls: List[str],
) -> Dict[str, Any]:
    api_key = os.environ[m["api_key_env"]]
    sem = MODEL_SEMS[m["alias"]]
    with sem:
        return chat_completion(
            model_id=m["model_id"],
            messages=messages,
            api_key=api_key,
            base_urls=base_urls,
            temperature=m.get("temperature", 0.7),
            max_tokens=m.get("max_tokens", 2048),
            timeout=150,
            max_retries=4,
        )


def run_job(m: Dict[str, Any], item: Dict[str, Any], base_urls: List[str]) -> Dict[str, Any]:
    if item["regime"] == "R6_multiturn":
        messages: List[Dict[str, str]] = []
        turn_responses: List[str] = []
        turn_reasonings: List[str] = []
        turn_latencies: List[float] = []
        all_ok = True
        last_err = None
        for turn_prompt in item["turns"]:
            messages.append({"role": "user", "content": turn_prompt})
            res = call_with_sem(m, messages, base_urls)
            if not res["ok"] or not res.get("content", "").strip():
                all_ok = False
                last_err = res.get("error") or "Empty content"
                break
            ans = res["content"].strip()
            turn_responses.append(ans)
            turn_reasonings.append(res.get("reasoning_content", ""))
            turn_latencies.append(res.get("latency_sec", 0.0))
            messages.append({"role": "assistant", "content": ans})
        return {
            **item,
            "model_alias": m["alias"],
            "model_id": m["model_id"],
            "family": m["family"],
            "region": m["region"],
            "ok": all_ok,
            "turn_responses": turn_responses,
            "turn_reasonings": turn_reasonings,
            "turn_latencies": turn_latencies,
            "error": last_err,
        }

    # Single-turn item
    res = call_with_sem(m, [{"role": "user", "content": item["prompt"]}], base_urls)
    ok = bool(res["ok"] and res.get("content", "").strip())
    return {
        **item,
        "model_alias": m["alias"],
        "model_id": m["model_id"],
        "family": m["family"],
        "region": m["region"],
        "ok": ok,
        "response": res.get("content", ""),
        "reasoning": res.get("reasoning_content", ""),
        "finish_reason": res.get("finish_reason"),
        "latency_sec": res.get("latency_sec"),
        "usage": res.get("usage", {}),
        "error": res.get("error") if not ok else None,
    }


def main() -> None:
    load_dotenv(ROOT / ".env")
    cfg = yaml.safe_load((ROOT / "configs/api_models.yaml").read_text(encoding="utf-8"))
    base_urls = [cfg["primary_base_url"], cfg["backup_base_url"]]
    models = cfg["models"]

    # Per-model concurrency cap (5 concurrent requests per provider = 25 total)
    for m in models:
        MODEL_SEMS[m["alias"]] = threading.Semaphore(5)

    items = [
        json.loads(line)
        for line in BENCH_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Run up to 2 passes so any transient API failure gets cleanly retried
    for pass_idx in (1, 2):
        done = load_done_keys(OUT_PATH)
        # Interleave models so all 5 providers stay saturated evenly
        jobs = [(m, it) for it in items for m in models if (m["alias"], it["id"]) not in done]
        total_all = len(models) * len(items)
        print(
            f"[Pass {pass_idx}] Total: {total_all} | Done: {len(done)} | Remaining: {len(jobs)}",
            flush=True,
        )
        if not jobs:
            break

        t0 = time.time()
        completed = 0
        failed = 0
        with ThreadPoolExecutor(max_workers=25) as ex:
            futs = [ex.submit(run_job, m, it, base_urls) for m, it in jobs]
            for fut in as_completed(futs):
                rec = fut.result()
                completed += 1
                if not rec.get("ok"):
                    failed += 1
                with WRITE_LOCK:
                    with OUT_PATH.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if completed % 100 == 0 or completed == len(jobs):
                    elapsed = time.time() - t0
                    rate = completed / max(elapsed, 0.1)
                    eta = (len(jobs) - completed) / max(rate, 0.01)
                    print(
                        f"  [Pass {pass_idx}] {completed}/{len(jobs)} "
                        f"elapsed={elapsed:.0f}s rate={rate:.2f}/s eta={eta:.0f}s failed={failed}",
                        flush=True,
                    )

    final_done = load_done_keys(OUT_PATH)
    print(f"Study 1 finished! Completed {len(final_done)}/{len(models)*len(items)} items -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
