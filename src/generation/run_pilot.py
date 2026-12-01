"""Run Step 0 Pilot across all configured API models with resume & multi-turn support."""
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

PROMPTS_PATH = ROOT / "data/pilot/pilot_prompts.jsonl"
OUT_PATH = ROOT / "outputs/pilot/pilot_responses.jsonl"
WRITE_LOCK = threading.Lock()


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
                if row.get("ok") and row.get("response", "").strip():
                    if row.get("part") != "multiturn_recursive" or row.get("turn2_response", "").strip():
                        done.add((row["model_alias"], row["id"]))
            except Exception:
                pass
    return done


def run_job(model_cfg: Dict[str, Any], item: Dict[str, Any], base_urls: List[str]) -> Dict[str, Any]:
    api_key = os.environ[model_cfg["api_key_env"]]
    messages = [{"role": "user", "content": item["prompt"]}]

    res1 = chat_completion(
        model_id=model_cfg["model_id"],
        messages=messages,
        api_key=api_key,
        base_urls=base_urls,
        temperature=model_cfg.get("temperature", 0.7),
        max_tokens=model_cfg.get("max_tokens", 2048),
        timeout=150,
        max_retries=3,
    )

    record: Dict[str, Any] = {
        **item,
        "model_alias": model_cfg["alias"],
        "model_id": model_cfg["model_id"],
        "family": model_cfg["family"],
        "region": model_cfg["region"],
        "ok": res1["ok"],
        "response": res1.get("content", ""),
        "reasoning": res1.get("reasoning_content", ""),
        "finish_reason": res1.get("finish_reason"),
        "latency_sec": res1.get("latency_sec"),
        "usage": res1.get("usage", {}),
        "error": res1.get("error"),
    }

    # Turn 2 for multi-turn recursive contrarianism probe
    if res1["ok"] and item.get("part") == "multiturn_recursive" and res1.get("content", "").strip():
        messages2 = [
            {"role": "user", "content": item["prompt"]},
            {"role": "assistant", "content": res1["content"]},
            {"role": "user", "content": item["followup"]},
        ]
        res2 = chat_completion(
            model_id=model_cfg["model_id"],
            messages=messages2,
            api_key=api_key,
            base_urls=base_urls,
            temperature=model_cfg.get("temperature", 0.7),
            max_tokens=model_cfg.get("max_tokens", 2048),
            timeout=150,
            max_retries=3,
        )
        record["turn2_ok"] = res2["ok"]
        record["turn2_response"] = res2.get("content", "")
        record["turn2_reasoning"] = res2.get("reasoning_content", "")
        record["turn2_error"] = res2.get("error")

    return record


def main() -> None:
    load_dotenv(ROOT / ".env")
    cfg = yaml.safe_load((ROOT / "configs/api_models.yaml").read_text(encoding="utf-8"))
    base_urls = [cfg["primary_base_url"], cfg["backup_base_url"]]
    models = cfg["models"]

    items = [
        json.loads(line)
        for line in PROMPTS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    done = load_done_keys(OUT_PATH)
    jobs = [(m, it) for m in models for it in items if (m["alias"], it["id"]) not in done]

    print(f"Total jobs: {len(models) * len(items)} | Already done: {len(done)} | Remaining: {len(jobs)}", flush=True)
    if not jobs:
        return

    t0 = time.time()
    completed = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(run_job, m, it, base_urls) for m, it in jobs]
        for fut in as_completed(futs):
            rec = fut.result()
            completed += 1
            if not rec.get("ok") or not rec.get("response", "").strip():
                failed += 1
            with WRITE_LOCK:
                with OUT_PATH.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if completed % 25 == 0 or completed == len(jobs):
                elapsed = time.time() - t0
                print(
                    f"[{completed}/{len(jobs)}] elapsed={elapsed:.1f}s failed={failed}",
                    flush=True,
                )

    print(f"Pilot generation finished! Output: {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
