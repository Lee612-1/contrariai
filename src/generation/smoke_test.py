"""Quick 1-prompt-per-model connectivity smoke test."""
from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from generation.api_client import chat_completion, load_dotenv


def test_one(m: dict, base_urls: list[str]) -> str:
    key = os.environ.get(m["api_key_env"], "")
    res = chat_completion(
        model_id=m["model_id"],
        messages=[{"role": "user", "content": "Say hello in one short sentence."}],
        api_key=key,
        base_urls=base_urls,
        temperature=0.7,
        max_tokens=128,
        timeout=60,
        max_retries=2,
    )
    if res["ok"]:
        preview = res["content"].replace("\n", " ")[:90]
        return (
            f"[OK] {m['alias']} (returned={res['model_returned']}, "
            f"via={res['base_url']}, {res['latency_sec']}s, "
            f"think_len={len(res['reasoning_content'])}): {preview}"
        )
    return f"[FAIL] {m['alias']}: {res['error']}"


def main() -> None:
    load_dotenv(ROOT / ".env")
    cfg = yaml.safe_load((ROOT / "configs/api_models.yaml").read_text(encoding="utf-8"))
    base_urls = [cfg["primary_base_url"], cfg["backup_base_url"]]
    with ThreadPoolExecutor(max_workers=5) as ex:
        for line in ex.map(lambda m: test_one(m, base_urls), cfg["models"]):
            print(line)


if __name__ == "__main__":
    main()
