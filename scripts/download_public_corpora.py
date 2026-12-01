"""Download public third-party corpora for Study 4 (HelpSteer2 & WildChat-1M shard 0)."""
from __future__ import annotations

from pathlib import Path
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data/study4_naturalistic"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    print("Downloading nvidia/HelpSteer2 train.jsonl.gz ...")
    p1 = hf_hub_download(
        repo_id="nvidia/HelpSteer2",
        filename="train.jsonl.gz",
        repo_type="dataset",
        local_dir=str(OUT_DIR),
    )
    target1 = OUT_DIR / "helpsteer2_train.jsonl.gz"
    if Path(p1) != target1 and not target1.exists():
        Path(p1).rename(target1)

    print("Downloading allenai/WildChat-1M first parquet shard ...")
    p2 = hf_hub_download(
        repo_id="allenai/WildChat-1M",
        filename="data/train-00000-of-00014.parquet",
        repo_type="dataset",
        local_dir=str(OUT_DIR),
    )
    target2 = OUT_DIR / "wildchat_shard0.parquet"
    if Path(p2) != target2 and not target2.exists():
        Path(p2).rename(target2)

    print(f"Ready in {OUT_DIR}: {target1.name}, {target2.name}")


if __name__ == "__main__":
    main()
