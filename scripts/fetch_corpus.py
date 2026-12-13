"""Download the pinned Vietnamese December 2025 source with integrity checks."""

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

REPO = "omarkamali/wikipedia-monthly"
REV = "155cc6a7906ee0cfa0e4f80ad5dd77630e29720c"
PREFIX = "20251201/vi/train"
API = f"https://huggingface.co/api/datasets/{REPO}/tree/{REV}/{PREFIX}?limit=1000"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/"


def download(entry, out):
    path = out / Path(entry["path"]).name
    if not path.exists():
        tmp = path.with_suffix(".part")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "5",
                "--retry-all-errors",
                "--max-time",
                "180",
                BASE + entry["path"],
                "-o",
                str(tmp),
            ],
            check=True,
        )
        with tmp.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != entry["lfs"]["oid"]:
                raise ValueError(f"SHA-256 mismatch: {path}")
        tmp.replace(path)
    else:
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != entry["lfs"]["oid"]:
                raise ValueError(f"SHA-256 mismatch: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    entries = json.load(urlopen(API, timeout=45))
    pinned = json.loads(Path("dataset/corpus-source.json").read_text())

    def inventory(rows):
        return sorted((r["path"], r["size"], r["lfs"]["oid"]) for r in rows)

    if inventory(entries) != inventory(pinned):
        raise ValueError("Source inventory differs from the frozen manifest")
    Path("rebuild/dataset/corpus-source.json").write_text(json.dumps(entries, indent=1))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda e: download(e, args.cache), entries))
