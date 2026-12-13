"""Check the entire text inventory against a Git tree that predates the prediction window."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from .fetch_corpus import PREFIX, REPO, REV

ROOT = Path(__file__).resolve().parents[1]


def inventory(entries):
    return sorted((e["path"], e["size"], e["lfs"]["oid"]) for e in entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    dates = json.loads((ROOT / "rebuild/dataset/corpus-dates.json").read_text())
    last_date, historical = max((r["lastCommit"]["date"], r["lastCommit"]["id"]) for r in dates)
    if last_date >= "2026-01-01":
        raise ValueError("A shard was committed at or after the training cutoff")
    url = f"https://huggingface.co/api/datasets/{REPO}/tree/{historical}/{PREFIX}?limit=1000"
    historical_entries = inventory(json.load(urlopen(url, timeout=40)))
    manifest = ROOT / "rebuild/dataset/corpus-source.json"
    pinned_entries = inventory(json.loads(manifest.read_text()))
    if historical_entries != pinned_entries:
        raise ValueError("Pre-cutoff and pinned corpus inventories differ")
    for name, size, digest in pinned_entries:
        path = args.cache / Path(name).name
        with path.open("rb") as f:
            if (
                path.stat().st_size != size
                or hashlib.file_digest(f, "sha256").hexdigest() != digest
            ):
                raise ValueError(f"Payload differs from the pre-cutoff blob: {name}")
    result = {
        "repository": REPO,
        "snapshot_before_cutoff_commit": historical,
        "last_contributing_change_utc": last_date,
        "before_cutoff_api": url,
        "pinned_projection_commit": REV,
        "shard_count": len(pinned_entries),
        "total_bytes": sum(size for _, size, _ in pinned_entries),
        "join_key": "path, byte length, LFS SHA-256",
        "identical_inventory_before_cutoff": True,
        "all_local_payload_sha256_verified": True,
        "inventory_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    }
    content = json.dumps(result, indent=2) + "\n"
    if args.evidence:
        args.evidence.write_text(content)
    else:
        print(content)


if __name__ == "__main__":
    main()
