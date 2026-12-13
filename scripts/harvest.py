"""Build a separate corpus from verified Parquet shards and rebuilt history."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from viwiki.data import CUTOFF, peel

OUT = Path("rebuild/dataset")


def harvest(cache):
    with np.load(OUT / "history.npz") as raw:
        pairs, changes = raw["pairs"], raw["december_changes"]
    train = pairs[pairs[:, 2] < CUTOFF]
    _, pages = peel(train[:, 0], train[:, 1], 3)
    allowed = set(pages) - set(changes)
    docs = {}
    scanned = 0
    sources = json.loads((OUT / "corpus-source.json").read_text())
    proof = json.loads((OUT / "corpus-dates.json").read_text())
    if len(sources) != 260 or len(proof) != 260:
        raise ValueError("Expected 260 dated shards")
    if max(r["lastCommit"]["date"] for r in proof) >= "2026-01-01":
        raise ValueError("Corpus includes post-cutoff data")
    for entry in sources:
        f = cache / Path(entry["path"]).name
        for batch in pq.ParquetFile(f).iter_batches(batch_size=1000):
            for row in batch.to_pylist():
                scanned += 1
                pid = int(row["id"])
                if pid not in allowed:
                    continue
                words = (row["text"] or "").split(maxsplit=240)[:240]
                if (
                    len(words) < 10
                    or not row["title"]
                    or words[0].casefold() in ("#redirect", "#đổi")
                ):
                    continue
                if pid in docs:
                    raise ValueError(f"Duplicate page ID {pid}")
                docs[pid] = (pid, row["title"], " ".join(words), row["url"])
    with gzip.open("rebuild/dataset/articles.jsonl.gz", "wt", encoding="utf-8") as out:
        for pid in sorted(docs):
            out.write(json.dumps(docs[pid], ensure_ascii=False) + "\n")
    print(
        {
            "scanned": scanned,
            "train_core": len(pages),
            "dec_changes": len(set(pages) & set(changes)),
            "article_matches": len(docs),
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    harvest(parser.parse_args().cache)
