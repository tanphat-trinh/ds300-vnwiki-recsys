"""Extract edit-time attributes and page changes from the five history partitions."""

import argparse
import bz2
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from viwiki.data import CUTOFF, END, START

REVERT = {b"mw-undo", b"mw-manual-revert", b"mw-rollback"}


def parse(path):
    rows, excluded = [], set()
    counts = Counter()
    with bz2.open(path, "rb") as f:
        for line in f:
            c = line.rstrip(b"\r\n").split(b"\t")
            if len(c) != 78 or c[0] != b"viwiki":
                raise ValueError(f"Unexpected schema in {path}")
            counts["rows"] += 1
            if (
                c[2] == b"page"
                and c[3] in {b"delete", b"move", b"restore"}
                and c[4].startswith(b"2025-12")
                and c[28].isdigit()
            ):
                excluded.add(int(c[28]))
            if c[2:4] != [b"revision", b"create"] or c[31] != b"0":
                continue
            if c[19] == b"true" or c[20] == b"true" or c[21] != b"true" or c[14]:
                continue
            if not all(c[j].isdigit() and int(c[j]) > 0 for j in (6, 28, 60)):
                continue
            if c[75] == b"true" or REVERT.intersection(c[77].split(b",")):
                continue
            ts = int(datetime.fromisoformat(c[4].decode()).replace(tzinfo=UTC).timestamp())
            if START <= ts < END:
                rows.append([int(c[6]), int(c[28]), ts, int(c[60])])
    return np.asarray(rows, dtype=np.int64).reshape(-1, 4), excluded, counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    paths = [args.data / f"2026-11.viwiki.{y}.tsv.bz2" for y in range(2022, 2027)]
    with ProcessPoolExecutor(2) as pool:
        groups = list(pool.map(parse, paths))
    all_rows = np.concatenate([g[0] for g in groups])
    if len(np.unique(all_rows[:, 3])) != len(all_rows):
        raise ValueError("Duplicate revision ID")
    all_rows = all_rows[
        np.lexsort((all_rows[:, 3], all_rows[:, 2], all_rows[:, 1], all_rows[:, 0]))
    ]
    starts = np.r_[0, 1 + np.flatnonzero(np.any(all_rows[1:, :2] != all_rows[:-1, :2], axis=1))]
    pairs = all_rows[starts]
    latest = np.maximum.reduceat(np.where(all_rows[:, 2] < CUTOFF, all_rows[:, 2], 0), starts)
    np.savez_compressed(
        "rebuild/dataset/history.npz",
        pairs=pairs,
        last_train=latest,
        december_changes=sorted(set.union(*(g[1] for g in groups))),
    )
    print(
        json.dumps(
            {
                "raw": sum(g[2]["rows"] for g in groups),
                "revisions": len(all_rows),
                "pairs": len(pairs),
            }
        )
    )
