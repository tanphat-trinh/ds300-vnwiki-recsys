"""Extract edit-time attributes and page changes from the five history partitions."""

import argparse
import bz2
import json
import gzip
import hashlib
from array import array
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from viwiki.data import CUTOFF, END, START, peel

REVERT = {b"mw-undo", b"mw-manual-revert", b"mw-rollback"}


def parse(path):
    rows, excluded = [], array("q")
    counts = Counter()
    with bz2.open(path, "rb") as f:
        for line in f:
            c = line.rstrip(b"\r\n").split(b"\t")
            if len(c) != 78 or c[0] != b"viwiki":
                raise ValueError(f"Unexpected schema in {path}")
            counts["rows"] += 1
            if (
                c[2] == b"page"
                and c[3] == b"delete"
                and b"2022-01-01" <= c[4] < b"2026-12-01"
                and c[28].isdigit()
            ):
                if int(c[28]) > 0:
                    excluded.append(int(c[28]))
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
    return np.asarray(rows, dtype=np.int64).reshape(-1, 4), np.unique(excluded), counts


def interactions(groups):
    rows = np.concatenate([g[0] for g in groups])
    deleted = np.unique(np.concatenate([g[1] for g in groups]))
    if len(np.unique(rows[:, 3])) != len(rows):
        raise ValueError("Duplicate revision ID")
    rows = rows[~np.isin(rows[:, 1], deleted)]
    rows = rows[np.lexsort(rows[:, ::-1].T)]
    first = np.r_[0, 1 + np.flatnonzero(np.any(rows[1:, :2] != rows[:-1, :2], axis=1))]
    last = np.maximum.reduceat(np.where(rows[:, 2] < CUTOFF, rows[:, 2], 0), first)
    return rows[first], last


def events(paths, pages):
    """Second pass includes all revisions and moves, regardless of editor."""
    for path in paths:
        with bz2.open(path) as stream:
            for line in stream:
                c = line.rstrip(b"\r\n").split(b"\t")
                if not c[28].isdigit() or int(c[28]) not in pages:
                    continue
                if c[2:4] not in ([b"revision", b"create"], [b"page", b"move"]):
                    continue
                t = int(datetime.fromisoformat(c[4].decode()).replace(tzinfo=UTC).timestamp())
                if START <= t < CUTOFF:
                    yield (
                        int(c[28]),
                        t,
                        int(c[60]) if c[2] == b"revision" else 0,
                        c[29].decode(),
                        c[31],
                        int(c[65]) if c[65] else None,
                        c[67].decode(),
                        b"text" in c[63].split(b","),
                    )


def requests(train, records):
    wanted = {int(r): (int(p), int(t)) for _, p, t, r in train}
    states, latest, hist = {}, {}, {}
    for p, t, r, title, ns, n, h, hidden in records:
        if t >= CUTOFF:
            continue
        if p not in states or t > states[p][0]:
            states[p] = (t, title, ns)
        elif t == states[p][0] and (title, ns) != states[p][1:]:
            states[p] = (t, "", None)
        if not r:
            continue
        if r in wanted:
            if wanted[r] != (p, t) or ns != b"0" or r in hist:
                raise ValueError("Inconsistent event")
            hist[r] = (p, r, t, title, n, h, hidden)
        if p not in latest or (t, r) > latest[p][:2]:
            latest[p] = (t, r, n, h, hidden)
    if hist.keys() != wanted.keys():
        raise ValueError("Incomplete first revisions")
    for r in sorted(hist):
        yield ("hist", *hist[r])
    for p in sorted(latest):
        _, title, ns = states[p]
        t, r, n, h, hidden = latest[p]
        if ns == b"0":
            yield ("cand", p, r, t, title, n, h, hidden)


def verify(path, digest):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {path}")


def main(raw):
    paths = []
    for line in Path("dataset/upstream.sha256").read_text().splitlines():
        digest, name = line.split()
        verify(raw / name, digest)
        paths.append(raw / name)
    with ProcessPoolExecutor(2) as pool:
        pairs, last = interactions(list(pool.map(parse, paths)))
    Path("rebuild/dataset").mkdir(parents=True, exist_ok=True)
    np.savez_compressed("rebuild/dataset/history.npz", pairs=pairs, last_train=last)
    train = pairs[pairs[:, 2] < CUTOFF]
    users, items = peel(*train[:, :2].T, 3)
    train = train[np.isin(train[:, 0], users) & np.isin(train[:, 1], items)]
    sources = [p for p in paths if ".2026.tsv." not in p.name]
    with gzip.open("rebuild/requests.gz", "wt", encoding="utf8") as out:
        for row in requests(train, events(sources, set(items))):
            print(json.dumps(row, ensure_ascii=False), file=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    main(parser.parse_args().raw)
