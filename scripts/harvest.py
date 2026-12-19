"""Match exact revisions and write one shared catalog for both training cores."""

import argparse
import gzip
import json
import subprocess
from collections import Counter
from pathlib import Path

from viwiki.data import CUTOFF, START
from .clean import convert
from .history_data import verify

ROOT = Path("rebuild")
MANIFEST = Path("dataset/xml.json")


def extract(raw):
    with gzip.open(ROOT / "requests.gz") as stream, (ROOT / "ids").open("w") as ids:
        for _, p, r, *_ in map(json.loads, stream):
            print(p, r, file=ids)
    (ROOT / "clean").mkdir(exist_ok=True)
    for name, info in json.loads(MANIFEST.read_text()).items():
        path = raw / name
        verify(path, info["sha256"])
        if path.stat().st_size != info["size"]:
            raise ValueError(name)
        part = ROOT / name.replace(".xml.7z", ".data")
        subprocess.run(["rebuild/extract", path, part], check=True)
        convert(part)
        part.unlink()


def match(request, xml, latest):
    role, p, r, t, title, n, h, hidden = request
    if not title or hidden or not START <= t < CUTOFF:
        return "unavailable"
    if role == "cand" and latest.get(p) != (t, r):
        return "latest_mismatch"
    if r not in xml:
        return "missing_on_page"
    page, stamp, size, digest, status, _ = xml[r]
    if (p, t) != (page, stamp):
        return "id_time_mismatch"
    if status != "ok":
        return status
    if n is not None and n != size:
        return "length_mismatch"
    if h and int(h, 36) != int(digest, 16):
        return "hash_mismatch"
    return "ok"


def write_gzip(path, rows):
    with gzip.GzipFile(filename=str(path), mode="wb", mtime=0, compresslevel=6) as f:
        for row in rows:
            f.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode())


def pack():
    xml, latest = {}, {}
    for name in json.loads(MANIFEST.read_text()):
        with gzip.open(ROOT / "clean" / name.replace(".xml.7z", ".gz")) as stream:
            for kind, p, r, t, *rest in map(json.loads, stream):
                if kind == "P":
                    latest[p] = max(latest.get(p, (-1, -1)), (t, r))
                elif r in xml:
                    raise ValueError("Duplicate XML revision")
                else:
                    xml[r] = (p, t, *rest)
    accepted = []
    counts = {"cand": Counter(), "hist": Counter()}
    with gzip.open(ROOT / "requests.gz") as stream:
        for row in map(json.loads, stream):
            role, p, r, t, title = row[:5]
            status = match(row, xml, latest)
            counts[role][status] += 1
            if status == "ok":
                accepted.append((role, p, r, t, title.replace("_", " "), xml[r][-1]))
    pages = {p for role, p, *_ in accepted if role == "cand"}
    docs = sorted(row for row in accepted if row[1] in pages)
    leads = sorted({row[-1] for row in docs})
    index = {lead: i for i, lead in enumerate(leads)}
    dest = ROOT / "dataset"
    mid = len(leads) // 2
    for i, chunk in enumerate([leads[:mid], leads[mid:]]):
        write_gzip(dest / f"leads-{i}.jsonl.gz", chunk)
    write_gzip(dest / "revisions.jsonl.gz", ([*row[:-1], index[row[-1]]] for row in docs))
    print(counts, len(docs), len(leads))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("--pack-only", action="store_true", help="Reuse verified cleaned blocks")
    args = parser.parse_args()
    if not args.pack_only:
        extract(args.raw)
    pack()
