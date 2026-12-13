"""Prove every source blob existed before train close using Hub commit metadata."""

import json
import re
from pathlib import Path
from urllib.request import urlopen

from .fetch_corpus import API


def main():
    url = API.replace("limit=1000", "limit=50&expand=true")
    rows = []
    while url:
        with urlopen(url, timeout=45) as response:
            rows.extend(json.load(response))
            link = re.search(r'<([^>]+)>;\s*rel="next"', response.headers.get("Link", ""))
            url = link.group(1) if link else None
    manifest = json.loads(Path("rebuild/dataset/corpus-source.json").read_text())
    if {r["path"]: r["lfs"]["oid"] for r in rows} != {r["path"]: r["lfs"]["oid"] for r in manifest}:
        raise ValueError("Corpus date inventory differs from manifest")
    proof = [{k: r[k] for k in ("path", "lastCommit", "oid")} for r in rows]
    if max(r["lastCommit"]["date"] for r in proof) >= "2026-01-01":
        raise ValueError("Corpus includes post-cutoff data")
    Path("rebuild/dataset/corpus-dates.json").write_text(json.dumps(proof, indent=1))
    print(len(rows), max(r["lastCommit"]["date"] for r in proof))


if __name__ == "__main__":
    main()
