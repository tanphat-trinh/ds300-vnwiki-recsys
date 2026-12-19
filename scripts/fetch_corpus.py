"""Resume downloads of the pinned Wikimedia partitions."""

import argparse
import json
import subprocess
from pathlib import Path
from .history_data import verify

HISTORY = "https://dumps.wikimedia.org/other/mediawiki_history/2026-11/viwiki/"
XML = "https://dumps.wikimedia.org/other/mediawiki_content_history/viwiki/2026-12-01/xml/7z/"


def fetch(path, base, digest):
    if path.exists():
        verify(path, digest)
        return
    part = path.with_name(path.name + ".part")
    subprocess.run(
        ["curl", "-fsSL", "--retry", "4", "-C", "-", "-o", str(part), base + path.name], check=True
    )
    verify(part, digest)
    part.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    raw = parser.parse_args().raw
    raw.mkdir(parents=True, exist_ok=True)
    for line in Path("dataset/upstream.sha256").read_text().splitlines():
        digest, name = line.split()
        fetch(raw / name, HISTORY, digest)
    for name, info in json.loads(Path("dataset/xml.json").read_text()).items():
        fetch(raw / name, XML, info["sha256"])
