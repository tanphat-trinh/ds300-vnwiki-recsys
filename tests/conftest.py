import pytest

from scripts.harvest import write_gzip
from viwiki.data import CUTOFF


@pytest.fixture
def documents(tmp_path):
    def write(train):
        rows = [["hist", p, r, t, "first", 0] for _, p, t, r in train if t < CUTOFF]
        rows.extend(
            ["cand", p, 1000 + p, CUTOFF - 1, "last", 1] for p in sorted({x[1] for x in train})
        )
        for i in (0, 1):
            write_gzip(tmp_path / f"leads-{i}.jsonl.gz", [("lead " * 10) + str(i)])
        write_gzip(tmp_path / "revisions.jsonl.gz", rows)

    return write
