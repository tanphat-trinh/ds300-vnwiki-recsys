import bz2
from dataclasses import fields

import numpy as np
import pytest

from scripts.history_data import parse
from viwiki.api import TrainData
from viwiki.data import CUTOFF, END, START, VALID_END, load_train, matrix, peel
from viwiki.targets import load_targets


def test_history_event_filters_and_utc(tmp_path):
    def event(**overrides):
        row = [""] * 78
        for idx, val in {
            0: "viwiki",
            2: "revision",
            3: "create",
            4: "2025-12-01 00:00:00",
            6: "12",
            21: "true",
            28: "34",
            31: "0",
            60: "56",
        }.items():
            row[idx] = val
        for key, value in overrides.items():
            row[int(key)] = value
        return "\t".join(row)

    rows = [event(**{"15": "group"}), event(**{"2": "page", "3": "move", "28": "55"})]
    for date in ("2022-01-01", "2026-11-30", "2026-12-01"):
        rows.append(
            event(
                **{
                    "2": "page",
                    "3": "delete",
                    "4": date,
                    "28": "99" if date.endswith("12-01") else "88",
                }
            )
        )
    for field, bad in [
        (14, "name"),
        (19, "true"),
        (20, "true"),
        (21, "false"),
        (31, "1"),
        (75, "true"),
        (77, "x,mw-undo"),
        (77, "mw-manual-revert"),
        (77, "mw-rollback"),
        (60, "0"),
        (4, "2026-12-01 00:00:00"),
    ]:
        rows.append(event(**{str(field): bad}))
    file = tmp_path / "sample.tsv.bz2"
    file.write_bytes(bz2.compress("\n".join(rows).encode()))
    valid, changed, counts = parse(file)
    assert counts["rows"] == len(rows)
    assert changed.tolist() == [88]
    assert valid.tolist() == [[12, 34, 1764547200, 56]]


def test_iterative_peel_and_unknown_ids():
    # (3,3) and (3,2) disappear in successive rounds.
    u, i = peel([1, 1, 2, 2, 3, 3], [1, 2, 1, 2, 2, 3], 2)
    assert u.tolist() == i.tolist() == [1, 2]
    assert matrix(np.array([[0, 1], [1, 0], [3, 2], [1, 2]]), u, i).nnz == 1
    with pytest.raises(ValueError, match="Duplicate"):
        matrix(np.array([[1, 1], [1, 1]]), u, i)


def test_boundaries_and_future_invariance(tmp_path, documents):
    assert {f.name for f in fields(TrainData)} == {
        "users",
        "items",
        "train",
        "last",
        "known",
        "historical",
        "candidates",
    }
    train = [[u, i, START, 10 * u + i] for u in range(1, 5) for i in range(1, 5) if u != i]

    documents(train)

    def snapshot(extra):
        pairs = np.array(train + extra)
        np.savez(
            tmp_path / "history.npz",
            pairs=pairs,
            last_train=np.where(pairs[:, 2] < CUTOFF, CUTOFF - 1, 0),
        )
        return load_train(3, tmp_path)

    original = snapshot([])
    updated = snapshot(
        [[1, 1, CUTOFF, 1], [2, 2, VALID_END - 1, 2], [3, 3, VALID_END, 3], [4, 4, END - 1, 4]]
        + [[u, 5, CUTOFF, 10 + u] for u in range(1, 5)]
    )
    assert (original.train != updated.train).nnz == (original.last != updated.last).nnz == 0
    assert original.candidates == updated.candidates and original.historical == updated.historical
    assert updated.items.tolist() == [1, 2, 3, 4]
    val = load_targets(updated, directory=tmp_path)
    final = load_targets(updated, final=True, directory=tmp_path)
    assert val.truth.diagonal().tolist() == [1, 1, 0, 0]
    assert final.truth.diagonal().tolist() == [0, 0, 1, 1]
    assert val.total_pairs == 6 and final.total_pairs == 2
    assert val.exclude.nnz == 12 and final.exclude.nnz == 14
    # Validation items are masked for test, without extending the training history.
    assert final.exclude.diagonal().tolist() == [1, 1, 0, 0]
    assert updated.train.diagonal().tolist() == [0, 0, 0, 0]
    with pytest.raises(ValueError, match="timestamps"):
        snapshot([[1, 5, START - 1, 1]])


def test_deleted_even_after_restore_and_move_title():
    from scripts.history_data import interactions, requests

    rows = np.array([[1, 3, START + 1, 2], [1, 2, START, 3], [1, 3, START, 1]])
    pairs, last = interactions([(rows, np.array([2]))])
    assert pairs.tolist() == [[1, 3, START, 1]] and last.tolist() == [START + 1]
    events = [
        (3, t, r, title, b"0", 12, "a", False)
        for t, r, title in [
            (START, 1, "first"),
            (START + 1, 2, "first"),
            (CUTOFF - 1, 0, "moved"),
            (CUTOFF, 3, "future"),
        ]
    ]
    hist, cand = list(requests(pairs, events))
    assert hist[:5] == ("hist", 3, 1, START, "first")
    assert cand[:5] == ("cand", 3, 2, START + 1, "moved")


def test_known_only_pairs_are_never_sampled_or_recommended(tmp_path, documents):
    from viwiki.shared.sampling import bpr_negatives, svm_negatives
    from viwiki.data import load_train

    train = [[i, (i + j) % 5, START, 10 * i + j + 1] for i in range(1, 6) for j in range(3)]
    for row in train:
        row[1] += 1
    documents(train)
    lost = [1, 5, START, 99]
    np.savez(tmp_path / "history.npz", pairs=[lost] + train[::-1], last_train=[START] * 16)
    d = load_train(3, tmp_path)
    assert d.train[0, 4] == 0 and d.known[0, 4] == 1 and d.train.nnz == 15
    assert [x.revision_id for x in d.historical] == [x[3] for x in sorted(train)]
    for final in (True, False):
        assert load_targets(d, directory=tmp_path, final=final).exclude[0, 4] == 1
    assert svm_negatives(d.train, d.known, 0, neg_ratio=2, seed=1).tolist() == [0]
    draws = bpr_negatives(np.random.default_rng(1), np.zeros(64, dtype=int), d.known)
    assert np.all(draws == 0)
    full = matrix(np.array([[1, i] for i in range(5)]), np.array([1]), np.arange(5))
    with pytest.raises(ValueError):
        bpr_negatives(np.random.default_rng(1), np.array([0]), full)
    with pytest.raises(ValueError):
        svm_negatives(full, full, 0, neg_ratio=1, seed=1)


def test_exact_revision_only():
    from scripts.harvest import match

    req = ["cand", 2, 3, START, "title", 12, "a", False]
    xml = {3: (2, START, 12, "a", "ok", "text")}
    latest = {2: (START, 3)}
    assert match(req, xml, latest) == "ok"
    assert match(req, xml, {2: (START + 1, 4)}) == "latest_mismatch"
    assert match(req, {}, latest) == "missing_on_page"
    for i, v in [(0, 5), (1, START + 1), (2, 13), (3, "b"), (4, "empty")]:
        row = list(xml[3])
        row[i] = v
        assert match(req, {3: row}, latest) != "ok"
    assert match(["hist", 2, 3, CUTOFF, "title", 12, "a", False], xml, latest) != "ok"


def test_wikitext_and_integrity(tmp_path, monkeypatch):
    import subprocess
    from pathlib import Path
    from scripts.clean import clean, revision, stripper

    (tmp_path / "rebuild").mkdir()
    src = Path("scripts/strip.cpp").resolve()
    monkeypatch.chdir(tmp_path)
    subprocess.run(
        ["g++", "-std=c++17", "-shared", "-fPIC", src, "-o", "rebuild/strip.so"], check=True
    )
    stripper.cache_clear()
    lead = "Việt Nam là một quốc gia ở Đông Nam Á"
    text = "{{Infobox|a={{nested}}}}\n{| class=x\n| row\n|}\n[[Việt Nam]] ({{lang|vn}}) là một quốc gia ở [[Asia|Đông Nam Á]]<ref>source</ref>"
    assert clean(text) == ("ok", lead)
    assert clean("a " * 9)[0] == "short" and clean("x " * 10)[0] == "ok"
    assert len(clean("a " * 300)[1].split()) == 240
    assert clean("{{x}}")[0] == "markup_only" and clean("")[0] == "empty"
    for prefix in ("#ĐỔI ", "<!--x--> #Redirect "):
        assert clean(prefix + lead)[0] == "redirect"
    for node, status in [
        ('<text deleted="deleted"/>', "unavailable"),
        ('<text bytes="1">abc</text>', "invalid_xml_metadata"),
        ('<text sha1="1">abc</text>', "invalid_xml_metadata"),
    ]:
        block = f"<revision><id>3</id><timestamp>t</timestamp>{node}</revision>"
        assert revision(block, 3, "t")[2] == status


def test_sampler_seed_and_floor():
    from scipy.sparse import csr_matrix
    from viwiki.shared.sampling import svm_negatives

    train = csr_matrix(np.eye(2, 40))
    known = csr_matrix(np.eye(2, 40) + np.eye(2, 40, k=2))
    draw = lambda u: svm_negatives(train, known, u, neg_ratio=2, seed=7)
    a, b = draw(0), draw(1)
    assert np.array_equal(b, draw(1)) and np.array_equal(a, draw(0))
    for u, items in enumerate([a, b]):
        assert len(set(items)) == len(items) == 16
        assert not known[u, items].nnz


def test_pack_exact_roles_and_deduplicate(tmp_path, monkeypatch):
    import gzip
    import json
    from scripts.harvest import pack, write_gzip
    from viwiki.data import read_documents

    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataset").mkdir()
    (tmp_path / "dataset/xml.json").write_text('{"part.xml.7z":{}}')
    dest = tmp_path / "rebuild/dataset"
    dest.mkdir(parents=True)
    clean = tmp_path / "rebuild/clean"
    clean.mkdir()
    rows = [
        ["hist", 1, 5, START, "Before", None, "", False],
        ["cand", 1, 5, START, "After", None, "", False],
        ["hist", 2, 6, START, "Removed", None, "", False],
        ["cand", 2, 7, START + 1, "Removed", None, "", False],
    ]
    write_gzip(dest.parent / "requests.gz", rows)
    text = "one two three four five six seven eight nine ten"
    write_gzip(
        clean / "part.gz",
        [
            ["R", 1, 5, START, len(text), "", "ok", text],
            ["P", 1, 5, START],
            ["R", 2, 6, START, len(text), "", "ok", text],
            ["P", 2, 7, START + 1],
            ["R", 2, 7, START + 1, None, None, "unavailable", ""],
        ],
    )
    pack()
    cand, hist = read_documents(dest)
    assert list(cand) == [1] and list(hist) == [5]
    assert cand[1].title == "After" and hist[5].title == "Before"
    assert cand[1].lead == hist[5].lead == text
    assert [json.loads(x) for f in dest.glob("leads*.gz") for x in gzip.open(f)] == [text]
