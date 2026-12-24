"""Build the private, offline D2 page from a completed 3-core study."""

import argparse
import base64
import json
import secrets
from pathlib import Path

import numpy as np
import pandas as pd

from demo.explore import neighborhoods
from viwiki.data import ROOT, load_train
from viwiki.evaluation import recommend
from viwiki.models import MODELS
from viwiki.run import METRICS, digest, read_json
from viwiki.targets import load_targets

HERE = Path(__file__).resolve().parent
EMBEDDINGS = {"BPR-MF", "LightGCN"}
TEXT = {"ContentKNN", "LinearSVM"}
K = 20


def check_rankings(frame, users, mask, items):
    """Check the evaluator export before using any saved positions."""
    if any(frame[c].dtype.kind not in "iu" for c in ("user_idx", "item_idx", "rank")):
        raise ValueError("Expected integer indices and ranks")
    if not np.array_equal(frame.user_idx, np.repeat(users, K)) or not np.array_equal(
        frame["rank"], np.tile(np.arange(1, K + 1), len(users))
    ):
        raise ValueError("Incorrect editor order or ranks")
    cols = frame.item_idx.to_numpy()
    if (
        np.any((cols < 0) | (cols >= len(items)))
        or frame.duplicated(["user_idx", "item_idx"]).any()
    ):
        raise ValueError("Out-of-range or duplicate article")
    if mask[frame.user_idx.to_numpy(), cols].sum():
        raise ValueError("Previously edited article")
    scores = frame.score.to_numpy().reshape(-1, K)
    pages = items[cols].reshape(-1, K)
    delta = np.diff(scores, axis=1)
    if (
        not np.isfinite(scores).all()
        or (delta > 0).any()
        or ((delta == 0) & (np.diff(pages, axis=1) < 0)).any()
    ):
        raise ValueError("Invalid score order or page ID tie-break")
    return pages


def model_pages(folder, name, winner, lock, train, mask, users, verify_text):
    checks = read_json(folder / "checksums.json")
    files = ["maps.npz", "summary.json", "rankings.csv.gz"]
    if name in EMBEDDINGS:
        files.append("weights.npy")
    for file in files:
        if digest(folder / file) != checks[file]:
            raise ValueError(f"{name}: checksum mismatch for {file}")
    with np.load(folder / "maps.npz", allow_pickle=False) as maps:
        for key in ("users", "items"):
            if not np.array_equal(maps[key], getattr(train, key)):
                raise ValueError(f"{name}: {key} mapping mismatch")
    summary = read_json(folder / "summary.json")
    expected = {
        "model": name,
        "split": "test",
        "k": 3,
        "selection": lock,
        "n_users": len(users),
        "n_items_catalog": len(train.items),
        "candidate": winner["candidate"],
        "config": winner["config"],
    }
    if any(summary[key] != val for key, val in expected.items()):
        raise ValueError(f"{name}: wrong study or configuration")
    metrics = {key: float(summary[key]) for key in METRICS}
    if not all(0 <= val <= 1 for val in metrics.values()):
        raise ValueError(f"{name}: invalid metrics")
    frame = pd.read_csv(folder / "rankings.csv.gz", float_precision="round_trip")
    pages = check_rankings(frame, users, mask, train.items)
    if name in TEXT and not verify_text:
        print(f"{name}: checked evaluator export ({pages.size} ranks)")
        return pages, metrics, None

    model = MODELS[name]()
    if name in EMBEDDINGS:
        # Runner saves the final Z, already propagated for LightGCN.
        z = np.load(folder / "weights.npy", allow_pickle=False)
        if (
            z.shape != (sum(train.train.shape), winner["config"]["dim"])
            or z.dtype != np.float32
        ):
            raise ValueError(f"{name}: invalid embeddings")
        model.emb, model._n_users = z, len(train.users)
    else:
        model.fit(train, winner["config"].copy())
    actual = recommend(
        model, users, known=mask, item_ids=train.items, k=K, batch_size=16
    )
    generated = check_rankings(actual, users, mask, train.items)
    if not np.array_equal(pages, generated):
        raise ValueError(f"{name}: recommend() differs from evaluator")
    print(f"{name}: recommend() matched {pages.size} ranks")
    return generated, metrics, model.S if name == "ItemKNN" else None


def collect(folder, verify_text=False):
    selection = folder / "selection.json"
    lock = read_json(selection)
    study = read_json(folder / "study.json")
    if lock["study"] != digest(folder / "study.json") or set(lock["winners"]) != set(
        MODELS
    ):
        raise ValueError("Study and selection mismatch")
    if study["context"]["dataset"] != digest(ROOT / "SHA256SUMS"):
        raise ValueError("Dataset manifest mismatch")
    train = load_train(k=3)
    mask = load_targets(train, final=True).exclude
    base = folder / "test" / "k3"
    users = pd.read_csv(
        base / "ItemKNN" / "rankings.csv.gz", usecols=["user_idx"]
    ).user_idx.unique()
    if (
        not len(users)
        or users.dtype.kind not in "iu"
        or np.any(np.diff(users) <= 0)
        or users[0] < 0
        or users[-1] >= len(train.users)
    ):
        raise ValueError("Invalid editor index")
    order = list(range(len(users)))
    secrets.SystemRandom().shuffle(order)
    out, bench, referenced = {}, {}, set()
    for name in MODELS:
        pages, bench[name], graph = model_pages(
            base / name,
            name,
            lock["winners"][name],
            digest(selection),
            train,
            mask,
            users,
            verify_text,
        )
        if name == "ItemKNN":
            item_graph = graph
        out[name] = pages[order].tolist()
        referenced.update(pages.ravel().tolist())
    explore = neighborhoods(
        train, item_graph, lock["winners"]["ContentKNN"]["config"]["n"]
    )
    referenced.update(explore["seeds"])
    for name in ("ItemKNN", "ContentKNN"):
        for row in explore[name]:
            referenced.update(row[::2])
    # Export only public article metadata, anonymous rankings and aggregate metrics.
    articles = {
        int(a.page_id): [a.title, a.lead[:200], int(a.revision_id)]
        for a in train.candidates
        if a.page_id in referenced
    }
    return {"out": out, "articles": articles, "bench": bench, "explore": explore}


def inline_json(data):
    return json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")


def load_photos(directory, articles):
    photos = {}
    for page, info in read_json(directory / "credits.json").items():
        if not page.isdecimal() or int(page) not in articles:
            continue
        if not info["source"].startswith("https://") or not info["credit"].strip():
            raise ValueError(f"Missing photo credit for {page}")
        fmt = info.get("format", "png")
        if fmt not in ("png", "jpeg"):
            raise ValueError("Expected a PNG or JPEG thumbnail")
        raw = (directory / f"{page}.{fmt}").read_bytes()
        magic = b"\x89PNG\r\n\x1a\n" if fmt == "png" else b"\xff\xd8"
        if not raw.startswith(magic):
            raise ValueError(f"Invalid thumbnail for {page}")
        license_url = info.get("license", "")
        if license_url and not license_url.startswith("https://"):
            raise ValueError(f"Invalid license link for {page}")
        photos[page] = {
            "image": base64.b64encode(raw).decode(),
            "format": fmt,
            "credit": info["credit"],
            "source": info["source"],
            "license": license_url,
        }
    return photos


def render(data):
    page = (HERE / "index.html").read_text(encoding="utf-8")
    css = (HERE / "style.css").read_text(encoding="utf-8")
    hero = base64.b64encode((HERE / "lake.png").read_bytes()).decode()
    css = css.replace("lake.png", "data:image/png;base64," + hero)
    for filename in ("explore.js", "images.js", "app.js"):
        script = (HERE / filename).read_text(encoding="utf-8")
        page = page.replace(
            f'<script src="{filename}"></script>', f"<script>{script}</script>"
        )
    return page.replace(
        '<link rel="stylesheet" href="style.css" />', f"<style>{css}</style>"
    ).replace(
        'id="payload"></script>', 'id="payload">' + inline_json(data) + "</script>"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "study", type=Path, help="Directory containing selection.json and test/k3/"
    )
    parser.add_argument(
        "--verify-text", action="store_true", help="Refit both text models too"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "dist" / "VNWiki-Demo.html"
    )
    parser.add_argument(
        "--photos", type=Path, help="Local PNG/JPEG thumbnails with credits.json"
    )
    args = parser.parse_args()
    data = collect(args.study, args.verify_text)
    if args.photos:
        data["photos"] = load_photos(args.photos, data["articles"])
    result = render(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(result, encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
