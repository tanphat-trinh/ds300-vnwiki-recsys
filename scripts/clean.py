"""Clean selected revision blocks. No template expansion or remote requests."""

import ctypes
import gzip
import hashlib
import html
import json
import re
import xml.etree.ElementTree as ET
from datetime import datetime
from functools import cache
from pathlib import Path


@cache
def stripper():
    fn = ctypes.CDLL(str(Path("rebuild/strip.so").resolve())).strip
    fn.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p]
    return fn


def clean(raw):
    if not raw.strip():
        return "empty", ""
    if re.match(r"(?is)^[\s\ufeff]*(?:<!--.*?-->\s*)*#\s*(?:redirect|đổi(?:[ _]+hướng)?)\b", raw):
        return "redirect", ""
    b = raw.encode()
    dst = ctypes.create_string_buffer(len(b) + 1)
    n = stripper()(b, len(b), dst)
    text = dst.raw[:n].decode()
    text = re.split(
        r"(?im)^==+\s*(?:tham khảo|liên kết ngoài|xem thêm|chú thích|ghi chú|tài liệu tham khảo)\s*==+",
        text,
        1,
    )[0]
    text = re.sub(r"<[^<>\n]{1,500}>", " ", text)
    text = re.sub(r"\[https?://[^\]\s]+\s*([^\]]*)\]", r"\1", text)
    # Orphan rows and parameters in malformed tables and infoboxes.
    text = re.sub(
        r"(?m)^[ \t]*(?:[|!]|(?:infobox|thông tin )[^\n]*\|)[^\n]*", " ", text, flags=re.I
    )
    text = re.sub(r"(?m)^[:;#* ]+|'{2,}|={2,}|__\w+__|[{}|]|\[\[|\]\]", " ", text)
    text = html.unescape(text)
    for _ in range(2):
        text = re.sub(r"\([\s,;:/–—%-]*\)|\[\s*\]", " ", text)
    words = text.split(None, 240)[:240]
    if not words:
        return "markup_only", ""
    return ("short" if len(words) < 10 else "ok"), " ".join(words)


def revision(block, r, t):
    el = ET.fromstring(block)
    if int(el.findtext("id")) != r or el.findtext("timestamp") != t:
        raise ValueError("Corrupt revision block")
    node = el.find("text")
    if node is None or "deleted" in node.attrib or el.findtext("model", "wikitext") != "wikitext":
        return None, None, "unavailable", ""
    raw = node.text or ""
    b = raw.encode()
    digest = hashlib.sha1(b).hexdigest()
    sha = el.findtext("sha1") or node.get("sha1")
    if (node.get("bytes") and int(node.get("bytes")) != len(b)) or (
        sha and int(sha, 36) != int(digest, 16)
    ):
        return None, None, "invalid_xml_metadata", ""
    return len(b), digest, *clean(raw)


def convert(part):
    path = Path("rebuild/clean") / (part.stem + ".gz")
    tmp = path.with_suffix(".tmp")
    with part.open("rb") as src, gzip.open(tmp, "wt", encoding="utf8", compresslevel=1) as dst:
        for line in src:
            kind, page, r, t, n, *_ = line.decode().rstrip("\n").split("\t")
            stamp = int(datetime.fromisoformat(t).timestamp()) if t else -1
            row = [kind, int(page), int(r), stamp]
            if kind == "R":
                row.extend(revision(src.read(int(n)), int(r), t))
            elif kind != "P":
                raise ValueError(kind)
            print(json.dumps(row, ensure_ascii=False), file=dst)
    tmp.replace(path)
    print(path, flush=True)
