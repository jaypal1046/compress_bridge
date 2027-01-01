"""Fetch clean, diverse training text directly from the internet (Wikipedia + programming docs).

Pure Python stdlib (no required pip installs). Supports:
- Simple English Wikipedia API (clean beginner prose for early stages)
- Wikipedia official MediaWiki API (curated CS/science topics + fresh random articles)
- Official/open programming language docs via single-request GitHub tarballs:
  Python (PEPs / optional cpython docs), Rust Book, Go Tour, JavaScript (javascript.info),
  TypeScript Book, Git Documentation.
- Optional HuggingFace TinyStories mix (--include-tinystories N).
- Optional HuggingFace FineWeb-Edu mix (--include-fineweb N, clean educational English).
- Optional HuggingFace clean Python code (--include-code N, codeparrot/codeparrot-clean).
- Optional HuggingFace multi-language code Q&A (--include-code-qa N, Magicoder-OSS-Instruct-75K).
- Optional HuggingFace Q&A / instruction tuning mix (--include-qa N).
- Cross-night seen-chunk tracking (--seen-file PATH) to prioritize fresh data with light replay.
- Frozen validation set reuse (--reuse-validation PATH) so loss is comparable across nights.
"""
import argparse
import gc
import hashlib
import json
import os
import random
import re
import shutil
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

USER_AGENT = "CompressBridgeAutoTrainer/1.0 (https://github.com/jaypal1046/compress_bridge)"

WIKI_SEED_TOPICS = [
    "Python (programming language)", "C++", "C (programming language)", "Rust (programming language)",
    "Go (programming language)", "JavaScript", "TypeScript", "Java (programming language)",
    "Computer science", "Algorithm", "Data structure", "Compiler", "Operating system",
    "Linux", "Git", "SQL", "Database", "Distributed computing", "Computer network",
    "HTTP", "TCP/IP", "Cryptography", "Machine learning", "Deep learning", "Transformer (deep learning architecture)",
    "Natural language processing", "Byte pair encoding", "Data compression", "Entropy (information theory)",
    "Mathematics", "Linear algebra", "Probability", "Calculus", "Physics", "Quantum computing",
    "Software engineering", "Object-oriented programming", "Functional programming", "Concurrency (computer science)",
    "Memory management", "Virtual machine", "WebAssembly", "REST", "JSON", "Unicode",
]

# Open documentation sources fetched as a single tarball (low request count, fast on Kaggle).
DOC_SOURCES = {
    "rust": {
        "repo": "rust-lang/book",
        "branch": "main",
        "prefixes": ("src/",),
        "exts": (".md",),
        "license": "MIT/Apache-2.0",
    },
    "go": {
        "repo": "golang/website",
        "branch": "master",
        "prefixes": ("_content/tour/", "_content/doc/"),
        "exts": (".article", ".go", ".md"),
        "license": "BSD-3-Clause",
    },
    "python": {
        "repo": "python/peps",
        "branch": "main",
        "prefixes": ("peps/",),
        "exts": (".rst", ".txt"),
        "license": "CC0-1.0 / PSF",
    },
    "js": {
        "repo": "javascript-tutorial/en.javascript.info",
        "branch": "master",
        "prefixes": ("1-js/", "2-ui/"),
        "exts": (".md",),
        "license": "CC-BY-NC-SA-4.0 (research use only)",
    },
    "typescript": {
        "repo": "basarat/typescript-book",
        "branch": "master",
        "prefixes": ("docs/",),
        "exts": (".md",),
        "license": "MIT",
    },
    "git": {
        "repo": "git/git",
        "branch": "master",
        "prefixes": ("Documentation/",),
        "exts": (".txt", ".adoc"),
        "license": "GPL-2.0",
    },
}


def http_get(url, headers=None, timeout=60):
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


# Common HTML tag names (avoids stripping code generics like Vec<T>, Rc<List>, map<string,int>).
_HTML_TAGS = (
    r"a|abbr|b|blockquote|br|button|caption|code|col|colgroup|dd|div|dl|dt|em|figcaption|"
    r"figure|footer|form|h[1-6]|head|header|hr|html|i|iframe|img|input|kbd|label|li|link|"
    r"main|mark|meta|nav|ol|p|pre|script|section|small|span|strong|style|sub|summary|sup|"
    r"table|tbody|td|tfoot|th|thead|tr|u|ul|var"
)
_HTML_TAG_RE = re.compile(rf"</?(?:{_HTML_TAGS})(?:\s[^>\n]{{0,256}})?/?>", flags=re.I)
_PEP_HEADER_RE = re.compile(
    r"^(?:PEP|Title|Author|Sponsor|BDFL-Delegate|Discussions-To|Status|Type|Topic|"
    r"Created|Python-Version|Post-History|Resolution|Replaces|Superseded-By|Requires|"
    r"Content-Type|Last-Modified|Version)\s*:.*$",
    flags=re.M | re.I,
)
_ASCII_MAP = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2026": "...", "\u00a0": " ",
})


def clean_text(text, is_rst=False):
    text = text.replace("\r\n", "\n").replace("\r", "\n").translate(_ASCII_MAP)
    # Strip HTML comments and real HTML tags (preserving code generics like Vec<T>).
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", " ", text, flags=re.S | re.I)
    text = _HTML_TAG_RE.sub(" ", text)
    # Strip mdBook macros ({{#rustdoc_include ...}}, {{#include ...}}, etc.).
    text = re.sub(r"\{\{#[^}]*\}\}", " ", text)
    # Convert markdown links [label](url) -> label; drop markdown images ![alt](url).
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    # Strip bare URLs.
    text = re.sub(r"https?://\S+", " ", text)
    # Strip RST directives, label anchors, inline role wrappers, and PEP email headers.
    text = _PEP_HEADER_RE.sub("", text)
    text = re.sub(r"^\s*\.\.\s+[^\n]*$", "", text, flags=re.M)
    if is_rst:
        text = re.sub(r":[a-z][a-z\-]*:`(?:[^<`]*<([^`>]+)>|([^`]+))`", lambda m: m.group(1) or m.group(2), text)
    # Strip empty code fences left after macro removal.
    text = re.sub(r"```[a-zA-Z0-9_,+\-]*\s*```", " ", text)
    # Drop markdown/RST horizontal divider lines and pipe-table separator rows.
    cleaned_lines = []
    for line in text.split("\n"):
        s = line.strip()
        if not s:
            cleaned_lines.append("")
            continue
        if re.fullmatch(r"[\-=*~`_+:|#\s]{3,}", s):
            continue
        if s.startswith("|") and s.count("|") >= 3 and re.fullmatch(r"[|\-:=\s]+", s):
            continue
        # Strip leading markdown heading hashes & RST option indent noise.
        line = re.sub(r"^#{1,6}\s+", "", line)
        cleaned_lines.append(line)
    text = "\n".join(cleaned_lines)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _is_noisy_paragraph(para):
    if len(para) < 30:
        return True
    # Drop pipe-heavy markdown tables & symbol-soup lines.
    punct_junk = sum(1 for c in para if c in "|-=*~")
    if punct_junk / len(para) > 0.18:
        return True
    if para.count("|") >= 5:
        return True
    return False


def chunk_to_lines(text, max_chars=2400, min_chars=80, is_rst=False):
    """Split long docs into clean single-line chunks suitable for prepare_training."""
    text = clean_text(text, is_rst=is_rst)
    if len(text) < min_chars:
        return []
    paragraphs = [re.sub(r"\s+", " ", p).strip() for p in text.split("\n\n")]
    paragraphs = [p for p in paragraphs if p and not _is_noisy_paragraph(p)]
    chunks = []
    buf = []
    buf_len = 0
    for para in paragraphs:
        if len(para) > max_chars:
            # Break oversized paragraph on sentence/space boundaries.
            words = para.split(" ")
            part = []
            part_len = 0
            for w in words:
                if part and part_len + len(w) + 1 > max_chars:
                    chunks.append(" ".join(part))
                    part = [w]
                    part_len = len(w)
                else:
                    part.append(w)
                    part_len += len(w) + 1
            if part:
                line = " ".join(part)
                if len(line) >= min_chars:
                    chunks.append(line)
            continue
        if buf and buf_len + len(para) + 1 > max_chars:
            chunks.append(" ".join(buf))
            buf = [para]
            buf_len = len(para)
        else:
            buf.append(para)
            buf_len += len(para) + 1
    if buf:
        line = " ".join(buf)
        if len(line) >= min_chars:
            chunks.append(line)
    return [c for c in chunks if len(c) >= min_chars]


def fetch_wikipedia_batch(params, host="en.wikipedia.org"):
    base = f"https://{host}/w/api.php?"
    # MediaWiki allows exlimit=20 when exintro=1 (whereas full-body extracts cap at 1/request).
    query = urllib.parse.urlencode({"action": "query", "format": "json", "explaintext": "1", "exintro": "1", "exlimit": "max", "prop": "extracts", **params})
    raw = http_get(base + query, timeout=45)
    data = json.loads(raw.decode("utf-8"))
    pages = data.get("query", {}).get("pages", {})
    docs = []
    for page in pages.values():
        extract = page.get("extract", "")
        title = page.get("title", "")
        if extract and len(extract.strip()) >= 120:
            docs.append(f"{title}: {extract}")
    return docs


def fetch_wikipedia(random_count, seed, include_seeds=True, host="en.wikipedia.org"):
    rng = random.Random(seed)
    docs = []
    if include_seeds:
        topics = list(WIKI_SEED_TOPICS)
        rng.shuffle(topics)
        for i in range(0, len(topics), 20):
            batch_titles = "|".join(topics[i:i + 20])
            try:
                docs.extend(fetch_wikipedia_batch({"titles": batch_titles, "redirects": "1"}, host=host))
            except Exception as exc:
                print(f"[{host}] seed batch warning: {exc}", flush=True)
            time.sleep(0.2)
    fetched = 0
    attempts = 0
    max_attempts = max(4, (random_count // 10) + 6)
    while fetched < random_count and attempts < max_attempts:
        attempts += 1
        want = min(20, random_count - fetched)
        try:
            batch_docs = fetch_wikipedia_batch({"generator": "random", "grnnamespace": "0", "grnlimit": str(want)}, host=host)
            docs.extend(batch_docs)
            fetched += len(batch_docs)
        except Exception as exc:
            print(f"[{host}] random batch warning: {exc}", flush=True)
            time.sleep(1.0)
        time.sleep(0.2)
    lines = []
    for d in docs:
        lines.extend(chunk_to_lines(d))
    return lines, {"source": f"{host} API", "license": "CC-BY-SA-4.0", "articles": len(docs), "chunks": len(lines)}


def fetch_github_docs(name, max_chunks, seed, github_token=None):
    spec = DOC_SOURCES[name]
    url = f"https://codeload.github.com/{spec['repo']}/tar.gz/refs/heads/{spec['branch']}"
    headers = {"User-Agent": USER_AGENT}
    if github_token:
        headers["Authorization"] = f"Bearer {github_token}"
    print(f"[{name}] streaming {spec['repo']} ({spec['branch']}) to temp file...", flush=True)
    lines = []
    files_read = 0
    # Stream directly to a self-deleting temp file to avoid holding full tarballs in RAM.
    req = urllib.request.Request(url, headers=headers)
    with tempfile.TemporaryFile() as tmp_tar:
        with urllib.request.urlopen(req, timeout=120) as resp:
            shutil.copyfileobj(resp, tmp_tar, length=256 * 1024)
        tmp_tar.seek(0)
        with tarfile.open(fileobj=tmp_tar, mode="r:gz") as tf:
            members = []
            for m in tf.getmembers():
                if not m.isfile() or m.size < 120 or m.size > 400_000:
                    continue
                parts = m.name.split("/", 1)
                if len(parts) < 2:
                    continue
                rel = parts[1]
                if any(rel.startswith(p) for p in spec["prefixes"]) and rel.lower().endswith(spec["exts"]):
                    members.append(m)
            rng = random.Random(seed)
            rng.shuffle(members)
            for m in members:
                fh = tf.extractfile(m)
                if fh is None:
                    continue
                raw = fh.read().decode("utf-8", errors="ignore")
                is_rst = m.name.lower().endswith(".rst")
                doc_chunks = chunk_to_lines(raw, is_rst=is_rst)
                if doc_chunks:
                    files_read += 1
                    lines.extend(doc_chunks)
                    if len(lines) >= max_chunks:
                        break
    gc.collect()
    if len(lines) > max_chunks:
        lines = lines[:max_chunks]
    return lines, {
        "source": f"https://github.com/{spec['repo']}",
        "branch": spec["branch"],
        "license": spec["license"],
        "files": files_read,
        "chunks": len(lines),
    }


def _load_offsets(path):
    if path and path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def _save_offsets(path, offsets):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(offsets, indent=2) + "\n", encoding="utf-8")


def _open_stream(ds, cursor):
    """Resume a HuggingFace IterableDataset from a saved state_dict (preferred) or small integer offset."""
    if isinstance(cursor, dict) and cursor and hasattr(ds, "load_state_dict"):
        try:
            ds.load_state_dict(cursor)
            return ds, iter(ds), 0, "state_dict"
        except Exception as exc:
            print(f"[stream] load_state_dict failed ({exc}); falling back to shuffled start.", flush=True)
            return ds, iter(ds), 0, "fallback_0"
    offset = int(cursor) if isinstance(cursor, (int, float)) else 0
    if 0 < offset <= 50_000:
        import itertools
        try:
            return ds, itertools.islice(iter(ds), offset, None), offset, "islice"
        except Exception as exc:
            print(f"[stream] islice({offset}) fallback to 0: {exc}", flush=True)
    elif offset > 50_000:
        # Huge legacy integer offsets (e.g. 919k / 1.74M) cause streaming skip timeouts,
        # and .shuffle(buffer_size=...) OOM-kills 12.7 GB Colab RAM (SIGKILL 9) on 2,410 Parquet shards.
        # Start directly from 0; seen_hashes skips already-seen chunks and state_dict saves the real cursor.
        print(f"[stream] legacy offset {offset:,} > 50,000; starting directly from 0 (seen_hashes filters duplicates).", flush=True)
        return ds, iter(ds), 0, "reset_0"
    return ds, iter(ds), 0, "start"


def _save_stream_cursor(ds, used_offset, rows_read, had_lines):
    if not had_lines:
        return 0
    if hasattr(ds, "state_dict"):
        try:
            st = ds.state_dict()
            if isinstance(st, dict) and st:
                return st
        except Exception:
            pass
    return used_offset + rows_read


def _cursor_label(cursor):
    if isinstance(cursor, dict):
        return f"state_dict({len(cursor)} keys)"
    return str(cursor)


def fetch_tinystories_optional(count, offset=0, seen_hashes=None):
    try:
        from datasets import load_dataset
    except ImportError:
        print("[tinystories] 'datasets' package not installed; skipping.", flush=True)
        return [], {"source": "roneneldan/TinyStories", "skipped": True, "chunks": 0}, offset
    ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    ds, it, used_offset, mode = _open_stream(ds, offset)
    lines = []
    rows_read = 0
    skipped_seen = 0
    try:
        for row in it:
            rows_read += 1
            text = " ".join(row["text"].split())
            if len(text) >= 60:
                chunk = text[:2400]
                if seen_hashes and short_hash(chunk) in seen_hashes:
                    skipped_seen += 1
                    continue
                lines.append(chunk)
                if len(lines) >= count:
                    break
    finally:
        # Close streaming iterator eagerly to avoid pyarrow/fsspec shutdown deadlock.
        if hasattr(it, "close"):
            try:
                it.close()
            except Exception:
                pass
        new_cursor = _save_stream_cursor(ds, used_offset, rows_read, bool(lines))
        del it, ds
        gc.collect()
    return lines, {
        "source": "roneneldan/TinyStories",
        "license": "CDLA-Sharing-1.0",
        "chunks": len(lines),
        "rows_read": rows_read,
        "skipped_seen": skipped_seen,
        "mode": mode,
        "cursor_start": _cursor_label(offset),
        "cursor_end": _cursor_label(new_cursor),
    }, new_cursor


def fetch_fineweb_edu_optional(count, offset=0, seen_hashes=None):
    """Fetch clean educational English prose from HuggingFaceFW/fineweb-edu (sample-10BT)."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("[fineweb_edu] 'datasets' package not installed; skipping.", flush=True)
        return [], {"source": "HuggingFaceFW/fineweb-edu", "skipped": True, "chunks": 0}, offset
    try:
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    except Exception as exc:
        print(f"[fineweb_edu] failed to load dataset: {exc}", flush=True)
        return [], {"source": "HuggingFaceFW/fineweb-edu", "error": str(exc), "chunks": 0}, offset
    ds, it, used_offset, mode = _open_stream(ds, offset)
    lines = []
    rows_read = 0
    skipped_seen = 0
    try:
        for row in it:
            rows_read += 1
            text = clean_text(str(row.get("text", "")))
            if len(text) < 120:
                continue
            for chunk in chunk_to_lines(text, max_chars=2400, min_chars=120):
                clean = " ".join(chunk.split())
                if len(clean) < 60:
                    continue
                if seen_hashes and short_hash(clean) in seen_hashes:
                    skipped_seen += 1
                    continue
                lines.append(clean)
                if len(lines) >= count:
                    break
            if len(lines) >= count:
                break
    finally:
        if hasattr(it, "close"):
            try:
                it.close()
            except Exception:
                pass
        new_cursor = _save_stream_cursor(ds, used_offset, rows_read, bool(lines))
        del it, ds
        gc.collect()
    return lines, {
        "source": "HuggingFaceFW/fineweb-edu (sample-10BT)",
        "license": "ODC-By-1.0",
        "chunks": len(lines),
        "rows_read": rows_read,
        "skipped_seen": skipped_seen,
        "mode": mode,
        "cursor_start": _cursor_label(offset),
        "cursor_end": _cursor_label(new_cursor),
    }, new_cursor


def _strip_license_header(code):
    lines = code.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    start = 0
    while start < min(len(lines), 40):
        s = lines[start].strip()
        if not s or s.startswith("#") or s.startswith("//") or s.startswith("/*") or s.startswith("*"):
            start += 1
            continue
        break
    return "\n".join(lines[start:]).strip()


def fetch_clean_code_optional(count, offset=0, seen_hashes=None):
    """Fetch clean deduplicated Python code from codeparrot/codeparrot-clean (non-gated)."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("[code] 'datasets' package not installed; skipping.", flush=True)
        return [], {"source": "codeparrot/codeparrot-clean", "skipped": True, "chunks": 0}, offset
    try:
        ds = load_dataset("codeparrot/codeparrot-clean", split="train", streaming=True)
    except Exception as exc:
        print(f"[code] failed to load dataset: {exc}", flush=True)
        return [], {"source": "codeparrot/codeparrot-clean", "error": str(exc), "chunks": 0}, offset
    ds, it, used_offset, mode = _open_stream(ds, offset)
    lines = []
    rows_read = 0
    skipped_seen = 0
    try:
        for row in it:
            rows_read += 1
            if row.get("autogenerated"):
                continue
            code = _strip_license_header(str(row.get("content", "")))
            if not (120 <= len(code) <= 8000):
                continue
            # Preserve real newlines and indentation for Sprout multi-line code training.
            normalized = code.replace("\r\n", "\n").replace("\r", "\n")
            kept_lines = [ln.rstrip() for ln in normalized.split("\n")]
            while kept_lines and not kept_lines[0].strip():
                kept_lines.pop(0)
            while kept_lines and not kept_lines[-1].strip():
                kept_lines.pop()
            # Collapse 3+ consecutive blank lines into at most 1 blank line.
            cleaned_lines = []
            blanks = 0
            for ln in kept_lines:
                if not ln.strip():
                    blanks += 1
                    if blanks <= 1:
                        cleaned_lines.append("")
                else:
                    blanks = 0
                    cleaned_lines.append(ln)
            formatted = "\n".join(cleaned_lines)
            if len(formatted) >= 100:
                chunk = formatted[:2400]
                if seen_hashes and short_hash(chunk) in seen_hashes:
                    skipped_seen += 1
                    continue
                lines.append(chunk)
                if len(lines) >= count:
                    break
    finally:
        if hasattr(it, "close"):
            try:
                it.close()
            except Exception:
                pass
        new_cursor = _save_stream_cursor(ds, used_offset, rows_read, bool(lines))
        del it, ds
        gc.collect()
    return lines, {
        "source": "codeparrot/codeparrot-clean",
        "license": "Apache-2.0 / MIT mix",
        "chunks": len(lines),
        "rows_read": rows_read,
        "skipped_seen": skipped_seen,
        "mode": mode,
        "cursor_start": _cursor_label(offset),
        "cursor_end": _cursor_label(new_cursor),
    }, new_cursor


def fetch_code_qa_optional(count, offset=0, seen_hashes=None):
    """Fetch clean multi-language problem -> solution pairs (Magicoder-OSS-Instruct-75K, non-gated)."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("[code_qa] 'datasets' package not installed; skipping.", flush=True)
        return [], {"source": "ise-uiuc/Magicoder-OSS-Instruct-75K", "skipped": True, "chunks": 0}, offset
    try:
        ds = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train", streaming=True)
    except Exception as exc:
        print(f"[code_qa] failed to load dataset: {exc}", flush=True)
        return [], {"source": "ise-uiuc/Magicoder-OSS-Instruct-75K", "error": str(exc), "chunks": 0}, offset
    ds, it, used_offset, mode = _open_stream(ds, offset)
    lines = []
    rows_read = 0
    skipped_seen = 0
    try:
        for row in it:
            rows_read += 1
            prob = " ".join(str(row.get("problem", "")).split())
            sol = " ".join(str(row.get("solution", "")).split())
            if not prob or not sol:
                continue
            text = f"<|user|> {prob} <|assistant|> {sol}"
            if 60 <= len(text) <= 2400:
                if seen_hashes and short_hash(text) in seen_hashes:
                    skipped_seen += 1
                    continue
                lines.append(text)
                if len(lines) >= count:
                    break
    finally:
        if hasattr(it, "close"):
            try:
                it.close()
            except Exception:
                pass
        new_cursor = _save_stream_cursor(ds, used_offset, rows_read, bool(lines))
        del it, ds
        gc.collect()
    return lines, {
        "source": "ise-uiuc/Magicoder-OSS-Instruct-75K",
        "license": "Apache-2.0",
        "chunks": len(lines),
        "rows_read": rows_read,
        "skipped_seen": skipped_seen,
        "mode": mode,
        "cursor_start": _cursor_label(offset),
        "cursor_end": _cursor_label(new_cursor),
    }, new_cursor


def fetch_qa_optional(count, offset=0, seen_hashes=None):
    """Fetch clean text Q&A / instruction pairs (personal-use fine-tuning stage)."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("[qa] 'datasets' package not installed; skipping.", flush=True)
        return [], {"source": "yahma/alpaca-cleaned", "skipped": True, "chunks": 0}, offset
    try:
        ds = load_dataset("yahma/alpaca-cleaned", split="train", streaming=True)
    except Exception as exc:
        print(f"[qa] failed to load dataset: {exc}", flush=True)
        return [], {"source": "yahma/alpaca-cleaned", "error": str(exc), "chunks": 0}, offset
    ds, it, used_offset, mode = _open_stream(ds, offset)
    lines = []
    rows_read = 0
    skipped_seen = 0
    try:
        for row in it:
            rows_read += 1
            instr = " ".join(str(row.get("instruction", "")).split())
            inp = " ".join(str(row.get("input", "")).split())
            out = " ".join(str(row.get("output", "")).split())
            if not instr or not out:
                continue
            q = f"{instr} {inp}".strip() if inp else instr
            text = f"<|user|> {q} <|assistant|> {out}"
            if 40 <= len(text) <= 2400:
                if seen_hashes and short_hash(text) in seen_hashes:
                    skipped_seen += 1
                    continue
                lines.append(text)
                if len(lines) >= count:
                    break
    finally:
        if hasattr(it, "close"):
            try:
                it.close()
            except Exception:
                pass
        new_cursor = _save_stream_cursor(ds, used_offset, rows_read, bool(lines))
        del it, ds
        gc.collect()
    return lines, {
        "source": "yahma/alpaca-cleaned",
        "license": "CC-BY-NC-4.0 (personal use)",
        "chunks": len(lines),
        "rows_read": rows_read,
        "skipped_seen": skipped_seen,
        "mode": mode,
        "cursor_start": _cursor_label(offset),
        "cursor_end": _cursor_label(new_cursor),
    }, new_cursor


def fetch_dolly_qa_optional(count, offset=0, seen_hashes=None):
    """Fetch clean human-written general Q&A / conversation pairs (Dolly-15k)."""
    try:
        from datasets import load_dataset
    except ImportError:
        return [], {"source": "databricks/databricks-dolly-15k", "skipped": True, "chunks": 0}, offset
    try:
        ds = load_dataset("databricks/databricks-dolly-15k", split="train", streaming=True)
    except Exception as exc:
        print(f"[dolly_qa] failed to load dataset: {exc}", flush=True)
        return [], {"source": "databricks/databricks-dolly-15k", "error": str(exc), "chunks": 0}, offset
    ds, it, used_offset, mode = _open_stream(ds, offset)
    lines = []
    rows_read = 0
    skipped_seen = 0
    try:
        for row in it:
            rows_read += 1
            instr = " ".join(str(row.get("instruction", "")).split())
            ctx = " ".join(str(row.get("context", "")).split())
            resp = " ".join(str(row.get("response", "")).split())
            if not instr or not resp:
                continue
            if ctx:
                text = f"<|result|> {ctx} <|user|> {instr} <|assistant|> {resp}"
            else:
                text = f"<|user|> {instr} <|assistant|> {resp}"
            if 35 <= len(text) <= 2400:
                if seen_hashes and short_hash(text) in seen_hashes:
                    skipped_seen += 1
                    continue
                lines.append(text)
                if len(lines) >= count:
                    break
    finally:
        if hasattr(it, "close"):
            try:
                it.close()
            except Exception:
                pass
        new_cursor = _save_stream_cursor(ds, used_offset, rows_read, bool(lines))
        del it, ds
        gc.collect()
    return lines, {
        "source": "databricks/databricks-dolly-15k",
        "license": "CC-BY-SA-3.0",
        "chunks": len(lines),
        "rows_read": rows_read,
        "skipped_seen": skipped_seen,
        "mode": mode,
        "cursor_start": _cursor_label(offset),
        "cursor_end": _cursor_label(new_cursor),
    }, new_cursor


def fetch_ultrachat_optional(count, offset=0, seen_hashes=None):
    """Fetch real multi-turn conversational chat pairs (UltraChat-200k)."""
    try:
        from datasets import load_dataset
    except ImportError:
        return [], {"source": "HuggingFaceH4/ultrachat_200k", "skipped": True, "chunks": 0}, offset
    try:
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    except Exception as exc:
        print(f"[ultrachat] failed to load dataset: {exc}", flush=True)
        return [], {"source": "HuggingFaceH4/ultrachat_200k", "error": str(exc), "chunks": 0}, offset
    ds, it, used_offset, mode = _open_stream(ds, offset)
    lines = []
    rows_read = 0
    skipped_seen = 0
    try:
        for row in it:
            rows_read += 1
            msgs = row.get("messages") or []
            parts = []
            for m in msgs:
                role = m.get("role")
                content = " ".join(str(m.get("content", "")).split())
                if not content or role not in ("user", "assistant"):
                    continue
                tag = "<|user|>" if role == "user" else "<|assistant|>"
                chunk = f"{tag} {content}"
                if sum(len(p) for p in parts) + len(chunk) > 2200 and parts:
                    break
                parts.append(chunk)
            if len(parts) < 2 or not parts[0].startswith("<|user|>"):
                continue
            text = " ".join(parts)
            if 40 <= len(text) <= 2400:
                if seen_hashes and short_hash(text) in seen_hashes:
                    skipped_seen += 1
                    continue
                lines.append(text)
                if len(lines) >= count:
                    break
    finally:
        if hasattr(it, "close"):
            try:
                it.close()
            except Exception:
                pass
        new_cursor = _save_stream_cursor(ds, used_offset, rows_read, bool(lines))
        del it, ds
        gc.collect()
    return lines, {
        "source": "HuggingFaceH4/ultrachat_200k",
        "license": "MIT",
        "chunks": len(lines),
        "rows_read": rows_read,
        "skipped_seen": skipped_seen,
        "mode": mode,
        "cursor_start": _cursor_label(offset),
        "cursor_end": _cursor_label(new_cursor),
    }, new_cursor


def fetch_cosmopedia_optional(count, offset=0, seen_hashes=None):
    """Fetch SmolLM synthetic textbooks & clear explanations (cosmopedia-v2)."""
    try:
        from datasets import load_dataset
    except ImportError:
        return [], {"source": "HuggingFaceTB/smollm-corpus (cosmopedia-v2)", "skipped": True, "chunks": 0}, offset
    try:
        ds = load_dataset("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", split="train", streaming=True)
    except Exception as exc:
        print(f"[cosmopedia] failed to load dataset: {exc}", flush=True)
        return [], {"source": "HuggingFaceTB/smollm-corpus (cosmopedia-v2)", "error": str(exc), "chunks": 0}, offset
    ds, it, used_offset, mode = _open_stream(ds, offset)
    lines = []
    rows_read = 0
    skipped_seen = 0
    try:
        for row in it:
            rows_read += 1
            text = " ".join(str(row.get("text", "")).split())
            if len(text) < 200:
                continue
            for i in range(0, min(len(text), 4800), 2200):
                chunk = text[i:i + 2200].strip()
                if len(chunk) < 180:
                    continue
                if seen_hashes and short_hash(chunk) in seen_hashes:
                    skipped_seen += 1
                    continue
                lines.append(chunk)
                if len(lines) >= count:
                    break
            if len(lines) >= count:
                break
    finally:
        if hasattr(it, "close"):
            try:
                it.close()
            except Exception:
                pass
        new_cursor = _save_stream_cursor(ds, used_offset, rows_read, bool(lines))
        del it, ds
        gc.collect()
    return lines, {
        "source": "HuggingFaceTB/smollm-corpus (cosmopedia-v2)",
        "license": "Apache-2.0",
        "chunks": len(lines),
        "rows_read": rows_read,
        "skipped_seen": skipped_seen,
        "mode": mode,
        "cursor_start": _cursor_label(offset),
        "cursor_end": _cursor_label(new_cursor),
    }, new_cursor


def fetch_wiki_hf_optional(count, offset=0, seen_hashes=None):
    """Fetch full English Wikipedia via fast Parquet streaming (6.4M articles)."""
    try:
        from datasets import load_dataset
    except ImportError:
        return [], {"source": "wikimedia/wikipedia (20231101.en)", "skipped": True, "chunks": 0}, offset
    try:
        ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
    except Exception as exc:
        print(f"[wikipedia_hf] failed to load dataset: {exc}", flush=True)
        return [], {"source": "wikimedia/wikipedia (20231101.en)", "error": str(exc), "chunks": 0}, offset
    ds, it, used_offset, mode = _open_stream(ds, offset)
    lines = []
    rows_read = 0
    skipped_seen = 0
    try:
        for row in it:
            rows_read += 1
            title = " ".join(str(row.get("title", "")).split())
            text = " ".join(str(row.get("text", "")).split())
            if len(text) < 250:
                continue
            prefix = f"{title}: " if title else ""
            for i in range(0, min(len(text), 4400), 2100):
                body = text[i:i + 2100].strip()
                if len(body) < 180:
                    continue
                chunk = (prefix + body)[:2300]
                if seen_hashes and short_hash(chunk) in seen_hashes:
                    skipped_seen += 1
                    continue
                lines.append(chunk)
                if len(lines) >= count:
                    break
            if len(lines) >= count:
                break
    finally:
        if hasattr(it, "close"):
            try:
                it.close()
            except Exception:
                pass
        new_cursor = _save_stream_cursor(ds, used_offset, rows_read, bool(lines))
        del it, ds
        gc.collect()
    return lines, {
        "source": "wikimedia/wikipedia (20231101.en)",
        "license": "CC-BY-SA-3.0",
        "chunks": len(lines),
        "rows_read": rows_read,
        "skipped_seen": skipped_seen,
        "mode": mode,
        "cursor_start": _cursor_label(offset),
        "cursor_end": _cursor_label(new_cursor),
    }, new_cursor


def fetch_math_optional(count, offset=0, seen_hashes=None):
    """Fetch clean step-by-step math & reasoning text (SmolLM FineMath-4plus)."""
    try:
        from datasets import load_dataset
    except ImportError:
        return [], {"source": "HuggingFaceTB/finemath", "skipped": True, "chunks": 0}, offset
    try:
        ds = load_dataset("HuggingFaceTB/finemath", "finemath-4plus", split="train", streaming=True)
    except Exception as exc:
        print(f"[finemath] failed to load dataset: {exc}", flush=True)
        return [], {"source": "HuggingFaceTB/finemath", "error": str(exc), "chunks": 0}, offset
    ds, it, used_offset, mode = _open_stream(ds, offset)
    lines = []
    rows_read = 0
    skipped_seen = 0
    try:
        for row in it:
            rows_read += 1
            text = " ".join(str(row.get("text", "")).split())
            if 160 <= len(text) <= 3200:
                chunk = text[:2400]
                if seen_hashes and short_hash(chunk) in seen_hashes:
                    skipped_seen += 1
                    continue
                lines.append(chunk)
                if len(lines) >= count:
                    break
    finally:
        if hasattr(it, "close"):
            try:
                it.close()
            except Exception:
                pass
        new_cursor = _save_stream_cursor(ds, used_offset, rows_read, bool(lines))
        del it, ds
        gc.collect()
    return lines, {
        "source": "HuggingFaceTB/finemath (finemath-4plus)",
        "license": "ODC-By",
        "chunks": len(lines),
        "rows_read": rows_read,
        "skipped_seen": skipped_seen,
        "mode": mode,
        "cursor_start": _cursor_label(offset),
        "cursor_end": _cursor_label(new_cursor),
    }, new_cursor


def load_identity_sft_lines():
    """Load curated local identity / greeting / core-fact SFT pairs for Pebble."""
    path = Path(__file__).resolve().parent / "pebble_identity_sft.txt"
    if not path.is_file():
        return []
    lines = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        clean = " ".join(raw.split())
        if clean.startswith("<|user|>") and "<|assistant|>" in clean and len(clean) >= 30:
            lines.append(clean)
    return lines


def short_hash(line):
    return hashlib.sha256(line.encode("utf-8")).hexdigest()[:16]


def load_seen_hashes(path):
    if path and path.is_file():
        return set(l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip())
    return set()


def save_seen_hashes(path, hashes, max_entries=250_000):
    items = sorted(hashes)
    if len(items) > max_entries:
        items = items[-max_entries:]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(items) + ("\n" if items else ""), encoding="utf-8")


def build_corpus(args):
    args.output.mkdir(parents=True, exist_ok=True)
    sources = [s.strip().lower() for s in args.sources.split(",") if s.strip()]
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or None
    seed = args.seed if args.seed is not None else int(datetime.now(timezone.utc).strftime("%Y%m%d"))
    rng = random.Random(seed)
    all_lines = []
    source_meta = {}

    if "simple_wiki" in sources:
        try:
            sw_lines, meta = fetch_wikipedia(args.wiki_articles, seed + 17, include_seeds=True, host="simple.wikipedia.org")
            all_lines.extend(sw_lines)
            source_meta["simple_wiki"] = meta
            print(f"[simple_wiki] {len(sw_lines)} chunks", flush=True)
        except Exception as exc:
            print(f"[simple_wiki] failed: {exc}", flush=True)
            source_meta["simple_wiki"] = {"error": str(exc), "chunks": 0}

    if "wikipedia" in sources:
        try:
            wiki_lines, meta = fetch_wikipedia(args.wiki_articles, seed, include_seeds=True, host="en.wikipedia.org")
            all_lines.extend(wiki_lines)
            source_meta["wikipedia"] = meta
            print(f"[wikipedia] {len(wiki_lines)} chunks", flush=True)
        except Exception as exc:
            print(f"[wikipedia] failed: {exc}", flush=True)
            source_meta["wikipedia"] = {"error": str(exc), "chunks": 0}

    for name in sources:
        if name in DOC_SOURCES:
            try:
                doc_lines, meta = fetch_github_docs(name, args.max_chunks_per_source, seed, github_token=token)
                all_lines.extend(doc_lines)
                source_meta[name] = meta
                print(f"[{name}] {len(doc_lines)} chunks", flush=True)
            except Exception as exc:
                print(f"[{name}] failed: {exc}", flush=True)
                source_meta[name] = {"error": str(exc), "chunks": 0}

    offsets = _load_offsets(args.offsets_file)
    seen_hashes = load_seen_hashes(args.seen_file)
    # Seed default offsets past Version #6/#7's first pass when upgrading from an older checkpoint without stream_offsets.json.
    if seen_hashes and not offsets:
        offsets = {"fineweb_edu": 15000, "clean_code": 2500, "code_qa": 800, "tinystories": 0, "qa": 0}

    if args.include_cosmopedia > 0:
        cp_lines, cpmeta, new_cpoff = fetch_cosmopedia_optional(args.include_cosmopedia, offset=offsets.get("cosmopedia", 0), seen_hashes=seen_hashes)
        offsets["cosmopedia"] = new_cpoff
        all_lines.extend(cp_lines)
        source_meta["cosmopedia"] = cpmeta
        print(f"[cosmopedia] {len(cp_lines)} fresh chunks (mode={cpmeta.get('mode')}, skipped_seen={cpmeta.get('skipped_seen', 0)}, cursor={cpmeta.get('cursor_start')} -> {cpmeta.get('cursor_end')})", flush=True)

    if args.include_wiki_hf > 0:
        wh_lines, whmeta, new_whoff = fetch_wiki_hf_optional(args.include_wiki_hf, offset=offsets.get("wikipedia_hf", 0), seen_hashes=seen_hashes)
        offsets["wikipedia_hf"] = new_whoff
        all_lines.extend(wh_lines)
        source_meta["wikipedia_hf"] = whmeta
        print(f"[wikipedia_hf] {len(wh_lines)} fresh chunks (mode={whmeta.get('mode')}, skipped_seen={whmeta.get('skipped_seen', 0)}, cursor={whmeta.get('cursor_start')} -> {whmeta.get('cursor_end')})", flush=True)

    if args.include_math > 0:
        math_lines, mmeta, new_moff = fetch_math_optional(args.include_math, offset=offsets.get("finemath", 0), seen_hashes=seen_hashes)
        offsets["finemath"] = new_moff
        all_lines.extend(math_lines)
        source_meta["finemath"] = mmeta
        print(f"[finemath] {len(math_lines)} fresh chunks (mode={mmeta.get('mode')}, skipped_seen={mmeta.get('skipped_seen', 0)}, cursor={mmeta.get('cursor_start')} -> {mmeta.get('cursor_end')})", flush=True)

    if args.include_fineweb > 0:
        fw_lines, meta, new_off = fetch_fineweb_edu_optional(args.include_fineweb, offset=offsets.get("fineweb_edu", 0), seen_hashes=seen_hashes)
        offsets["fineweb_edu"] = new_off
        all_lines.extend(fw_lines)
        source_meta["fineweb_edu"] = meta
        print(f"[fineweb_edu] {len(fw_lines)} fresh chunks (mode={meta.get('mode')}, skipped_seen={meta.get('skipped_seen', 0)}, cursor={meta.get('cursor_start')} -> {meta.get('cursor_end')})", flush=True)

    if args.include_tinystories > 0:
        ts_lines, meta, new_off = fetch_tinystories_optional(args.include_tinystories, offset=offsets.get("tinystories", 0), seen_hashes=seen_hashes)
        offsets["tinystories"] = new_off
        all_lines.extend(ts_lines)
        source_meta["tinystories"] = meta
        print(f"[tinystories] {len(ts_lines)} fresh chunks (mode={meta.get('mode')}, skipped_seen={meta.get('skipped_seen', 0)}, cursor={meta.get('cursor_start')} -> {meta.get('cursor_end')})", flush=True)

    if args.include_code > 0:
        code_lines, meta, new_off = fetch_clean_code_optional(args.include_code, offset=offsets.get("clean_code", 0), seen_hashes=seen_hashes)
        offsets["clean_code"] = new_off
        all_lines.extend(code_lines)
        source_meta["clean_code"] = meta
        print(f"[clean_code] {len(code_lines)} fresh chunks (mode={meta.get('mode')}, skipped_seen={meta.get('skipped_seen', 0)}, cursor={meta.get('cursor_start')} -> {meta.get('cursor_end')})", flush=True)

    if args.include_code_qa > 0:
        cqa_lines, meta, new_off = fetch_code_qa_optional(args.include_code_qa, offset=offsets.get("code_qa", 0), seen_hashes=seen_hashes)
        offsets["code_qa"] = new_off
        all_lines.extend(cqa_lines)
        source_meta["code_qa"] = meta
        print(f"[code_qa] {len(cqa_lines)} fresh chunks (mode={meta.get('mode')}, skipped_seen={meta.get('skipped_seen', 0)}, cursor={meta.get('cursor_start')} -> {meta.get('cursor_end')})", flush=True)

    if args.include_qa > 0:
        qa_lines, meta, new_off = fetch_qa_optional(args.include_qa, offset=offsets.get("qa", 0), seen_hashes=seen_hashes)
        offsets["qa"] = new_off
        all_lines.extend(qa_lines)
        source_meta["qa"] = meta
        print(f"[qa] {len(qa_lines)} fresh chunks (mode={meta.get('mode')}, skipped_seen={meta.get('skipped_seen', 0)}, cursor={meta.get('cursor_start')} -> {meta.get('cursor_end')})", flush=True)

        dolly_target = max(1, args.include_qa)
        dolly_lines, dmeta, new_doff = fetch_dolly_qa_optional(dolly_target, offset=offsets.get("dolly_qa", 0), seen_hashes=seen_hashes)
        offsets["dolly_qa"] = new_doff
        all_lines.extend(dolly_lines)
        source_meta["dolly_qa"] = dmeta
        print(f"[dolly_qa] {len(dolly_lines)} fresh chunks (mode={dmeta.get('mode')}, skipped_seen={dmeta.get('skipped_seen', 0)}, cursor={dmeta.get('cursor_start')} -> {dmeta.get('cursor_end')})", flush=True)

        uc_target = max(1, args.include_qa)
        uc_lines, umeta, new_uoff = fetch_ultrachat_optional(uc_target, offset=offsets.get("ultrachat", 0), seen_hashes=seen_hashes)
        offsets["ultrachat"] = new_uoff
        all_lines.extend(uc_lines)
        source_meta["ultrachat"] = umeta
        print(f"[ultrachat] {len(uc_lines)} fresh chunks (mode={umeta.get('mode')}, skipped_seen={umeta.get('skipped_seen', 0)}, cursor={umeta.get('cursor_start')} -> {umeta.get('cursor_end')})", flush=True)

    _save_offsets(args.output / "stream_offsets.json", offsets)

    # Deduplicate cleanly (preserving newlines & indentation for multi-line code).
    seen = set()
    unique_lines = []
    for line in all_lines:
        clean = line.strip("\r\n")
        if "\n" not in clean:
            clean = " ".join(clean.split())
        min_len = 30 if clean.startswith("<|user|>") else 60
        if len(clean) >= min_len and clean not in seen:
            seen.add(clean)
            unique_lines.append(clean)

    # Reuse frozen validation set if provided (apples-to-apples loss across nightly runs).
    val_lines = []
    reused_val = False
    if args.reuse_validation and args.reuse_validation.is_file():
        val_lines = [l.strip() for l in args.reuse_validation.read_text(encoding="utf-8").splitlines() if l.strip()]
        val_set = set(val_lines)
        unique_lines = [l for l in unique_lines if l not in val_set]
        reused_val = True
        print(f"[validation] reused {len(val_lines)} frozen lines from {args.reuse_validation}", flush=True)
    else:
        rng.shuffle(unique_lines)
        if len(unique_lines) < 20:
            raise RuntimeError(f"Insufficient internet corpus fetched ({len(unique_lines)} lines)")
        val_count = min(args.validation_count, max(5, len(unique_lines) // 10))
        val_lines = unique_lines[:val_count]
        unique_lines = unique_lines[val_count:]

    if len(unique_lines) < 10 or not val_lines:
        raise RuntimeError(f"Need >=10 train and >=1 val lines, got train={len(unique_lines)}, val={len(val_lines)}")

    # Prioritize unseen chunks across nights while allowing up to 25% replay so it never starves/forgets.
    fresh_lines = [l for l in unique_lines if short_hash(l) not in seen_hashes]
    replay_lines = [l for l in unique_lines if short_hash(l) in seen_hashes]
    if seen_hashes and not fresh_lines and not args.allow_replay_only:
        raise RuntimeError(
            "Fetched 0 fresh unseen chunks (all lines already in seen_hashes.txt). "
            "Aborting round to prevent overfitting on duplicate data."
        )
    rng.shuffle(fresh_lines)
    rng.shuffle(replay_lines)
    if seen_hashes and fresh_lines:
        replay_cap = max(10, int(len(fresh_lines) * 0.25))
        selected = fresh_lines + replay_lines[:replay_cap]
    else:
        selected = unique_lines
    rng.shuffle(selected)
    if args.max_train_lines > 0 and len(selected) > args.max_train_lines:
        selected = selected[:args.max_train_lines]
    unique_lines = selected

    # Persist updated seen hashes to output directory so auto_train_kaggle can sync it.
    updated_hashes = seen_hashes | {short_hash(l) for l in unique_lines}
    save_seen_hashes(args.output / "seen_hashes.txt", updated_hashes)

    # Mix curated Pebble identity, greetings, multi-turn topic switches, and core facts into every SFT round.
    identity_added = 0
    if args.include_qa > 0:
        id_lines = load_identity_sft_lines()
        if id_lines:
            repeats = 5
            mix = id_lines * repeats
            unique_lines.extend(mix)
            rng.shuffle(unique_lines)
            identity_added = len(mix)
            source_meta["pebble_identity"] = {"unique": len(id_lines), "repeats": repeats, "chunks": identity_added}
            print(f"[pebble_identity] mixed {len(id_lines)} x {repeats} = {identity_added} curated SFT pairs", flush=True)

    train_path = args.output / "train.txt"
    val_path = args.output / "validation.txt"
    doc_sep = "\x1e" if any("\n" in l for l in unique_lines) else "\n"
    train_bytes = (doc_sep.join(unique_lines) + doc_sep).encode("utf-8")
    val_bytes = (doc_sep.join(val_lines) + doc_sep).encode("utf-8")
    train_path.write_bytes(train_bytes)
    val_path.write_bytes(val_bytes)

    manifest = {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "seed": seed,
        "sources_requested": sources,
        "sources": source_meta,
        "reused_validation": reused_val,
        "fresh_chunks": len(fresh_lines),
        "replay_chunks": len(unique_lines) - min(len(fresh_lines), len(unique_lines)) if seen_hashes and fresh_lines else 0,
        "seen_hashes_total": len(updated_hashes),
        "files": {
            "train.txt": {"documents": len(unique_lines), "bytes": len(train_bytes), "sha256": hashlib.sha256(train_bytes).hexdigest()},
            "validation.txt": {"documents": len(val_lines), "bytes": len(val_bytes), "sha256": hashlib.sha256(val_bytes).hexdigest()},
        },
    }
    (args.output / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sources", default="simple_wiki,wikipedia,rust,go,python,js,typescript,git",
                   help="Comma-separated list: simple_wiki,wikipedia,rust,go,python,js,typescript,git")
    p.add_argument("--wiki-articles", type=int, default=120, help="Number of random Wikipedia articles to fetch in addition to curated CS/science topics")
    p.add_argument("--max-chunks-per-source", type=int, default=2000)
    p.add_argument("--max-train-lines", type=int, default=100000)
    p.add_argument("--validation-count", type=int, default=400)
    p.add_argument("--reuse-validation", type=Path, help="Existing frozen validation.txt to keep loss comparable across runs")
    p.add_argument("--seen-file", type=Path, help="Prior seen_hashes.txt to prioritize unseen chunks across nights")
    p.add_argument("--offsets-file", type=Path, help="Prior stream_offsets.json so HF streams resume where last night left off")
    p.add_argument("--include-cosmopedia", type=int, default=0, help="Optional number of Cosmopedia-v2 synthetic textbook chunks")
    p.add_argument("--include-wiki-hf", type=int, default=0, help="Optional number of full English Wikipedia chunks (HF Parquet stream)")
    p.add_argument("--include-math", type=int, default=0, help="Optional number of FineMath-4plus chunks (clean math & reasoning)")
    p.add_argument("--include-fineweb", type=int, default=0, help="Optional number of FineWeb-Edu chunks to mix in")
    p.add_argument("--include-code", type=int, default=0, help="Optional number of clean Python code chunks (codeparrot-clean)")
    p.add_argument("--include-code-qa", type=int, default=0, help="Optional number of multi-language coding Q&A pairs (Magicoder-OSS-Instruct-75K)")
    p.add_argument("--include-tinystories", type=int, default=0, help="Optional number of TinyStories records to mix in")
    p.add_argument("--include-qa", type=int, default=0, help="Optional number of Q&A instruction pairs to mix in")
    p.add_argument("--seed", type=int, default=None, help="Override daily UTC date seed")
    p.add_argument("--allow-replay-only", action="store_true", help="Allow training even when 0 unseen fresh chunks were fetched")
    args = p.parse_args(argv)
    build_corpus(args)
    if args.include_cosmopedia > 0 or args.include_wiki_hf > 0 or args.include_math > 0 or args.include_tinystories > 0 or args.include_fineweb > 0 or args.include_code > 0 or args.include_code_qa > 0 or args.include_qa > 0:
        # Workaround for HuggingFace datasets/pyarrow streaming thread deadlock on interpreter exit
        # (observed on Kaggle Version #4: '[Errno 9] Bad file descriptor' hung for 2.5 hr until SIGKILL).
        import sys
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
