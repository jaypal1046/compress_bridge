#!/usr/bin/env python3
"""Minimal zero-dependency Search / RAG harness wrapping interactive_brain.exe.

Intercepts `<|search|> <query>` outputs from Pebble / Sprout, fetches a short
snippet from DuckDuckGo Instant Answer + Wikipedia summary API (or optional local
docs folder), pastes it back as `<|result|> ...`, and asks the LLM to summarize.

Usage:
    python training/rag_harness.py --state models/latest-v4
    python training/rag_harness.py --state models/latest-v4 --docs .
"""
import argparse
import json
import re
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path

SEARCH_RE = re.compile(r"<\|search\|>\s*([^\n<]+)")


def search_local_docs(query, docs_dir, max_chars=400):
    if not docs_dir:
        return ""
    words = [w.lower() for w in re.findall(r"[a-zA-Z0-9_]+", query) if len(w) > 2]
    if not words:
        return ""
    best_score = 0
    best_snippet = ""
    for p in Path(docs_dir).rglob("*"):
        if not p.is_file() or p.suffix.lower() not in {".md", ".txt", ".py", ".cpp", ".h"}:
            continue
        if any(part.startswith(".") or part in {"build", "models", "node_modules"} for part in p.parts):
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        low = text.lower()
        score = sum(low.count(w) for w in words)
        if score > best_score:
            idx = low.find(words[0])
            start = max(0, idx - 80)
            best_snippet = " ".join(text[start:start + max_chars].split())
            best_score = score
    return best_snippet if best_score > 0 else ""


def search_web(query, max_chars=450, timeout=6):
    """Fetch a short plain-text summary from DuckDuckGo / Wikipedia (no API key)."""
    headers = {"User-Agent": "CompressBridgeHarness/1.0 (personal-research)"}
    try:
        url = "https://api.duckduckgo.com/?" + urllib.parse.urlencode(
            {"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"}
        )
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        abstract = " ".join(str(data.get("AbstractText", "")).split())
        if abstract:
            return abstract[:max_chars]
    except Exception:
        pass

    try:
        title = urllib.parse.quote(query.strip().replace(" ", "_"))
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{title}"
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        extract = " ".join(str(data.get("extract", "")).split())
        if extract:
            return extract[:max_chars]
    except Exception:
        pass
    return ""


def run_model_once(binary, state, prompt, max_tokens, temp, top_k, rep_penalty):
    cmd = [
        str(binary), "--state", str(state), "--auto-config", "--no-stream",
        "--max-tokens", str(max_tokens), "--temp", str(temp),
        "--top-k", str(top_k), "--rep-penalty", str(rep_penalty),
    ]
    proc = subprocess.run(cmd, input=f"{prompt}\nexit\n", text=True, capture_output=True, timeout=120)
    lines = [l for l in proc.stdout.splitlines() if not l.startswith("[") and "Experimental local" not in l]
    out = "\n".join(lines).strip()
    if out.startswith("> "):
        out = out[2:]
    return out.strip()


def main():
    p = argparse.ArgumentParser(description="Search/RAG harness for Compress Bridge interactive_brain")
    p.add_argument("--binary", default="build/dev/interactive_brain.exe")
    p.add_argument("--state", default="models/latest-v4")
    p.add_argument("--docs", help="Optional local directory to search before web")
    p.add_argument("--max-tokens", type=int, default=96)
    p.add_argument("--temp", type=float, default=0.7)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--rep-penalty", type=float, default=1.15)
    args = p.parse_args()

    print(f"=== Compress Bridge Harness ({args.state}) === Type 'exit' to quit.")
    while True:
        try:
            q = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit"}:
            break

        prompt = f"<|user|> {q} <|assistant|> "
        reply = run_model_once(args.binary, args.state, prompt, args.max_tokens, args.temp, args.top_k, args.rep_penalty)
        m = SEARCH_RE.search(reply)
        if m:
            search_q = m.group(1).strip()
            print(f"[harness] searching: {search_q!r}", flush=True)
            snippet = search_local_docs(search_q, args.docs) or search_web(search_q)
            if snippet:
                grounded = f"<|result|> {snippet} <|user|> {q} <|assistant|> "
                reply = run_model_once(args.binary, args.state, grounded, args.max_tokens, args.temp, args.top_k, args.rep_penalty)
                print(f"[harness] source snippet: {snippet[:120]}...", flush=True)
            else:
                print("[harness] no search result found.", flush=True)
        print(f"ai> {reply}")


if __name__ == "__main__":
    main()
