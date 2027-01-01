"""Launch one nightly, resumable Compress Bridge v3 GPU training run on Kaggle.

Pushes a thin bootstrapper that clones the repo directly from GitHub inside Kaggle
(using GITHUB_TOKEN from Kaggle Secrets if attached), fetches fresh internet data
(Wikipedia + programming language docs), resumes from the private checkpoint dataset,
and runs for a bounded nightly budget (default 4 hr/night -> 28 hr/week safe under 30 hr/week).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

OWNER = os.environ.get("KAGGLE_OWNER", "jaypal1046")
REPO = os.environ.get("CB_REPO", "jaypal1046/compress_bridge")
BRANCH = os.environ.get("CB_BRANCH", "main")
KERNEL = os.environ.get("KAGGLE_KERNEL", f"{OWNER}/compress-bridge-sprout-auto-train")
CHECKPOINT = os.environ.get("CB_CHECKPOINT_DATASET", f"{OWNER}/compress-bridge-sprout-checkpoints")
REQUIRED_FILES = ("last.pt", "weights.bin", "tokenizer.bin", "validation.txt", "metrics.json", "TRAINING_STATUS.md")
OPTIONAL_FILES = ("last_weights.bin", "pretrain_weights.bin", "run_summary.json", "dataset_manifest.json", "curriculum_state.json", "seen_hashes.txt", "stream_offsets.json", "source_revision.txt")
QUEUE_TIMEOUT_EXIT = 2


def cli(*args):
    p = subprocess.run(["kaggle", *map(str, args)], text=True, capture_output=True)
    if p.returncode:
        raise RuntimeError((p.stdout + p.stderr).strip())
    return p.stdout


def dataset_exists(slug):
    # Prefer direct files lookup (immune to Warning lines before CSV output in Kaggle CLI 2.x).
    fcheck = subprocess.run(["kaggle", "datasets", "files", str(slug)], text=True, capture_output=True)
    if fcheck.returncode == 0 and "404" not in (fcheck.stdout + fcheck.stderr) and "403" not in (fcheck.stdout + fcheck.stderr):
        return True
    import csv
    import io
    tail = slug.split("/")[-1]
    out = cli("datasets", "list", "--mine", "--search", tail, "--csv", "--page-size", "200")
    lines = [line for line in out.splitlines() if line.strip() and not line.lower().startswith("warning:")]
    if not lines or lines[0].lower().startswith("no datasets"):
        return False
    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    if reader.fieldnames and "ref" in reader.fieldnames:
        return any((row.get("ref") or "").strip().lower() == slug.lower() for row in reader)
    return any(slug.lower() == line.split(",")[0].strip().lower() for line in lines[1:])


def build_bootstrap(max_seconds, batch_size, merges, sources, wiki_articles, smoke):
    return f"""import os, shutil, subprocess, sys
from pathlib import Path

os.environ["CB_REPO"] = {REPO!r}
os.environ["CB_BRANCH"] = {BRANCH!r}
os.environ["CB_CHECKPOINT_DATASET"] = {CHECKPOINT!r}
os.environ["CB_MAX_SECONDS"] = {str(max_seconds)!r}
os.environ["CB_BATCH_SIZE"] = {str(batch_size)!r}
os.environ["CB_MERGES"] = {str(merges)!r}
os.environ["CB_SOURCES"] = {sources!r}
os.environ["CB_WIKI_ARTICLES"] = {str(wiki_articles)!r}
os.environ["CB_SMOKE"] = {"1" if smoke else "0"!r}

def _get_secret(*names):
    for n in names:
        v = os.environ.get(n)
        if v: return v
    try:
        from kaggle_secrets import UserSecretsClient
        client = UserSecretsClient()
        for n in names:
            try:
                v = client.get_secret(n)
                if v: return v
            except Exception:
                continue
    except ImportError:
        pass
    return None

tok = _get_secret("GITHUB_TOKEN", "GH_TOKEN", "github_token", "GITHUB_PAT")
if tok:
    os.environ["GITHUB_TOKEN"] = tok
    print("GitHub token loaded from Kaggle Secrets.", flush=True)

boot = Path("/tmp/cb_bootstrap")
if boot.exists():
    shutil.rmtree(boot)
url = f"https://x-access-token:{{tok}}@github.com/{REPO}.git" if tok else "https://github.com/{REPO}.git"
subprocess.run(["git", "clone", "--depth", "1", "--branch", {BRANCH!r}, url, str(boot)], check=True)
subprocess.run(["git", "-C", str(boot), "remote", "set-url", "origin", "https://github.com/{REPO}.git"], check=True)
subprocess.run([sys.executable, str(boot / "training/auto_train_kaggle.py")], check=True)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-seconds", type=int, default=14400, help="Nightly GPU training budget (default 14400 = 4h)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--merges", type=int, default=16124)
    parser.add_argument("--sources", default="wikipedia,rust,go,python,js,typescript,git")
    parser.add_argument("--wiki-articles", type=int, default=120)
    parser.add_argument("--accelerator", default="NvidiaTeslaT4")
    parser.add_argument("--queue-timeout", type=int, default=5400, help="Max seconds to wait while Kaggle GPU is queued (default 5400 = 90m)")
    parser.add_argument("--fire-and-forget", action="store_true", help="Push kernel and exit immediately (requires KAGGLE_API_TOKEN inside Kaggle Secrets for dataset sync)")
    parser.add_argument("--smoke", action="store_true", help="Quick 2-minute end-to-end smoke test")
    args = parser.parse_args()

    max_seconds = 120 if args.smoke else max(60, min(args.max_seconds, 40800))
    queue_timeout = max(60, args.queue_timeout)
    # Kaggle hard limit for a single session is 12 hours (43,200 seconds).
    kaggle_timeout = min(max_seconds + 1800, 43200)

    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        already_active = False
        if not args.smoke:
            try:
                existing_status = cli("kernels", "status", KERNEL).strip().lower()
                if "queued" in existing_status or "running" in existing_status:
                    already_active = True
                    print(f"Existing kernel is already active ({existing_status}); skipping duplicate push.", flush=True)
            except RuntimeError as error:
                print(f"Pre-push status check skipped: {error}", flush=True)

        if not already_active:
            kernel_dir = work / "kernel"
            kernel_dir.mkdir()
            code = build_bootstrap(max_seconds, args.batch_size, args.merges, args.sources, args.wiki_articles, args.smoke)
            (kernel_dir / "train.py").write_text(code, encoding="utf-8")

            has_checkpoint = False if args.smoke else dataset_exists(CHECKPOINT)
            metadata = {
                "id": KERNEL,
                "title": "Compress Bridge Sprout Auto Train",
                "code_file": "train.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": True,
                "enable_internet": True,
                "dataset_sources": [CHECKPOINT] if has_checkpoint else [],
            }
            (kernel_dir / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            print(f"Pushing {KERNEL} (timeout={kaggle_timeout}s, resume_dataset={has_checkpoint})...", flush=True)
            print(cli("kernels", "push", "-p", str(kernel_dir), "--accelerator", args.accelerator, "--timeout", str(kaggle_timeout)))
        elif args.fire_and_forget:
            print("Kernel already queued/running; exiting without pushing a duplicate.", flush=True)
            return

        if args.fire_and_forget or args.smoke:
            print("Kernel submitted; returning immediately.", flush=True)
            return

        deadline = time.monotonic() + kaggle_timeout + queue_timeout
        queued_since = None
        consecutive_errors = 0
        while time.monotonic() < deadline:
            try:
                status = cli("kernels", "status", KERNEL).strip().lower()
                consecutive_errors = 0
            except RuntimeError as error:
                consecutive_errors += 1
                print(f"Transient status poll error ({consecutive_errors}/5): {error}", flush=True)
                if consecutive_errors >= 5:
                    raise
                time.sleep(60)
                continue
            print(status, flush=True)
            if "complete" in status:
                break
            if "error" in status or "fail" in status or "cancel" in status:
                raise RuntimeError(f"Kaggle run failed: {status}")
            if "queued" in status:
                if queued_since is None:
                    queued_since = time.monotonic()
                elif time.monotonic() - queued_since > queue_timeout:
                    print(
                        f"Kaggle GPU remained queued for >{queue_timeout // 60} min; "
                        f"exiting with code {QUEUE_TIMEOUT_EXIT} (kernel stays queued — do not duplicate-push).",
                        file=sys.stderr,
                        flush=True,
                    )
                    sys.exit(QUEUE_TIMEOUT_EXIT)
            else:
                queued_since = None
            time.sleep(120)
        else:
            raise TimeoutError("Kaggle training did not finish before the launcher deadline")

        outputs = work / "outputs"
        outputs.mkdir()
        cli("kernels", "output", KERNEL, "-p", str(outputs))

        checkpoint_dir = work / "checkpoint"
        checkpoint_dir.mkdir()
        for name in REQUIRED_FILES:
            matches = list(outputs.rglob(name))
            if not matches:
                raise RuntimeError(f"Kaggle output missing required file: {name}")
            shutil.copyfile(matches[0], checkpoint_dir / name)
        for name in OPTIONAL_FILES:
            matches = list(outputs.rglob(name))
            if matches:
                shutil.copyfile(matches[0], checkpoint_dir / name)

        meta = {
            "id": CHECKPOINT,
            "title": "Compress Bridge v4 checkpoints",
            "licenses": [{"name": "other"}],
            "description": "Private resumable Compress Bridge v4 (Pre-Norm + RoPE + SwiGLU + tied) training checkpoints.",
        }
        (checkpoint_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if dataset_exists(CHECKPOINT):
            print(cli("datasets", "version", "-p", str(checkpoint_dir), "-m", "Nightly auto-train checkpoint"))
        else:
            print(cli("datasets", "create", "-p", str(checkpoint_dir)))
        print(f"Synced checkpoint dataset {CHECKPOINT}", flush=True)


if __name__ == "__main__":
    main()
