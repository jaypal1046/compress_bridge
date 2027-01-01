"""Direct-from-GitHub Kaggle GPU auto-trainer for Compress Bridge v3.

Runs inside a Kaggle notebook (scheduled nightly or triggered by GitHub Actions):
1. Reads GitHub token (and optional Kaggle API token) from Kaggle Secrets.
2. Clones/pulls https://github.com/jaypal1046/compress_bridge directly inside Kaggle.
3. Fetches fresh internet corpus (Wikipedia + Rust/Go/Python/JS/TS/Git docs).
4. Reuses frozen tokenizer.bin + validation.txt + last.pt from /kaggle/input (if present).
5. Builds prepare_training (C++17) and runs GPU training for a bounded nightly time budget
   (default 14,400s = 4 hr/night -> 28 hr/week, safely under Kaggle's 30 hr/week GPU quota).
6. Saves checkpoints to /kaggle/working/compress_bridge_v3.
7. Optional: if Kaggle API creds are in Kaggle Secrets, updates the private checkpoint dataset.
8. Optional: if GitHub token is in Kaggle Secrets, pushes tiny TRAINING_STATUS.md +
   run_summary.json + metrics.json + dataset_manifest.json to the `training-results` branch
   so you can check progress anytime right from GitHub (binary weights stay out of Git).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_SLUG = os.environ.get("CB_REPO", "jaypal1046/compress_bridge")
BRANCH = os.environ.get("CB_BRANCH", "main")
RESULTS_BRANCH = os.environ.get("CB_RESULTS_BRANCH", "sprout-training-results")
CHECKPOINT_DATASET = os.environ.get("CB_CHECKPOINT_DATASET", "jaypal1046/compress-bridge-sprout-checkpoints")

# 4 hr/night (2 x 2 hr sessions) = 28 hr/week, safely under Kaggle's 30 hr/week GPU quota.
MAX_SECONDS = int(os.environ.get("CB_MAX_SECONDS", "14400"))
BATCH_SIZE = int(os.environ.get("CB_BATCH_SIZE", "4"))
MERGES = int(os.environ.get("CB_MERGES", "16124"))  # 4 special + 256 bytes + 16124 merges = 16,384 vocab
MODEL_ARCH = os.environ.get("CB_ARCH", "v4")
MODEL_SIZE = os.environ.get("CB_MODEL_SIZE", "sprout")
LR = os.environ.get("CB_LR", "3e-4")
SOURCES = os.environ.get("CB_SOURCES", "wikipedia,rust,go,python,js,typescript,git")
WIKI_ARTICLES = int(os.environ.get("CB_WIKI_ARTICLES", "120"))
MAX_CHUNKS = int(os.environ.get("CB_MAX_CHUNKS_PER_SOURCE", "2000"))
TINYSTORIES = int(os.environ.get("CB_INCLUDE_TINYSTORIES", "0"))
INCLUDE_MATH = int(os.environ.get("CB_INCLUDE_MATH", "10000"))
INCLUDE_COSMOPEDIA = int(os.environ.get("CB_INCLUDE_COSMOPEDIA", "12000"))
INCLUDE_WIKI_HF = int(os.environ.get("CB_INCLUDE_WIKI_HF", "6000"))
USE_CURRICULUM = os.environ.get("CB_USE_CURRICULUM", "1") == "1"
PUSH_RESULTS = os.environ.get("CB_PUSH_RESULTS", "1") == "1"
SYNC_DATASET = os.environ.get("CB_SYNC_DATASET", "1") == "1"
RESTORE_BEST = os.environ.get("CB_RESTORE_BEST", "0") == "1"
SMOKE = os.environ.get("CB_SMOKE", "0") == "1"


def get_secret(*names):
    for name in names:
        val = os.environ.get(name)
        if val:
            return val
    try:
        from kaggle_secrets import UserSecretsClient
        client = UserSecretsClient()
        for name in names:
            try:
                val = client.get_secret(name)
                if val:
                    return val
            except Exception:
                continue
    except ImportError:
        pass
    return None


def run(*cmd, cwd=None, env=None, check=True, timeout=None):
    printable = " ".join(str(c) for c in cmd)
    # Never print tokens in logs.
    for secret_env in ("GITHUB_TOKEN", "KAGGLE_API_TOKEN", "KAGGLE_KEY", "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        s = os.environ.get(secret_env)
        if s:
            printable = printable.replace(s, "***")
    print(f"$ {printable}", flush=True)
    return subprocess.run(list(map(str, cmd)), cwd=cwd, env=env, check=check, timeout=timeout)


def clone_repo(dest: Path, gh_token: str | None):
    if dest.exists():
        shutil.rmtree(dest)
    url = f"https://github.com/{REPO_SLUG}.git"
    if gh_token:
        auth_url = f"https://x-access-token:{gh_token}@github.com/{REPO_SLUG}.git"
    else:
        auth_url = url
    run("git", "clone", "--depth", "1", "--branch", BRANCH, auth_url, dest)
    # Strip token from remote config immediately so it never lingers on disk.
    run("git", "-C", dest, "remote", "set-url", "origin", url)
    commit = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD"], text=True).strip()
    print(f"Repo ready at commit {commit}", flush=True)
    return commit


def find_prior_file(filename: str) -> Path | None:
    root = Path(os.environ.get("CB_INPUT", "/kaggle/input"))
    if not root.exists():
        return None
    matches = sorted(root.rglob(filename))
    if not matches:
        return None
    slug_tail = CHECKPOINT_DATASET.split("/")[-1]
    preferred = [m for m in matches if slug_tail in str(m)]
    return preferred[0] if preferred else matches[0]


def push_results_to_github(output: Path, gh_token: str, commit_sha: str):
    """Push ONLY lightweight text/JSON reports to the training-results branch (no .pt/.bin)."""
    files = ["TRAINING_STATUS.md", "run_summary.json", "metrics.json", "dataset_manifest.json", "curriculum_state.json", "source_revision.txt"]
    available = [f for f in files if (output / f).is_file()]
    if not available:
        return
    with tempfile.TemporaryDirectory() as tmp:
        wt = Path(tmp) / "results"
        auth_url = f"https://x-access-token:{gh_token}@github.com/{REPO_SLUG}.git"
        res = subprocess.run(["git", "clone", "--depth", "1", "--branch", RESULTS_BRANCH, auth_url, str(wt)], capture_output=True, text=True)
        if res.returncode != 0:
            # First run: create orphan results branch cleanly.
            wt.mkdir(parents=True, exist_ok=True)
            run("git", "-C", wt, "init")
            run("git", "-C", wt, "checkout", "-b", RESULTS_BRANCH)
            run("git", "-C", wt, "remote", "add", "origin", auth_url)
        for name in available:
            shutil.copyfile(output / name, wt / name)
        run("git", "-C", wt, "config", "user.name", "compress-bridge-trainer")
        run("git", "-C", wt, "config", "user.email", "trainer@users.noreply.github.com")
        run("git", "-C", wt, "add", *available)
        diff = subprocess.run(["git", "-C", str(wt), "diff", "--cached", "--quiet"])
        if diff.returncode == 0:
            print("No new result changes to push.", flush=True)
            return
        run("git", "-C", wt, "commit", "-m", f"Update training results (source {commit_sha[:7]})")
        run("git", "-C", wt, "push", "-u", "origin", RESULTS_BRANCH)
        print(f"Pushed results to GitHub branch '{RESULTS_BRANCH}'", flush=True)


def verify_checkpoint_before_upload(output: Path) -> tuple[bool, str]:
    """Pre-upload safety check: ensure checkpoint bundle is complete and uncorrupted."""
    import struct
    required = ["last.pt", "weights.bin", "tokenizer.bin", "validation.txt", "metrics.json", "TRAINING_STATUS.md"]
    for name in required:
        p = output / name
        if not p.is_file() or p.stat().st_size == 0:
            return False, f"missing or empty required file: {name}"

    if not SMOKE and (output / "last.pt").stat().st_size < 1_000_000:
        return False, f"last.pt looks truncated ({(output / 'last.pt').stat().st_size:,} bytes)"

    # Verify binary headers for weights.bin (-3/-4) and tokenizer.bin (-2).
    with (output / "weights.bin").open("rb") as f:
        hdr = f.read(28)
    if len(hdr) != 28 or struct.unpack("<i", hdr[:4])[0] not in (-3, -4):
        return False, "weights.bin has invalid or truncated header"
    with (output / "tokenizer.bin").open("rb") as f:
        thdr = f.read(4)
    if len(thdr) != 4 or struct.unpack("<i", thdr)[0] != -2:
        return False, "tokenizer.bin has invalid or truncated header"

    # Verify JSON metadata files parse cleanly.
    for jname in ("metrics.json", "run_summary.json", "curriculum_state.json", "dataset_manifest.json", "stream_offsets.json"):
        jp = output / jname
        if jp.is_file():
            try:
                json.loads(jp.read_text(encoding="utf-8"))
            except Exception as exc:
                return False, f"invalid JSON in {jname}: {exc}"

    total_files = sum(1 for f in output.iterdir() if f.is_file() and f.name != "dataset-metadata.json")
    total_mb = sum(f.stat().st_size for f in output.iterdir() if f.is_file() and f.name != "dataset-metadata.json") / (1024 * 1024)
    step_info = ""
    summary_p = output / "run_summary.json"
    if summary_p.is_file():
        s = json.loads(summary_p.read_text(encoding="utf-8"))
        step_info = f" | step={s.get('step')}, val={s.get('latest_val_loss')}, best={s.get('best_val_loss')}"
    return True, f"{total_files} files, {total_mb:.2f} MB{step_info}"


def sync_checkpoint_dataset(output: Path):
    """If Kaggle credentials are stored in Kaggle Secrets, version the private checkpoint dataset."""
    kaggle_token = get_secret("KAGGLE_API_TOKEN")
    kaggle_user = get_secret("KAGGLE_USERNAME")
    kaggle_key = get_secret("KAGGLE_KEY")
    if not (kaggle_token or (kaggle_user and kaggle_key)):
        print("No Kaggle API secret attached; skipping self-upload of checkpoint dataset.", flush=True)
        return
    ok, msg = verify_checkpoint_before_upload(output)
    if not ok:
        print(f"[pre-upload check] FAILED — skipping Kaggle dataset upload: {msg}", flush=True)
        return
    print(f"[pre-upload check] PASSED ({msg})", flush=True)
    env = os.environ.copy()
    if kaggle_token:
        env["KAGGLE_API_TOKEN"] = kaggle_token
    if kaggle_user and kaggle_key:
        env["KAGGLE_USERNAME"] = kaggle_user
        env["KAGGLE_KEY"] = kaggle_key

    # Anti-overwrite guard: refuse to overwrite a higher-step remote checkpoint with a fresh/lower-step run.
    if os.environ.get("CB_ALLOW_STEP_REGRESSION", "0") != "1":
        local_summary = output / "run_summary.json"
        if local_summary.is_file():
            local_step = int(json.loads(local_summary.read_text(encoding="utf-8")).get("step", 0))
            with tempfile.TemporaryDirectory() as check_tmp:
                dl = subprocess.run(
                    ["kaggle", "datasets", "download", CHECKPOINT_DATASET, "-f", "run_summary.json", "-p", check_tmp, "--force"],
                    env=env, capture_output=True, text=True,
                )
                rs_path = Path(check_tmp) / "run_summary.json"
                if dl.returncode == 0 and rs_path.is_file():
                    remote_step = int(json.loads(rs_path.read_text(encoding="utf-8")).get("step", 0))
                    if local_step < remote_step:
                        raise RuntimeError(
                            f"[anti-overwrite guard] Refusing to upload step {local_step:,} over higher remote step {remote_step:,} "
                            f"in {CHECKPOINT_DATASET}! (Set CB_ALLOW_STEP_REGRESSION=1 only if intentional.)"
                        )
    required = ["last.pt", "weights.bin", "tokenizer.bin", "validation.txt", "metrics.json", "TRAINING_STATUS.md"]
    present = [f for f in required if (output / f).is_file()]
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "ckpt"
        stage.mkdir()
        for name in present:
            shutil.copyfile(output / name, stage / name)
        for extra in ("last_weights.bin", "pretrain_weights.bin", "run_summary.json", "dataset_manifest.json", "curriculum_state.json", "seen_hashes.txt", "stream_offsets.json", "source_revision.txt"):
            if (output / extra).is_file():
                shutil.copyfile(output / extra, stage / extra)
        meta = {
            "id": CHECKPOINT_DATASET,
            "title": "Compress Bridge Sprout Checkpoints",
            "licenses": [{"name": "other"}],
            "description": "Private resumable Compress Bridge v4 (Pre-Norm + RoPE + SwiGLU + tied) training checkpoints.",
        }
        (stage / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        # Always try `datasets version` first (avoids false exists=False with Kaggle CLI 2.x Warnings/403).
        # Only fall back to `datasets create` if the dataset genuinely does not exist yet.
        ver_cmd = ["kaggle", "datasets", "version", "-p", str(stage), "-m", "Auto-train checkpoint"]
        print(f"$ {' '.join(ver_cmd)}", flush=True)
        res = subprocess.run(ver_cmd, env=env, text=True, capture_output=True)
        combined = (res.stdout or "") + (res.stderr or "")
        print(combined.strip(), flush=True)
        missing_ds = any(k in combined.lower() for k in ("not found", "does not exist", "404"))
        if res.returncode != 0 and missing_ds:
            create_cmd = ["kaggle", "datasets", "create", "-p", str(stage)]
            print(f"$ {' '.join(create_cmd)}", flush=True)
            res = subprocess.run(create_cmd, env=env, text=True, capture_output=True)
            combined = (res.stdout or "") + (res.stderr or "")
            print(combined.strip(), flush=True)
        if res.returncode != 0 or "Dataset creation error" in combined or "Dataset version error" in combined:
            raise RuntimeError(f"Kaggle dataset sync failed: {combined.strip()}")
        print(f"Synced private checkpoint dataset: {CHECKPOINT_DATASET}", flush=True)


def safe_remove(path: Path, label: str = ""):
    if not path.exists():
        return
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    else:
        path.unlink(missing_ok=True)
    if label:
        print(f"[cleanup] deleted {label} ({path})", flush=True)


def main():
    gh_token = get_secret("GITHUB_TOKEN", "GH_TOKEN", "github_token", "GITHUB_PAT")
    if gh_token:
        os.environ["GITHUB_TOKEN"] = gh_token
        print("GitHub token loaded from environment / Kaggle Secrets.", flush=True)
    else:
        print("No GitHub token found; using public clone (rate-limited).", flush=True)

    hf_token = get_secret("HF_TOKEN", "HF_TOKEN ", "HUGGINGFACE_HUB_TOKEN", "HUGGINGFACE_TOKEN")
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
        os.environ["HUGGINGFACE_HUB_TOKEN"] = hf_token
        print("HuggingFace token loaded from environment / Kaggle Secrets.", flush=True)

    output = Path(os.environ.get("CB_OUTPUT", "/kaggle/working/compress_bridge_v3"))
    output.mkdir(parents=True, exist_ok=True)
    work_root = Path(os.environ.get("CB_WORK", "/tmp/compress_bridge_auto"))
    repo = work_root / "repo"
    data = work_root / "data"
    tokens = work_root / "tokens"
    work_root.mkdir(parents=True, exist_ok=True)

    try:
        commit = clone_repo(repo, gh_token)
        (output / "source_revision.txt").write_text(commit + "\n", encoding="utf-8")

        # Load Flutter-style learning event loop module from cloned repo.
        sys.path.insert(0, str(repo / "training"))
        import learning_loop

        # Locate prior checkpoint state (Day 2+ resumes seamlessly).
        prior_ckpt = find_prior_file("last.pt")
        prior_tok = find_prior_file("tokenizer.bin")
        prior_val = find_prior_file("validation.txt")
        prior_loop = find_prior_file("curriculum_state.json")
        prior_seen = find_prior_file("seen_hashes.txt")
        prior_offsets = find_prior_file("stream_offsets.json")
        if prior_ckpt and not prior_tok:
            raise RuntimeError("Found last.pt without tokenizer.bin — refusing to train with mismatched token IDs.")
        print(f"Prior state: ckpt={prior_ckpt}, tokenizer={prior_tok}, val={prior_val}, loop={prior_loop}, seen={prior_seen}, offsets={prior_offsets}", flush=True)

        # Pre-tick microtask: choose active event stage from the curriculum queue.
        loop_state = learning_loop.load_state(prior_loop)
        stage = learning_loop.current_stage(loop_state)
        do_rollback = bool(loop_state.get("rollback_next", False)) or RESTORE_BEST
        lr_scale = float(loop_state.get("lr_scale", 1.0))
        if USE_CURRICULUM and not SMOKE:
            run_sources = stage["sources"]
            run_wiki = stage["wiki_articles"]
            run_chunks = stage["max_chunks_per_source"]
            run_fineweb = stage.get("include_fineweb", 0)
            run_code = stage.get("include_code", 0)
            run_code_qa = stage.get("include_code_qa", 0)
            run_tinystories = stage["include_tinystories"]
            run_qa = stage.get("include_qa", 0)
            run_lr = f"{float(stage['lr']) * lr_scale:.6g}"
            run_batch = stage["batch_size"]
            print(f"[event-loop] Tick #{loop_state['tick'] + 1} -> Stage {stage['order']}: {stage['name']} ({stage['id']}) | arch={MODEL_ARCH} size={MODEL_SIZE} | lr={run_lr} (scale={lr_scale}) | rollback={do_rollback}", flush=True)
        else:
            run_sources = "wikipedia" if SMOKE else SOURCES
            run_wiki = 15 if SMOKE else WIKI_ARTICLES
            run_chunks = 50 if SMOKE else MAX_CHUNKS
            run_fineweb = 0
            run_code = 0
            run_code_qa = 0
            run_tinystories = 0 if SMOKE else TINYSTORIES
            run_qa = 0
            run_lr = LR
            run_batch = 4 if SMOKE else BATCH_SIZE

        # Day 1 only: seed the shared tokenizer.bin + frozen validation.txt across ALL sources,
        # then immediately delete seed files to keep RAM & disk spotless.
        if not prior_tok and not SMOKE:
            print("[microtask] Day 1: building shared v4 tokenizer & frozen validation set from all sources...", flush=True)
            seed_data = work_root / "seed_data"
            seed_tokens = work_root / "seed_tokens"
            run(
                sys.executable, repo / "training/fetch_internet_corpus.py",
                "--output", seed_data,
                "--sources", learning_loop.TOKENIZER_SEED_SOURCES,
                "--wiki-articles", "100",
                "--max-chunks-per-source", "500",
                "--include-fineweb", "1500",
                "--include-code", "800",
                "--include-code-qa", "800",
                timeout=600,
            )
            prep_bin = work_root / "prepare_training"
            run("g++", "-O3", "-std=c++17", "-I", repo / "include",
                repo / "training/prepare_training.cpp", repo / "src/bpe_tokenizer.cpp",
                "-o", prep_bin)
            # Fast indexed C++ BPE trains 8,192 vocab (7,932 merges) on 2,000 texts in just seconds!
            run(prep_bin, seed_data / "train.txt", seed_tokens, str(MERGES), seed_data / "validation.txt", "2000", timeout=600)
            shutil.copyfile(seed_tokens / "tokenizer.bin", output / "tokenizer.bin")
            shutil.copyfile(seed_data / "validation.txt", output / "validation.txt")
            prior_tok = output / "tokenizer.bin"
            prior_val = output / "validation.txt"
            safe_remove(seed_data, "seed raw data")
            safe_remove(seed_tokens, "seed token cache")

        # 1-3. Multi-round fetch -> tokenize -> train loop so T4 x2 DDP fills the full MAX_SECONDS budget
        # (each ~29M-token chunk runs <=3 epochs in ~13 min, then is deleted and replaced with fresh streamed data).
        import torch
        gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        device = "cuda" if gpu_count >= 1 else "cpu"
        if device == "cuda":
            names = [torch.cuda.get_device_name(i) for i in range(gpu_count)]
            print(f"GPUs detected ({gpu_count}): {', '.join(names)}", flush=True)
        elif not SMOKE:
            raise RuntimeError("No GPU attached! Enable GPU accelerator (T4 x2) in Kaggle Notebook settings.")

        use_ddp = (gpu_count >= 2) and (not SMOKE)
        target_eff_batch = run_batch * 4  # keep effective batch=64 when run_batch=16
        if use_ddp:
            # torchrun launches 1 process per GPU; use larger per-GPU batch with grad_accum=1 on T4 x2
            # to saturate Tensor Cores and avoid extra NCCL all-reduces per optimizer step.
            train_batch = min(64, max(run_batch, target_eff_batch // gpu_count))
            grad_accum = str(max(1, target_eff_batch // (train_batch * gpu_count)))
            base_train_cmd = [
                "torchrun", "--standalone", f"--nproc_per_node={gpu_count}",
                repo / "training/train_gpu.py",
            ]
            print(f"[ddp] Launching multi-GPU training across {gpu_count} GPUs (batch={train_batch}x{grad_accum}x{gpu_count}, eff={train_batch * int(grad_accum) * gpu_count})!", flush=True)
        elif device == "cuda" and not SMOKE:
            train_batch = min(32, max(run_batch, run_batch * 2))
            grad_accum = str(max(1, target_eff_batch // train_batch))
            base_train_cmd = [sys.executable, repo / "training/train_gpu.py"]
        else:
            train_batch = run_batch
            grad_accum = "4"
            base_train_cmd = [sys.executable, repo / "training/train_gpu.py"]

        has_hf_stream = any(v > 0 for v in (run_fineweb, run_code, run_code_qa, run_tinystories, run_qa))
        prep_bin = work_root / "prepare_training"
        session_start = time.monotonic()
        round_idx = 0
        total_rounds_done = 0

        while True:
            round_idx += 1
            remaining = 120 if SMOKE else int(MAX_SECONDS - (time.monotonic() - session_start))
            if round_idx > 1 and remaining < 300:
                print(f"[loop] Only {remaining}s remaining (<300s buffer); wrapping up cleanly after {total_rounds_done} round(s).", flush=True)
                break
            round_sources = run_sources if (round_idx == 1 or not has_hf_stream) else ""
            round_wiki = run_wiki if round_sources else 0
            round_chunks = run_chunks if round_sources else 0
            print(f"\n=== Round {round_idx}: {remaining // 60}m left in {MAX_SECONDS // 60}m budget (sources={round_sources or 'hf-stream-only'}) ===", flush=True)

            try:
                safe_remove(data)
                safe_remove(tokens)
                fetch_cmd = [
                    sys.executable, repo / "training/fetch_internet_corpus.py",
                    "--output", data,
                    "--sources", round_sources,
                    "--wiki-articles", str(round_wiki),
                    "--max-chunks-per-source", str(round_chunks),
                    "--include-fineweb", str(run_fineweb),
                    "--include-cosmopedia", str(INCLUDE_COSMOPEDIA if run_fineweb > 0 else 0),
                    "--include-wiki-hf", str(INCLUDE_WIKI_HF if run_fineweb > 0 else 0),
                    "--include-math", str(INCLUDE_MATH if run_fineweb > 0 else 0),
                    "--include-code", str(run_code),
                    "--include-code-qa", str(run_code_qa),
                    "--include-tinystories", str(run_tinystories),
                    "--include-qa", str(run_qa),
                ]
                if prior_val:
                    fetch_cmd.extend(["--reuse-validation", prior_val])
                if prior_seen:
                    fetch_cmd.extend(["--seen-file", prior_seen])
                if prior_offsets:
                    fetch_cmd.extend(["--offsets-file", prior_offsets])
                run(*fetch_cmd, timeout=1800)
                shutil.copyfile(data / "dataset_manifest.json", output / "dataset_manifest.json")
                shutil.copyfile(data / "validation.txt", output / "validation.txt")
                if (data / "seen_hashes.txt").is_file():
                    shutil.copyfile(data / "seen_hashes.txt", output / "seen_hashes.txt")
                if (data / "stream_offsets.json").is_file():
                    shutil.copyfile(data / "stream_offsets.json", output / "stream_offsets.json")

                if not prep_bin.is_file():
                    run("g++", "-O3", "-std=c++17", "-I", repo / "include",
                        repo / "training/prepare_training.cpp", repo / "src/bpe_tokenizer.cpp",
                        "-o", prep_bin)
                prep_cmd = [prep_bin]
                if prior_tok:
                    prep_cmd.extend(["--load-tokenizer", prior_tok])
                prep_cmd.extend([data / "train.txt", tokens, "64" if SMOKE else str(MERGES), data / "validation.txt", "1000"])
                run(*prep_cmd, timeout=600)
                safe_remove(data, "raw training text")

                train_remaining = 120 if SMOKE else max(60, int(MAX_SECONDS - (time.monotonic() - session_start)))
                train_cmd = list(base_train_cmd)
                train_cmd.extend([
                    "--data", tokens,
                    "--output", output,
                    "--device", device,
                    "--arch", MODEL_ARCH,
                    "--steps", "20" if SMOKE else "10000000",
                    "--batch-size", str(train_batch),
                    "--eval-interval", "10" if SMOKE else "500",
                    "--lr", run_lr,
                    "--max-seconds", str(train_remaining),
                    "--save-every-seconds", "600",
                ])
                if SMOKE:
                    train_cmd.append("--tiny")
                else:
                    train_cmd.extend(["--size", MODEL_SIZE])
                    if device == "cuda":
                        is_sft = (run_qa > 0 or run_code_qa > 0) and stage.get("id") == "stage4_qa_tuning"
                        patience = "0" if is_sft else "6"
                        train_cmd.extend(["--amp", "--grad-accum", grad_accum, "--warmup-steps", "500", "--lr-decay-steps", "200000", "--max-epochs", "3", "--patience", patience])
                if prior_ckpt:
                    train_cmd.extend(["--resume", prior_ckpt])
                    if round_idx == 1 and do_rollback:
                        train_cmd.append("--restore-best")
                is_sft = (run_qa > 0 or run_code_qa > 0) and stage.get("id") == "stage4_qa_tuning"
                if is_sft:
                    train_cmd.append("--sft-mode")
                run(*train_cmd)
                if is_sft and (output / "last_weights.bin").is_file():
                    pretrain_bak = output / "pretrain_weights.bin"
                    if not pretrain_bak.is_file() and (output / "weights.bin").is_file():
                        shutil.copyfile(output / "weights.bin", pretrain_bak)
                    shutil.copyfile(output / "last_weights.bin", output / "weights.bin")
                    print("[sft] Promoted last_weights.bin -> weights.bin (backup in pretrain_weights.bin).", flush=True)
                safe_remove(tokens, "tokenized training files")
                total_rounds_done += 1

                # Advance resume pointers so the next round streams fresh data from the latest checkpoint.
                if (output / "last.pt").is_file():
                    prior_ckpt = output / "last.pt"
                if (output / "tokenizer.bin").is_file():
                    prior_tok = output / "tokenizer.bin"
                if (output / "validation.txt").is_file():
                    prior_val = output / "validation.txt"
                if (output / "seen_hashes.txt").is_file():
                    prior_seen = output / "seen_hashes.txt"
                if (output / "stream_offsets.json").is_file():
                    prior_offsets = output / "stream_offsets.json"
            except Exception as exc:
                if total_rounds_done == 0:
                    raise
                print(f"[loop] WARNING: round {round_idx} failed ({exc}); preserving progress from {total_rounds_done} completed round(s).", flush=True)
                break

            if SMOKE or not has_hf_stream:
                break

        safe_remove(prep_bin, "prepare_training binary")
        total_wall_seconds = time.monotonic() - session_start
        print(f"[loop] Completed {total_rounds_done} round(s) in {total_wall_seconds / 60:.1f} min wall time.", flush=True)

        # Post-tick microtasks: update learning event loop state & append stage roadmap to status report.
        summary_path = output / "run_summary.json"
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            gate = learning_loop.advance_after_tick(
                loop_state,
                session_seconds=total_wall_seconds,
                val_loss=summary.get("latest_val_loss"),
                step=int(summary.get("step", 0)),
                session_best_val=summary.get("best_val_loss"),
            )
            learning_loop.save_state(loop_state, output / "curriculum_state.json")
            status_path = output / "TRAINING_STATUS.md"
            if status_path.is_file():
                md = status_path.read_text(encoding="utf-8") + learning_loop.format_markdown_section(loop_state)
                status_path.write_text(md, encoding="utf-8")
            print(f"[event-loop] Post-tick gate: {gate['reason']} | next stage: {gate['next_stage']['name']}", flush=True)

        # 4. Sync checkpoint dataset (if Kaggle API secret available) & optional GitHub results push.
        if SYNC_DATASET and not SMOKE:
            try:
                sync_checkpoint_dataset(output)
            except Exception as exc:
                print(f"WARNING: checkpoint dataset sync failed: {exc}", flush=True)
        if PUSH_RESULTS and gh_token and not SMOKE:
            try:
                push_results_to_github(output, gh_token, commit)
            except Exception as exc:
                print(f"WARNING: GitHub results push failed: {exc}", flush=True)
    finally:
        # Always wipe temp workspace + stray .tmp files so zero training data lingers.
        safe_remove(work_root, "temporary workspace")
        for leftover in output.glob("*.tmp"):
            safe_remove(leftover, "temp checkpoint")

    total_bytes = sum(p.stat().st_size for p in output.iterdir() if p.is_file())
    print(f"\n=== DONE! Artifacts in {output} ({total_bytes / (1024 * 1024):.2f} MB total) ===", flush=True)
    for p in sorted(output.iterdir()):
        print(f"  {p.name} ({p.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
