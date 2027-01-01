#!/usr/bin/env bash
# Single-file daytime Google Colab trainer for Compress Bridge v4.
#
# Never hardcode secrets in this file! Pass them from Colab Secrets:
#   KAGGLE_API_TOKEN (required)  - or KAGGLE_USERNAME + KAGGLE_KEY
#   GITHUB_TOKEN     (optional)  - higher GitHub API limit + push training-results branch
#
# Optional env overrides:
#   CB_MAX_SECONDS=12600   (default 3.5 hr for Colab free tier; e.g. 14400 = 4 hr)
#   CB_INSPECT_ONLY=1      (download + inspect/test last night's run without training)
#   CB_SYNC_DATASET=1      (1 = upload updated checkpoint back to Kaggle)
#   CB_PUSH_RESULTS=1      (1 = push reports to training-results if GITHUB_TOKEN is set)
#   CB_BRANCH=main
#   CB_REPO=jaypal1046/compress_bridge
#   CB_CHECKPOINT_DATASET=jaypal1046/compress-bridge-v4-checkpoints
#
# Usage in a single Google Colab cell (with GPU runtime enabled):
#   import os, subprocess
#   from google.colab import userdata
#   for k in ("KAGGLE_API_TOKEN", "GITHUB_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
#       try:
#           v = userdata.get(k)
#           if v: os.environ[k] = v
#       except Exception:
#           pass
#   os.environ["CB_MAX_SECONDS"] = "12600"  # 3.5 hr (change to "14400" for 4 hr)
#   !curl -fsSL https://raw.githubusercontent.com/jaypal1046/compress_bridge/main/training/run_colab_day_training.sh -o /tmp/run_colab.sh && bash /tmp/run_colab.sh
#
# To ONLY inspect last night's training without running GPU training:
#   os.environ["CB_INSPECT_ONLY"] = "1"

set -euo pipefail

REPO_SLUG="${CB_REPO:-jaypal1046/compress_bridge}"
BRANCH="${CB_BRANCH:-main}"
CHECKPOINT_DATASET="${CB_CHECKPOINT_DATASET:-jaypal1046/compress-bridge-sprout-checkpoints}"
DATASET_TAIL="${CHECKPOINT_DATASET##*/}"
MAX_SECONDS="${CB_MAX_SECONDS:-12600}"
INSPECT_ONLY="${CB_INSPECT_ONLY:-0}"
SYNC_DATASET="${CB_SYNC_DATASET:-1}"
PUSH_RESULTS="${CB_PUSH_RESULTS:-1}"

INPUT_ROOT="${CB_INPUT:-/content/cb_input}"
INPUT_DIR="${INPUT_ROOT}/${DATASET_TAIL}"
OUTPUT_DIR="${CB_OUTPUT:-/content/cb_output}"
WORK_DIR="${CB_WORK:-/content/cb_work}"
REPO_DIR="/content/cb_repo"

echo "=== Compress Bridge v4 — Colab Daytime Runner ==="
echo "Repo: ${REPO_SLUG} (${BRANCH})"
echo "Checkpoint dataset: ${CHECKPOINT_DATASET}"
echo "Max seconds: ${MAX_SECONDS} ($((MAX_SECONDS / 60)) min) | Inspect only: ${INSPECT_ONLY}"

# 1. Verify required secrets are present in environment (never printed).
if [[ -z "${KAGGLE_API_TOKEN:-}" ]] && [[ -z "${KAGGLE_USERNAME:-}" || -z "${KAGGLE_KEY:-}" ]]; then
  echo "ERROR: Missing Kaggle credentials. Add KAGGLE_API_TOKEN (or KAGGLE_USERNAME + KAGGLE_KEY) in Colab Secrets." >&2
  exit 1
fi
echo "[secrets] Kaggle credentials loaded."
if [[ -n "${GITHUB_TOKEN:-}" ]]; then
  echo "[secrets] GITHUB_TOKEN loaded (higher API rate limit + results branch push enabled)."
else
  echo "[secrets] No GITHUB_TOKEN set (public clone will be used; results push skipped)."
fi
if [[ -n "${HF_TOKEN:-}" || -n "${HUGGINGFACE_HUB_TOKEN:-}" ]]; then
  echo "[secrets] HF_TOKEN loaded (authenticated HuggingFace downloads enabled)."
else
  echo "[secrets] No HF_TOKEN set (unauthenticated HF downloads; add HF_TOKEN in Colab Secrets for faster limits)."
fi

# 2. Check GPU (skipped in inspect-only mode).
if [[ "${INSPECT_ONLY}" != "1" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  else
    echo "WARNING: No GPU detected! Switch Colab runtime to GPU (Runtime -> Change runtime type -> T4/L4/A100)." >&2
  fi
fi

# 3. Install minimal Python dependencies.
python3 -m pip install -q --disable-pip-version-check kaggle datasets

# 4. Download latest checkpoint dataset from Kaggle into /kaggle/input/<slug>
#    so training/auto_train_kaggle.py resumes from it automatically.
echo ""
echo "=== Step 1/3: Downloading latest checkpoint from Kaggle ==="
rm -rf "${INPUT_DIR}"
mkdir -p "${INPUT_DIR}" "${OUTPUT_DIR}" "${WORK_DIR}"
if [[ "${CB_ALLOW_FRESH_START:-0}" == "1" ]]; then
  kaggle datasets download -d "${CHECKPOINT_DATASET}" -p "${INPUT_DIR}" --unzip --force || echo "[fresh start] Dataset ${CHECKPOINT_DATASET} not found yet — starting brand-new model!"
else
  kaggle datasets download -d "${CHECKPOINT_DATASET}" -p "${INPUT_DIR}" --unzip --force
fi
echo "Downloaded files in ${INPUT_DIR}:"
ls -lh "${INPUT_DIR}"

# 4b. Safety guard: refuse to start from Step 0 on Colab if existing checkpoint files are missing.
if [[ "${CB_ALLOW_FRESH_START:-0}" != "1" ]]; then
  for req in last.pt weights.bin tokenizer.bin; do
    if [[ ! -s "${INPUT_DIR}/${req}" ]]; then
      echo "ERROR: Required checkpoint file missing after Kaggle download: ${INPUT_DIR}/${req}" >&2
      echo "Aborting so we NEVER accidentally start from Step 0 and overwrite your Kaggle dataset." >&2
      echo "(Set CB_ALLOW_FRESH_START=1 only if you intentionally want a brand-new model.)" >&2
      exit 1
    fi
  done
fi

# 5. Inspect & validate last night's training before starting daytime training.
echo ""
echo "=== Step 2/3: Inspecting last night's training state ==="
python3 - <<'PY' "${INPUT_DIR}"
import json, struct, sys
from pathlib import Path

d = Path(sys.argv[1])
weights = d / "weights.bin"
if weights.is_file():
    with weights.open("rb") as f:
        hdr = struct.unpack("<7i", f.read(28))
    print(f"weights.bin header: arch=v{abs(hdr[0])}, vocab={hdr[1]}, d={hdr[2]}, layers={hdr[3]}, heads={hdr[4]}, ff={hdr[5]}, ctx={hdr[6]}")
else:
    print("WARNING: weights.bin not found!")

summary_p = d / "run_summary.json"
if summary_p.is_file():
    s = json.loads(summary_p.read_text(encoding="utf-8"))
    print(f"Updated (UTC): {s.get('updated_utc')}")
    print(f"Step: {s.get('step'):,} | Tokens seen: {s.get('total_tokens_seen'):,} | Total train hr: {s.get('total_train_seconds', 0)/3600:.2f}")
    latest = s.get("latest_val_loss")
    best = s.get("best_val_loss")
    print(f"Latest val loss: {latest:.4f} | Best val loss: {best:.4f}")
    if latest is not None and best is not None and latest > best + 0.02:
        print("NOTE: latest_val_loss is higher than best_val_loss (possible overfitting in last.pt).")
        print("      Check if you want CB_RESTORE_BEST=1 or re-sync a better checkpoint before long training.")

state_p = d / "curriculum_state.json"
if state_p.is_file():
    st = json.loads(state_p.read_text(encoding="utf-8"))
    print(f"Loop tick: #{st.get('tick')} | Stage index: {st.get('current_stage_index')} | Stage hr: {st.get('stage_hours')} | Rollback next: {st.get('rollback_next')}")

offsets_p = d / "stream_offsets.json"
if offsets_p.is_file():
    print("Stream offsets:", offsets_p.read_text(encoding="utf-8").strip())

status_p = d / "TRAINING_STATUS.md"
if status_p.is_file():
    print("\n--- Latest TRAINING_STATUS.md (top 30 lines) ---")
    for line in status_p.read_text(encoding="utf-8").splitlines()[:30]:
        print(line)
PY

if [[ "${INSPECT_ONLY}" == "1" ]]; then
  echo ""
  echo "Inspect-only mode enabled (CB_INSPECT_ONLY=1). Stopping before training."
  exit 0
fi

# 6. Clone repo and run the exact same training + Kaggle dataset sync pipeline.
echo ""
echo "=== Step 3/3: Cloning repo and running daytime training ==="
rm -rf "${REPO_DIR}"
if [[ -n "${GITHUB_TOKEN:-}" ]]; then
  git clone --depth 1 --branch "${BRANCH}" "https://x-access-token:${GITHUB_TOKEN}@github.com/${REPO_SLUG}.git" "${REPO_DIR}"
else
  git clone --depth 1 --branch "${BRANCH}" "https://github.com/${REPO_SLUG}.git" "${REPO_DIR}"
fi
git -C "${REPO_DIR}" remote set-url origin "https://github.com/${REPO_SLUG}.git"

export CB_REPO="${REPO_SLUG}"
export CB_BRANCH="${BRANCH}"
export CB_CHECKPOINT_DATASET="${CHECKPOINT_DATASET}"
export CB_MAX_SECONDS="${MAX_SECONDS}"
export CB_INPUT="${INPUT_ROOT}"
export CB_OUTPUT="${OUTPUT_DIR}"
export CB_WORK="${WORK_DIR}"
export CB_SYNC_DATASET="${SYNC_DATASET}"
export CB_PUSH_RESULTS="${PUSH_RESULTS}"

python3 "${REPO_DIR}/training/auto_train_kaggle.py"

echo ""
echo "=== Cleaning up temporary directories ==="
rm -rf "${WORK_DIR}" "${REPO_DIR}"
echo "Done! Updated checkpoint synced to ${CHECKPOINT_DATASET} (if CB_SYNC_DATASET=1)."
