"""Pull the latest Compress Bridge v3 checkpoint from Kaggle and chat locally.

Usage:
  python training/pull_latest_model.py                 # download from private checkpoint dataset
  python training/pull_latest_model.py --chat          # download and launch interactive_brain.exe
  python training/pull_latest_model.py --from-kernel   # download from latest kernel output instead
  python training/pull_latest_model.py --status-only   # print latest local TRAINING_STATUS.md
"""
import argparse
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OWNER = os.environ.get("KAGGLE_OWNER", "jaypal1046")
DATASET = os.environ.get("CB_CHECKPOINT_DATASET", f"{OWNER}/compress-bridge-v3-checkpoints")
KERNEL = os.environ.get("KAGGLE_KERNEL", f"{OWNER}/compress-bridge-v3-auto-train")
DEFAULT_STATE = ROOT / "models" / "latest-v3"
DEFAULT_BIN = ROOT / "build" / "dev" / ("interactive_brain.exe" if os.name == "nt" else "interactive_brain")
SYNC_FILES = ("weights.bin", "tokenizer.bin", "TRAINING_STATUS.md", "run_summary.json", "curriculum_state.json", "metrics.json")


def read_weights_header(path: Path):
    with path.open("rb") as f:
        raw = f.read(28)
    if len(raw) != 28:
        raise ValueError(f"Truncated weights header: {path}")
    version, v, d, layers, heads, ff, ctx = struct.unpack("<7i", raw)
    if version not in (-3, -4):
        raise ValueError(f"Unsupported checkpoint version {version} (expected -3 or -4)")
    return {"arch": "v4" if version == -4 else "v3", "vocab": v, "d_model": d, "layers": layers, "heads": heads, "ff": ff, "context": ctx}


def pull_from_kaggle(dest: Path, from_kernel: bool):
    if not shutil.which("kaggle"):
        raise RuntimeError("Kaggle CLI not found. Install with: python -m pip install kaggle")
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        if from_kernel:
            print(f"Downloading latest kernel output from {KERNEL}...", flush=True)
            cmd = ["kaggle", "kernels", "output", KERNEL, "-p", str(stage)]
        else:
            print(f"Downloading latest checkpoint dataset from {DATASET}...", flush=True)
            cmd = ["kaggle", "datasets", "download", "-d", DATASET, "-p", str(stage), "--unzip"]
        res = subprocess.run(cmd, text=True, capture_output=True)
        if res.returncode != 0:
            raise RuntimeError((res.stdout + res.stderr).strip() or "Kaggle download failed")
        dest.mkdir(parents=True, exist_ok=True)
        copied = []
        for name in SYNC_FILES:
            matches = list(stage.rglob(name))
            if matches:
                target = dest / name
                shutil.copyfile(matches[0], target)
                copied.append(name)
        if "weights.bin" not in copied or "tokenizer.bin" not in copied:
            raise RuntimeError(f"Downloaded artifacts missing weights.bin or tokenizer.bin (found: {copied})")
        print(f"Updated {dest} with: {', '.join(copied)}", flush=True)


def print_status(state_dir: Path):
    weights = state_dir / "weights.bin"
    if weights.is_file():
        cfg = read_weights_header(weights)
        size_mb = weights.stat().st_size / (1024 * 1024)
        print(f"Model: {weights} ({size_mb:.2f} MB) | config={cfg}")
    status = state_dir / "TRAINING_STATUS.md"
    if status.is_file():
        print()
        print(status.read_text(encoding="utf-8").strip())
    else:
        print(f"No TRAINING_STATUS.md in {state_dir} yet.")


def launch_chat(state_dir: Path, binary: Path):
    if not binary.is_file():
        raise FileNotFoundError(f"C++ binary not found at {binary}. Build with: cmake --build build/dev")
    weights = state_dir / "weights.bin"
    if not weights.is_file() or not (state_dir / "tokenizer.bin").is_file():
        raise FileNotFoundError(f"Missing weights.bin or tokenizer.bin in {state_dir}")
    cfg = read_weights_header(weights)
    cmd = [str(binary), "--state", str(state_dir), "--auto-config"]
    print(f"\nLaunching local chat: {' '.join(cmd)}\n(Type a prompt, or 'exit' to quit.)\n", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=DEFAULT_STATE, help="Local directory for downloaded model files")
    p.add_argument("--binary", type=Path, default=DEFAULT_BIN, help="Path to interactive_brain executable")
    p.add_argument("--from-kernel", action="store_true", help="Download from Kaggle kernel output instead of checkpoint dataset")
    p.add_argument("--status-only", action="store_true", help="Skip download and only display local status")
    p.add_argument("--chat", action="store_true", help="Launch interactive_brain after pulling")
    args = p.parse_args(argv)

    if not args.status_only:
        pull_from_kaggle(args.dest, args.from_kernel)
    print_status(args.dest)
    if args.chat:
        launch_chat(args.dest, args.binary)


if __name__ == "__main__":
    main()
