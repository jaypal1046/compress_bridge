"""Local test suite for Compress Bridge v3 (online training, local testing).

Usage:
  python training/test_local.py                       # run all local checks
  python training/test_local.py --model models/latest-v3  # also test a pulled Kaggle model
"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD_DIR = ROOT / "build" / "dev"
EXE = ".exe" if os.name == "nt" else ""


def step(title, fn):
    print(f"\n=== {title} ===", flush=True)
    fn()
    print(f"[PASS] {title}", flush=True)


def run(*cmd):
    subprocess.run(list(map(str, cmd)), cwd=ROOT, check=True)


def check_ctest():
    run("ctest", "--test-dir", BUILD_DIR, "--output-on-failure")


def check_corpus_tests():
    run(sys.executable, "-m", "unittest", "discover", "-s", "training", "-p", "test_corpus.py", "-v")


def check_learning_loop():
    sys.path.insert(0, str(ROOT / "training"))
    import learning_loop as ll
    s = ll.default_state()
    r1 = ll.advance_after_tick(s, 4 * 3600, 3.5, 1000)
    assert not r1["advanced"] and s["best_val_loss"] == 3.5 and not s["rollback_next"]
    r2 = ll.advance_after_tick(s, 4 * 3600, 4.2, 2000)
    assert r2["rollback"] and s["rollback_next"] and s["lr_scale"] == 0.5 and s["current_stage_index"] == 0
    r3 = ll.advance_after_tick(s, 4 * 3600, 3.0, 3000)
    assert not r3["rollback"] and not s["rollback_next"] and r3["advanced"] and s["current_stage_index"] == 1
    print(f"Gate & rollback logic OK: {r2['reason']} -> {r3['next_stage']['id']}")


def check_parity_and_presets(model_dir: Path | None):
    probe = BUILD_DIR / f"checkpoint_probe{EXE}"
    cpp_ckpt = BUILD_DIR / "test_model.bin"
    if not probe.is_file() or not cpp_ckpt.is_file():
        raise FileNotFoundError("Build build/dev first (missing checkpoint_probe or test_model.bin)")
    sys.path.insert(0, str(ROOT / "training"))
    import train_gpu as tg
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        import shutil
        src_ckpt = (model_dir / "weights.bin") if (model_dir and (model_dir / "weights.bin").is_file()) else None
        target_ckpt = tmp_path / "target_py.bin"
        if src_ckpt is not None:
            shutil.copyfile(src_ckpt, target_ckpt)
        else:
            m = tg.CompressBridge((64, *tg.MODEL_PRESETS["tiny"]))
            m.export_cpp(target_ckpt)
        run(sys.executable, "training/test_parity.py",
            "--probe", probe,
            "--cpp-checkpoint", cpp_ckpt,
            "--gpu-checkpoint", target_ckpt)
        # Also verify medium preset exports and loads cleanly in C++ probe
        med = tg.CompressBridge((300, *tg.MODEL_PRESETS["medium"]))
        med_path = tmp_path / "medium_py.bin"
        med.export_cpp(med_path)
        out = subprocess.check_output([str(probe), str(med_path), "2", "5", "7"], text=True)
        assert len(out.strip().splitlines()) == 3, "Unexpected medium probe output"
        print(f"Medium preset C++ load OK ({sum(p.numel() for p in med.parameters()):,} params)")


def check_model_chat(model_dir: Path):
    weights = model_dir / "weights.bin"
    tok = model_dir / "tokenizer.bin"
    brain = BUILD_DIR / f"interactive_brain{EXE}"
    if not weights.is_file() or not tok.is_file():
        print(f"[SKIP] No pulled model at {model_dir} yet (run: python training/pull_latest_model.py)")
        return
    p = subprocess.run(
        [str(brain), "--state", str(model_dir), "--auto-config"],
        input="Python is a programming language\nexit\n",
        text=True,
        capture_output=True,
        cwd=ROOT,
        check=True,
    )
    print(f"Local chat smoke OK on {model_dir}:")
    print(p.stdout.strip())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=ROOT / "models" / "latest-v3",
                   help="Pulled Kaggle model dir to test (default: models/latest-v3)")
    args = p.parse_args(argv)

    step("C++ build & CTest", check_ctest)
    step("Corpus unit tests", check_corpus_tests)
    step("Flutter-style Event Loop gates & rollback", check_learning_loop)
    step("PyTorch <-> C++ parity & scaling presets", lambda: check_parity_and_presets(args.model))
    step("Local interactive_brain.exe inference smoke", lambda: check_model_chat(args.model))
    print("\nALL LOCAL TESTS PASSED!")


if __name__ == "__main__":
    main()
