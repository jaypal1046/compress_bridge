"""Generate training/auto_train_kaggle.ipynb (thin bootstrapper that runs directly from GitHub)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "auto_train_kaggle.ipynb"


def cell(source, kind="code"):
    item = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        item.update(execution_count=None, outputs=[])
    return item


notebook = {
    "nbformat": 4,
    "nbformat_minor": 4,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    },
    "cells": [
        cell(
            "# Compress Bridge v3 — Nightly Automated GPU Training\n\n"
            "This notebook **clones `jaypal1046/compress_bridge` directly from GitHub inside Kaggle**, "
            "fetches fresh internet training data (**Wikipedia + Rust, Go, Python, JavaScript, TypeScript, Git docs**), "
            "reuses the frozen tokenizer & validation set, resumes from the latest checkpoint, and trains on GPU "
            "for a **4 hr/night budget** (28 hr/week — safely under Kaggle's 30 hr/week GPU quota).\n\n"
            "### One-time Kaggle Setup\n"
            "1. Settings -> **Accelerator**: GPU T4 x2 (or P100)\n"
            "2. Settings -> **Internet**: On\n"
            "3. Add-ons -> **Secrets**: attach `GITHUB_TOKEN` (optional: `KAGGLE_API_TOKEN` to auto-version the private checkpoint dataset)\n"
            "4. (Optional) Add Input dataset: `jaypal1046/compress-bridge-v3-checkpoints` so Day 2+ resumes automatically\n"
            "5. Click **Schedule -> Daily** (at night) — or let GitHub Actions trigger it nightly!\n\n"
            "Check progress anytime on the `training-results` branch (`TRAINING_STATUS.md`) or in this notebook's Output tab.",
            "markdown",
        ),
        cell(
            "import os, shutil, subprocess, sys\n"
            "from pathlib import Path\n\n"
            "# Override settings here if you want (defaults = 4 hr/night = 28 hr/week safe budget)\n"
            "os.environ.setdefault('CB_REPO', 'jaypal1046/compress_bridge')\n"
            "os.environ.setdefault('CB_BRANCH', 'main')\n"
            "os.environ.setdefault('CB_MAX_SECONDS', '14400')   # 4 hours/night (use 18000 for 5h x 6 days)\n"
            "os.environ.setdefault('CB_BATCH_SIZE', '32')\n"
            "os.environ.setdefault('CB_MERGES', '1024')\n"
            "os.environ.setdefault('CB_SOURCES', 'wikipedia,rust,go,python,js,typescript,git')\n"
            "os.environ.setdefault('CB_WIKI_ARTICLES', '120')\n\n"
            "def _get_secret(*names):\n"
            "    try:\n"
            "        from kaggle_secrets import UserSecretsClient\n"
            "        c = UserSecretsClient()\n"
            "        for n in names:\n"
            "            try:\n"
            "                v = c.get_secret(n)\n"
            "                if v: return v\n"
            "            except Exception: pass\n"
            "    except ImportError: pass\n"
            "    return None\n\n"
            "tok = _get_secret('GITHUB_TOKEN', 'GH_TOKEN', 'github_token', 'GITHUB_PAT')\n"
            "if tok:\n"
            "    os.environ['GITHUB_TOKEN'] = tok\n"
            "    print('Loaded GitHub token from Kaggle Secrets.')\n"
            "else:\n"
            "    print('No GitHub secret attached; trying public GitHub clone.')\n\n"
            "boot = Path('/tmp/cb_bootstrap')\n"
            "if boot.exists(): shutil.rmtree(boot)\n"
            "url = f\"https://x-access-token:{tok}@github.com/{os.environ['CB_REPO']}.git\" if tok else f\"https://github.com/{os.environ['CB_REPO']}.git\"\n"
            "subprocess.run(['git', 'clone', '--depth', '1', '--branch', os.environ['CB_BRANCH'], url, str(boot)], check=True)\n"
            "subprocess.run(['git', '-C', str(boot), 'remote', 'set-url', 'origin', f\"https://github.com/{os.environ['CB_REPO']}.git\"], check=True)\n"
            "subprocess.run([sys.executable, str(boot / 'training/auto_train_kaggle.py')], check=True)\n",
        ),
        cell(
            "from IPython.display import Markdown, display\n"
            "from pathlib import Path\n"
            "import json\n\n"
            "OUT = Path('/kaggle/working/compress_bridge_v3')\n"
            "status_md = OUT / 'TRAINING_STATUS.md'\n"
            "if status_md.is_file():\n"
            "    display(Markdown(status_md.read_text(encoding='utf-8')))\n"
            "else:\n"
            "    print('TRAINING_STATUS.md not found.')\n"
            "manifest = OUT / 'dataset_manifest.json'\n"
            "if manifest.is_file():\n"
            "    m = json.loads(manifest.read_text())\n"
            "    print('Sources:', list(m.get('sources', {}).keys()))\n"
            "    print('Files:', m.get('files'))\n",
        ),
    ],
}

OUT.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
print(f"Wrote {OUT}")
