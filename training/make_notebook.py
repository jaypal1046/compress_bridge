"""Build the private, self-contained Kaggle pilot notebook from verified local artifacts."""
import argparse
import base64
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--data", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()

def cell(source, kind="code"):
    item = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        item.update(execution_count=None, outputs=[])
    return item

files = {name: base64.b64encode((a.data / name).read_bytes()).decode("ascii")
         for name in ("tokenizer.bin", "train_tokens.bin", "validation_tokens.bin", "metadata.json")}
source = (Path(__file__).parent / "train_gpu.py").read_text().split('\nif __name__ == "__main__":')[0]
notebook = {"nbformat": 4, "nbformat_minor": 4,
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"}, "accelerator": "GPU"},
    "cells": [
        cell("# Compress Bridge v3 — GPU pipeline pilot\n\nFrom-scratch local model, C++-trained BPE, shifted targets, true multi-head causal attention and AdamW. Tiny corpus; this is a pipeline test, not a capable chatbot. Enable a GPU accelerator and keep the notebook private.", "markdown"),
        cell("import base64\nfrom pathlib import Path\nDATA = Path('/kaggle/working/compress_bridge_data')\nDATA.mkdir(parents=True, exist_ok=True)\npayload = " + repr(files) + "\nfor name, encoded in payload.items():\n    (DATA / name).write_bytes(base64.b64decode(encoded))\n"),
        cell(source),
        cell("OUTPUT = Path('/kaggle/working/compress_bridge_v3')\nmain(['--data', str(DATA), '--output', str(OUTPUT), '--device', 'cuda', '--tiny', '--steps', '100', '--batch-size', '16', '--eval-interval', '25'])\n"),
        cell("from IPython.display import display\nimport pandas as pd\nmetrics = pd.read_json(OUTPUT / 'metrics.json')\ndisplay(metrics)\nprint('Artifacts:', [p.name for p in OUTPUT.iterdir()])\n")
    ]}
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print(a.output)
