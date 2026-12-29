# Compress Bridge

An experimental, standalone C++ language-model and compression research repository. The default development target uses its own byte-level BPE tokenizer, model weights, causal decoder and autoregressive text continuation. It does not need an API key, Ollama, or an external LLM.

## Develop locally

Requirements: CMake 3.16+, a C++17 compiler, and Ninja (or another CMake generator).

Run from the repository root (the directory containing this README):

```powershell
cmake -S . -B build/dev -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/dev
ctest --test-dir build/dev --output-on-failure
```

### Quick CPU training and inference

Start with the small bundled corpus and tiny configuration to validate the pipeline:

```powershell
.\build\dev\interactive_brain.exe --train --tiny --data brain_data/prose/corpus.txt --state models/tiny-v3 --steps 100 --merges 64
.\build\dev\interactive_brain.exe --tiny --state models/tiny-v3
```

The program returns after training. The second command loads the trained checkpoint; type a prompt, or `exit`. Use the same `--tiny` flag and state directory when resuming. Inference does not train or scan the data directory. The state directory contains `tokenizer.bin` and `weights.bin` (ignored by Git).

For a larger CPU experiment:

```powershell
.\build\dev\interactive_brain.exe --train --steps 100 --merges 256 --data brain_data --state models/v3
.\build\dev\interactive_brain.exe --state models/v3
```

The first tokenizer training over the entire corpus can take time. `--steps` controls model updates, not tokenizer passes. Use a fresh state directory to train from scratch. Existing legacy vocabularies and same-token-trained checkpoints are deliberately not reused by this development path. Keep them for research comparisons.

## Development layout

| Location | Purpose |
| --- | --- |
| `src/interactive_brain.cpp` | Primary, offline train/inference CLI |
| `src/mini_transformer.cpp`, `include/mini_transformer.h` | Model implementation |
| `src/bpe_tokenizer.cpp`, `include/next_token.h` | Tokenization and shifted-target examples |
| `brain_data/` | Existing research corpus (not curated or independently validated) |
| `models/` | Generated local checkpoints |
| `tests/` | Automated model regression tests |
| `build/` | Generated CMake builds |
| `plan/` | Research plans |

The older unified CLI (`build_neural_engine.bat`, `src/unified_main.cpp`), compression codecs, agent/cloud integration, knowledge store, lattice, and alignment experiments remain in the repository. They are not part of the default build; their functionality is not verified by the development tests.

## Current model status (v3)

- **Verified CPU reference:** shifted next-token targets, true multi-head causal attention, affine RMSNorm, GELU feed-forward blocks, full FP32 gradients, global gradient clipping, and complete versioned model serialization. All 348 parameters in a two-layer/two-head tiny test were checked by finite differences.
- **GPU trainer:** the same architecture in PyTorch, with AdamW, gradient clipping, deterministic held-out validation, C++ weight export and resumable optimizer checkpoints. No pretrained model is used. Native and Python logits have been checked on CPU; actual Kaggle GPU execution is a separate verification step.
- **Legacy experiments:** Flash Attention, mixed precision, cached inference and the old optimizer are not validated with the new architecture. Do not use these for v3 quality benchmarks. The primary C++ CLI uses the FP32 reference and SGD.
- **Not yet demonstrated:** meaningful language generation, large-scale training, lattice-grounded inference, dialogue alignment or benchmark-quality intelligence. Training and validation loss are not alignment scores.
- The v3 model format begins with version `-3` and stores the complete weights, including FF biases. It is incompatible with older model checkpoints. Use fresh state directories and keep legacy files for comparison.

## Kaggle training (private pilot)

Prepare tokenizer and separate train/validation token streams **locally**. Exact duplicate lines are removed before deterministic splitting; only the training split fits the custom BPE tokenizer.

```powershell
.\build\dev\prepare_training.exe brain_data/prose/corpus.txt build/kaggle-pilot 64
python training/make_notebook.py --data build/kaggle-pilot --output build/kaggle/compress_bridge_v3_pilot.ipynb
```

Import `build/kaggle/compress_bridge_v3_pilot.ipynb` into a **private** Kaggle notebook, attach a GPU, and run it. The notebook contains the small bundled pilot corpus as token IDs and does not download any pretrained model. Its 100 updates are for pipeline verification, not useful language ability. Outputs in `/kaggle/working/compress_bridge_v3` include `weights.bin` (best held-out validation loss), `tokenizer.bin`, `last_weights.bin`, `last.pt` (model and AdamW resume state), and `metrics.json`. Download the first two together into `models/kaggle-v3` and run:

```powershell
.\build\dev\interactive_brain.exe --tiny --state models/kaggle-v3
```

The same trainer supports a CPU smoke run and continuation:

```powershell
python training/train_gpu.py --data build/kaggle-pilot --output build/gpu-smoke --device cpu --tiny --steps 20 --batch-size 4 --eval-interval 10
python training/train_gpu.py --data build/kaggle-pilot --output build/gpu-resume --device cpu --tiny --steps 10 --resume build/gpu-smoke/last.pt
```

Cross-runtime verification (after building and running CTest and the CPU smoke run):

```powershell
python training/test_parity.py --probe build/dev/checkpoint_probe.exe --cpp-checkpoint build/dev/test_model.bin --gpu-checkpoint build/gpu-smoke/weights.bin
```

Before longer GPU runs, curate and verify the source corpus, preserve held-out partitions and establish a baseline for generation quality. The next milestone is the GPU pilot, followed by a larger validated dataset and repeatable experiments; lattice and preference alignment come later.

```
#colab tranning section 

import os
from google.colab import userdata

for k in ("KAGGLE_API_TOKEN", "GITHUB_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
    try:
        v = userdata.get(k)
        if v:
            os.environ[k] = v
    except Exception:
        pass

os.environ["CB_MAX_SECONDS"] = "9000"    # 2.5 hr (fits safely under Colab's 2h50m limit)
os.environ["CB_RESTORE_BEST"] = "1"      # ONLY for this first run (4.2165 -> 4.1307)
os.environ["CB_INSPECT_ONLY"] = "0"

!curl -fsSL https://raw.githubusercontent.com/jaypal1046/compress_bridge/96f3b27/training/run_colab_day_training.sh -o /tmp/run_colab.sh && bash /tmp/run_colab.sh

# Optional: auto-disconnect Colab GPU when done so free units/time aren't wasted
# from google.colab import runtime; runtime.unassign()
```
