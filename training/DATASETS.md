# Compress Bridge training data

The existing 32-document pilot checks plumbing only. It is not a language-quality benchmark.

## Stage 1: learn basic English from TinyStories

Source: https://huggingface.co/datasets/roneneldan/TinyStories (CDLA-Sharing-1.0). TinyStories contains synthetic English stories written using a small vocabulary, not general factual knowledge. The first experiment streams 2,000 unique training stories and 200 unique validation stories from the official splits. It records the source revision and file SHA-256 hashes; validation overlap is removed before tokenizer training. The sample is deliberately bounded to conserve Kaggle quota. Do not redistribute source samples without checking the dataset license terms.

Run `training/tinystories_v3.ipynb` in a private Kaggle notebook with Internet enabled and a GPU for the training cell. It clones this repository, records its commit, fetches data, fits our C++ BPE tokenizer on a training-only sample, and trains our own randomly initialized Transformer. It saves metrics, tokenizer, model weights, resumable state, dataset manifest and source revision under `/kaggle/working/tinystories_v3`. The v3 trainer uses one CUDA device, even when a T4 x2 session is available.

Local equivalent from the repository root:

```powershell
python -m pip install datasets huggingface_hub
python training/fetch_tinystories.py --output build/tinystories --train 2000 --validation 200
cmake --build build/dev --target prepare_training
.\build\dev\prepare_training.exe build/tinystories/train.txt build/tinystories-tokens 256 build/tinystories/validation.txt 200
python training/train_gpu.py --data build/tinystories-tokens --output models/tinystories-v3 --device cuda --steps 1000 --batch-size 16 --eval-interval 100
```

Use a fresh run directory if changing data, tokenizer, or architecture; resume only with matching dataset hash and config. Inspect held-out validation loss, perplexity and unseen story continuations before spending more GPU time. This experiment is not expected to produce a general-purpose chatbot.

## Later stages (not included in initial run)

- General-language pretraining: curated subsets of [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (ODC-By database license); respect source terms and attribution, filter poor quality and sensitive data, and freeze evaluation sets.
- Instruction tuning: curate licensed question/answer and dialogue examples only after the model reliably continues text. Keep them separate from held-out evaluation.
- Coding and multilingual data: introduce independently measured subsets once English fundamentals work. Do not mix arbitrary files from `brain_data` without reviewing provenance and licensing.

Keep the code and notebook in Git. Store downloaded corpus and weights in Kaggle outputs or ignored local directories, not Git history.
