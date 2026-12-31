#!/usr/bin/env python3
"""Minimal Direct Preference Optimization (DPO) trainer for Compress Bridge v4 (Sprout / Pebble).

Reuses native v4 model/tokenizer/exporter from train_gpu.py so the output
`weights.bin` drops straight into `interactive_brain.exe`.

Example (Colab / Kaggle T4):
    python training/train_dpo.py \
        --checkpoint models/latest-v4/last.pt \
        --tokenizer models/latest-v4/tokenizer.bin \
        --output models/dpo-out \
        --max-pairs 2000 --lr 5e-6 --beta 0.1
"""
import argparse
import copy
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

import train_gpu


def seq_logprobs(model, prompt_ids, resp_ids, max_ctx, device):
    """Sum of log-probabilities of `resp_ids` conditioned on `prompt_ids`."""
    full = (prompt_ids + resp_ids)[:max_ctx]
    resp_len = len(full) - len(prompt_ids)
    if resp_len <= 0:
        return torch.zeros((), device=device, dtype=torch.float32), 0
    x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([full[1:]], dtype=torch.long, device=device)
    logits = model(x)
    start = max(0, len(prompt_ids) - 1)
    shift_logits = logits[:, start:, :].float()
    shift_targets = y[:, start:]
    logp = F.log_softmax(shift_logits, dim=-1)
    tok_logp = logp.gather(-1, shift_targets.unsqueeze(-1)).squeeze(-1)
    return tok_logp.sum(), shift_targets.numel()


def iter_preference_pairs(args):
    if args.jsonl:
        with open(args.jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                yield row["prompt"], row["chosen"], row["rejected"]
        return

    from datasets import load_dataset
    ds = load_dataset(args.dataset, split="train", streaming=True)
    for row in ds:
        chosen_msgs = row.get("chosen") or []
        rejected_msgs = row.get("rejected") or []
        if len(chosen_msgs) < 2 or len(rejected_msgs) < 2:
            continue
        prompt = " ".join(str(chosen_msgs[0].get("content", "")).split())
        chosen = " ".join(str(chosen_msgs[-1].get("content", "")).split())
        rejected = " ".join(str(rejected_msgs[-1].get("content", "")).split())
        if prompt and chosen and rejected and chosen != rejected:
            yield prompt, chosen, rejected


def main():
    p = argparse.ArgumentParser(description="DPO post-training for Compress Bridge v4")
    p.add_argument("--checkpoint", type=Path, required=True, help="Path to SFT last.pt")
    p.add_argument("--tokenizer", type=Path, required=True, help="Path to tokenizer.bin")
    p.add_argument("--output", type=Path, required=True, help="Output directory for DPO weights")
    p.add_argument("--dataset", default="argilla/ultrafeedback-binarized-preferences-cleaned")
    p.add_argument("--jsonl", type=Path, help="Optional local JSONL with {prompt, chosen, rejected}")
    p.add_argument("--max-pairs", type=int, default=2000)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    max_ctx = cfg[-1] if isinstance(cfg, (list, tuple)) else cfg["max_seq_length"]

    encode, _, _ = train_gpu.load_bpe_tokenizer(str(args.tokenizer))
    model = train_gpu.CompressBridgeV4(cfg).to(device)
    state = ckpt["model"]
    if any(k.startswith("_orig_mod.") for k in state):
        state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}
    model.load_state_dict(state)

    ref_model = copy.deepcopy(model).to(device).eval()
    for param in ref_model.parameters():
        param.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    opt.zero_grad(set_to_none=True)

    bos_id = 2
    seen = 0
    acc_loss = 0.0
    acc_acc = 0.0
    model.train()

    for prompt, chosen, rejected in iter_preference_pairs(args):
        p_ids = [bos_id] + encode(f"<|user|> {prompt} <|assistant|> ")
        c_ids = encode(chosen) + [3]
        r_ids = encode(rejected) + [3]
        if len(p_ids) >= max_ctx - 8:
            continue

        with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
            pi_c, nc = seq_logprobs(model, p_ids, c_ids, max_ctx, device)
            pi_r, nr = seq_logprobs(model, p_ids, r_ids, max_ctx, device)
            if nc == 0 or nr == 0:
                continue
            with torch.no_grad():
                ref_c, _ = seq_logprobs(ref_model, p_ids, c_ids, max_ctx, device)
                ref_r, _ = seq_logprobs(ref_model, p_ids, r_ids, max_ctx, device)

            margin = (pi_c - ref_c) - (pi_r - ref_r)
            loss = -F.logsigmoid(args.beta * margin)

        (loss / args.grad_accum).backward()
        seen += 1
        acc_loss += float(loss.detach())
        acc_acc += float((margin > 0).float().detach())

        if seen % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)

        if seen % 100 == 0:
            print(f"[dpo] pair {seen}/{args.max_pairs} | loss={acc_loss/100:.4f} | pref_acc={acc_acc:.1f}%", flush=True)
            acc_loss = 0.0
            acc_acc = 0.0

        if seen >= args.max_pairs:
            break

    if seen % args.grad_accum != 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    out_weights = args.output / "weights.bin"
    model.export_cpp(out_weights)
    torch.save({"config": cfg, "model": model.state_dict(), "dpo_pairs": seen}, args.output / "dpo_last.pt")
    print(f"[dpo] Done ({seen} pairs). Saved {out_weights} and {args.output / 'dpo_last.pt'}", flush=True)


if __name__ == "__main__":
    main()
