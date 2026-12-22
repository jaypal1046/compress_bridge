"""GPU trainer for the verified Compress Bridge v3 architecture; no pretrained model."""
import argparse
import hashlib
import json
import math
import shutil
import struct
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, d, heads, ff):
        super().__init__()
        self.heads = heads
        self.query = nn.Parameter(torch.empty(d, d))
        self.key = nn.Parameter(torch.empty(d, d))
        self.value = nn.Parameter(torch.empty(d, d))
        self.output = nn.Parameter(torch.empty(d, d))
        self.ff1 = nn.Parameter(torch.empty(d, ff))
        self.ff2 = nn.Parameter(torch.empty(ff, d))
        self.ff1_bias = nn.Parameter(torch.zeros(ff))
        self.ff2_bias = nn.Parameter(torch.zeros(d))
        self.ln1_gamma = nn.Parameter(torch.ones(d))
        self.ln1_beta = nn.Parameter(torch.zeros(d))
        self.ln2_gamma = nn.Parameter(torch.ones(d))
        self.ln2_beta = nn.Parameter(torch.zeros(d))
        for p in (self.query, self.key, self.value, self.output, self.ff1, self.ff2):
            nn.init.xavier_normal_(p)

    @staticmethod
    def norm(x, gamma, beta):
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-5) * gamma + beta

    def forward(self, x):
        b, t, d = x.shape
        def heads(w):
            return (x @ w).reshape(b, t, self.heads, d // self.heads).transpose(1, 2)
        attention = F.scaled_dot_product_attention(heads(self.query), heads(self.key), heads(self.value), is_causal=True)
        x = self.norm(x + attention.transpose(1, 2).reshape(b, t, d) @ self.output, self.ln1_gamma, self.ln1_beta)
        ff = F.gelu(x @ self.ff1 + self.ff1_bias, approximate="tanh") @ self.ff2 + self.ff2_bias
        return self.norm(x + ff, self.ln2_gamma, self.ln2_beta)


class CompressBridge(nn.Module):
    def __init__(self, config):
        super().__init__()
        v, d, layers, heads, ff, context = config
        if min(config) <= 0 or d % heads:
            raise ValueError("Invalid model config")
        self.config = tuple(config)
        self.token_embeddings = nn.Parameter(torch.empty(v, d))
        self.position_embeddings = nn.Parameter(torch.empty(context, d))
        self.output_projection = nn.Parameter(torch.empty(d, v))
        for p in (self.token_embeddings, self.position_embeddings, self.output_projection):
            nn.init.xavier_normal_(p)
        self.layers = nn.ModuleList(Block(d, heads, ff) for _ in range(layers))

    def forward(self, token_ids):
        if not 0 < token_ids.shape[1] <= self.config[-1]:
            raise ValueError("Invalid context length")
        x = self.token_embeddings[token_ids] * math.sqrt(self.config[1]) + self.position_embeddings[:token_ids.shape[1]]
        for layer in self.layers:
            x = layer(x)
        return x @ self.output_projection

    def checkpoint_parameters(self):
        yield self.token_embeddings
        yield self.position_embeddings
        yield self.output_projection
        for l in self.layers:
            yield from (l.query, l.key, l.value, l.output, l.ff1, l.ff2, l.ff1_bias, l.ff2_bias,
                        l.ln1_gamma, l.ln1_beta, l.ln2_gamma, l.ln2_beta)

    def export_cpp(self, path):
        path = Path(path)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            f.write(struct.pack("<7i", -3, *self.config))
            for p in self.checkpoint_parameters():
                f.write(p.detach().cpu().numpy().astype("<f4", copy=False).tobytes())
        tmp.replace(path)

    @classmethod
    def load_cpp(cls, path):
        with Path(path).open("rb") as f:
            header = struct.unpack("<7i", f.read(28))
            if header[0] != -3:
                raise ValueError("Unsupported checkpoint version")
            model = cls(header[1:])
            with torch.no_grad():
                for p in model.checkpoint_parameters():
                    values = np.frombuffer(f.read(4 * p.numel()), dtype="<f4").copy()
                    if values.size != p.numel():
                        raise ValueError("Truncated checkpoint")
                    p.copy_(torch.from_numpy(values).reshape(p.shape))
            if f.read(1):
                raise ValueError("Trailing checkpoint data")
        return model


def read_tokens(path, vocab):
    ids = np.fromfile(path, dtype="<u4").astype(np.int64)
    if len(ids) < 2 or ids.max() >= vocab:
        raise ValueError(f"Invalid dataset: {path}")
    return torch.from_numpy(ids)


def batch(data, context, batch_size, rng, device):
    n = min(context, len(data) - 1)
    starts = torch.randint(len(data) - n, (batch_size,), generator=rng)
    indices = starts[:, None] + torch.arange(n + 1)
    tokens = data[indices].to(device)
    return tokens[:, :-1], tokens[:, 1:]


@torch.no_grad()
def evaluate(model, data, context, batch_size, device):
    model.eval()
    # A deterministic, fixed, bounded sample of validation windows; never train on validation.
    rng = torch.Generator().manual_seed(2026)
    losses = []
    for _ in range(10):
        x, y = batch(data, context, batch_size, rng, device)
        losses.append(F.cross_entropy(model(x).reshape(-1, model.config[0]), y.reshape(-1)).item())
    model.train()
    return sum(losses) / len(losses)


def training(args):
    torch.manual_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no GPU is attached; select a Kaggle GPU accelerator")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    meta = json.loads((args.data / "metadata.json").read_text())
    v = meta["vocab_size"]
    config = (v, 32, 1, 4, 128, 32) if args.tiny else (v, 256, 4, 8, 1024, 128)
    train = read_tokens(args.data / "train_tokens.bin", v)
    val = read_tokens(args.data / "validation_tokens.bin", v)
    digest = hashlib.sha256()
    for name in ("train_tokens.bin", "validation_tokens.bin", "tokenizer.bin"):
        digest.update((args.data / name).read_bytes())
    data_hash = digest.hexdigest()
    model = CompressBridge(config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    rng = torch.Generator().manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.data.resolve() != args.output.resolve():
        shutil.copyfile(args.data / "tokenizer.bin", args.output / "tokenizer.bin")
    log = []
    step = 0
    best_val = math.inf
    best_model = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        if tuple(ckpt["config"]) != config or ckpt["data_hash"] != data_hash:
            raise ValueError("Checkpoint/config/dataset mismatch")
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        for group in opt.param_groups:
            group["lr"] = args.lr
        rng.set_state(ckpt["rng"])
        step = ckpt["step"]
        best_val = ckpt["best_val"]
        log = ckpt["metrics"]
        best_model = ckpt["best_model"]
        best = CompressBridge(config)
        best.load_state_dict(best_model)
        best.export_cpp(args.output / "weights.bin")
    print(f"Device: {device}; parameters: {sum(p.numel() for p in model.parameters()):,}; train tokens: {len(train):,}; validation tokens: {len(val):,}", flush=True)

    def save():
        nonlocal best_val, best_model
        loss = evaluate(model, val, config[-1], args.batch_size, device)
        metric = {"step": step, "validation_loss": loss, "perplexity": math.exp(min(loss, 80))}
        log.append(metric)
        print(json.dumps(metric), flush=True)
        if loss < best_val:
            best_val = loss
            best_model = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            model.export_cpp(args.output / "weights.bin")
        model.export_cpp(args.output / "last_weights.bin")
        state = {"config": config, "data_hash": data_hash, "model": model.state_dict(), "optimizer": opt.state_dict(),
                 "step": step, "rng": rng.get_state(), "best_val": best_val, "best_model": best_model, "metrics": log}
        tmp = args.output / "last.tmp"
        torch.save(state, tmp)
        tmp.replace(args.output / "last.pt")
        (args.output / "metrics.json").write_text(json.dumps(log, indent=2))

    if step == 0:
        save()
    end = step + args.steps
    while step < end:
        x, y = batch(train, config[-1], args.batch_size, rng, device)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x).reshape(-1, v), y.reshape(-1))
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        step += 1
        if step % args.eval_interval == 0 or step == end:
            print(f"Step {step}: train loss {loss.item():.4f}", flush=True)
            save()
    print(f"Best held-out loss: {best_val:.4f}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--eval-interval", type=int, default=100)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", type=Path)
    args = p.parse_args(argv)
    if min(args.steps, args.batch_size, args.eval_interval) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        p.error("Training steps, batch size, eval interval and learning rate must be positive")
    training(args)


if __name__ == "__main__":
    main()
