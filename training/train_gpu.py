"""GPU trainer for the verified Compress Bridge v3 architecture; no pretrained model."""
import argparse
import contextlib
import hashlib
import json
import math
import os
import shutil
import struct
import time
from datetime import datetime, timezone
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
            if header[0] == -4:
                return CompressBridgeV4.load_cpp(path)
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


class BlockV4(nn.Module):
    """Modern Llama/Qwen-style block: Pre-Norm RMSNorm (gamma only), RoPE, SwiGLU FFN, dropout."""

    def __init__(self, d, heads, ff, dropout=0.0):
        super().__init__()
        self.heads = heads
        self.dh = d // heads
        if self.dh % 2 != 0:
            raise ValueError("v4 RoPE requires even head dimension")
        self.ln1_gamma = nn.Parameter(torch.ones(d))
        self.query = nn.Parameter(torch.empty(d, d))
        self.key = nn.Parameter(torch.empty(d, d))
        self.value = nn.Parameter(torch.empty(d, d))
        self.output = nn.Parameter(torch.empty(d, d))
        self.ln2_gamma = nn.Parameter(torch.ones(d))
        self.w_gate = nn.Parameter(torch.empty(d, ff))
        self.w_up = nn.Parameter(torch.empty(d, ff))
        self.w_down = nn.Parameter(torch.empty(ff, d))
        self.drop = nn.Dropout(dropout)
        for p in (self.query, self.key, self.value, self.output, self.w_gate, self.w_up, self.w_down):
            nn.init.xavier_normal_(p)

    @staticmethod
    def norm(x, gamma):
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-5) * gamma

    @staticmethod
    def apply_rope(t, cos, sin):
        # t: [B, H, T, dh]; interleaved (2i, 2i+1) rotation matching C++ reference_forward_v4.
        t_even = t[..., 0::2]
        t_odd = t[..., 1::2]
        out_even = t_even * cos - t_odd * sin
        out_odd = t_even * sin + t_odd * cos
        return torch.stack((out_even, out_odd), dim=-1).flatten(-2)

    def forward(self, x, cos, sin):
        b, t, d = x.shape
        h1 = self.norm(x, self.ln1_gamma)

        def proj(w):
            return (h1 @ w).reshape(b, t, self.heads, self.dh).transpose(1, 2)

        q = self.apply_rope(proj(self.query), cos, sin)
        k = self.apply_rope(proj(self.key), cos, sin)
        v = proj(self.value)
        attn_drop = self.drop.p if self.training else 0.0
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=attn_drop)
        x = x + self.drop(attn.transpose(1, 2).reshape(b, t, d) @ self.output)

        h2 = self.norm(x, self.ln2_gamma)
        ff = (F.silu(h2 @ self.w_gate) * (h2 @ self.w_up)) @ self.w_down
        return x + self.drop(ff)


class CompressBridgeV4(nn.Module):
    """Compress Bridge v4 (format -4): Pre-Norm + RoPE + SwiGLU + tied embeddings + dropout."""

    def __init__(self, config, dropout=0.0):
        super().__init__()
        v, d, layers, heads, ff, context = config
        if min(config) <= 0 or d % heads or (d // heads) % 2:
            raise ValueError("Invalid v4 model config (head_dim must be positive and even)")
        self.config = tuple(config)
        self.arch = "v4"
        self.token_embeddings = nn.Parameter(torch.empty(v, d))
        self.final_norm_gamma = nn.Parameter(torch.ones(d))
        nn.init.normal_(self.token_embeddings, std=0.02)
        self.layers = nn.ModuleList(BlockV4(d, heads, ff, dropout=dropout) for _ in range(layers))
        self.drop = nn.Dropout(dropout)
        dh = d // heads
        inv_freq = 10000.0 ** (-torch.arange(0, dh, 2, dtype=torch.float32) / dh)
        pos = torch.arange(context, dtype=torch.float32)
        angles = torch.outer(pos, inv_freq)  # [context, dh/2]
        self.register_buffer("rope_cos", angles.cos()[None, None, :, :], persistent=False)
        self.register_buffer("rope_sin", angles.sin()[None, None, :, :], persistent=False)

    def forward(self, token_ids):
        t = token_ids.shape[1]
        if not 0 < t <= self.config[-1]:
            raise ValueError("Invalid context length")
        x = self.drop(self.token_embeddings[token_ids])
        cos = self.rope_cos[:, :, :t, :].to(dtype=x.dtype)
        sin = self.rope_sin[:, :, :t, :].to(dtype=x.dtype)
        for layer in self.layers:
            x = layer(x, cos, sin)
        x = BlockV4.norm(x, self.final_norm_gamma)
        return F.linear(x, self.token_embeddings)

    def checkpoint_parameters(self):
        yield self.token_embeddings
        yield self.final_norm_gamma
        for l in self.layers:
            yield from (l.ln1_gamma, l.query, l.key, l.value, l.output,
                        l.ln2_gamma, l.w_gate, l.w_up, l.w_down)

    def export_cpp(self, path):
        path = Path(path)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            f.write(struct.pack("<7i", -4, *self.config))
            for p in self.checkpoint_parameters():
                f.write(p.detach().cpu().numpy().astype("<f4", copy=False).tobytes())
        tmp.replace(path)

    @classmethod
    def load_cpp(cls, path):
        with Path(path).open("rb") as f:
            header = struct.unpack("<7i", f.read(28))
            if header[0] != -4:
                raise ValueError("Unsupported v4 checkpoint version")
            model = cls(header[1:])
            with torch.no_grad():
                for p in model.checkpoint_parameters():
                    values = np.frombuffer(f.read(4 * p.numel()), dtype="<f4").copy()
                    if values.size != p.numel():
                        raise ValueError("Truncated v4 checkpoint")
                    p.copy_(torch.from_numpy(values).reshape(p.shape))
            if f.read(1):
                raise ValueError("Trailing v4 checkpoint data")
        return model


def build_model(arch, config, dropout=0.0):
    if arch == "v4":
        return CompressBridgeV4(config, dropout=dropout)
    return CompressBridge(config)


def read_tokens(path, vocab):
    ids = np.fromfile(path, dtype="<u4").astype(np.int64)
    if len(ids) < 2 or ids.max() >= vocab:
        raise ValueError(f"Invalid dataset: {path}")
    return torch.from_numpy(ids)


def build_sft_mask(token_ids, tokenizer_path):
    """Build bool mask: True only on assistant answer tokens between <|assistant|> and <EOS>/<|user|>.

    Matches markers on decoded UTF-8 bytes per document so BPE merges across spaces never miss them.
    """
    _, _, id_to_token = load_bpe_tokenizer(tokenizer_path)
    ids = token_ids.tolist()
    n = len(ids)
    mask = [False] * n
    asst_marker = b"<|assistant|>"
    user_marker = b"<|user|>"

    doc_start = 0
    while doc_start < n:
        if ids[doc_start] == 2:  # <BOS>
            doc_start += 1
            continue
        doc_end = doc_start
        while doc_end < n and ids[doc_end] != 3 and ids[doc_end] != 2:
            doc_end += 1
        # Map each token inside this document to its byte span.
        buf = bytearray()
        spans = []
        for idx in range(doc_start, doc_end):
            tok_bytes = id_to_token.get(ids[idx], b"") if ids[idx] >= 4 else b""
            s = len(buf)
            buf.extend(tok_bytes)
            spans.append((idx, s, len(buf)))
        doc_bytes = bytes(buf)
        pos = 0
        while True:
            a_pos = doc_bytes.find(asst_marker, pos)
            if a_pos < 0:
                break
            ans_start = a_pos + len(asst_marker)
            u_pos = doc_bytes.find(user_marker, ans_start)
            ans_end = u_pos if u_pos >= 0 else len(doc_bytes)
            for idx, s, e in spans:
                if s >= ans_start and e <= ans_end:
                    mask[idx] = True
            if doc_end < n and ids[doc_end] == 3 and ans_end == len(doc_bytes):
                mask[doc_end] = True  # also teach the model when to stop (<EOS>)
            pos = ans_end
        doc_start = doc_end + 1
    return torch.tensor(mask, dtype=torch.bool)


def batch_with_mask(data, mask, context, batch_size, rng, device):
    n = min(context, len(data) - 1)
    starts = torch.randint(len(data) - n, (batch_size,), generator=rng)
    indices = starts[:, None] + torch.arange(n + 1)
    tokens = data[indices].to(device)
    m = mask[indices[:, 1:]].to(device)
    return tokens[:, :-1], tokens[:, 1:], m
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


def load_bpe_tokenizer(path):
    """Minimal reader for BPETokenizer format -2 (for sample generation logs only)."""
    with Path(path).open("rb") as f:
        def read_int():
            raw = f.read(4)
            if len(raw) != 4:
                raise ValueError("Truncated tokenizer")
            return struct.unpack("<i", raw)[0]

        def read_bytes():
            n = read_int()
            raw = f.read(n)
            if len(raw) != n:
                raise ValueError("Truncated tokenizer symbol")
            return raw

        if read_int() != -2:
            raise ValueError("Unsupported tokenizer format")
        vocab_size = read_int()
        token_to_id = {}
        id_to_token = {}
        for _ in range(vocab_size):
            tok = read_bytes()
            tid = read_int()
            token_to_id[tok] = tid
            id_to_token[tid] = tok
        merge_count = read_int()
        merges = []
        for _ in range(merge_count):
            pair = read_bytes()
            merged = read_bytes()
            priority = read_int()
            colon = pair.index(b":")
            left_len = int(pair[:colon])
            left = pair[colon + 1:colon + 1 + left_len]
            right = pair[colon + 1 + left_len:]
            merges.append((priority, left, right, merged))
    merges.sort(key=lambda m: m[0])
    rank = {(m[1], m[2]): m[0] for m in merges}

    def encode(text):
        seq = [bytes([b]) for b in text.encode("utf-8")]
        while len(seq) > 1:
            best_pair = None
            best_rank = None
            for i in range(len(seq) - 1):
                r = rank.get((seq[i], seq[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = (seq[i], seq[i + 1])
            if best_pair is None:
                break
            out = []
            i = 0
            while i < len(seq):
                if i + 1 < len(seq) and (seq[i], seq[i + 1]) == best_pair:
                    out.append(best_pair[0] + best_pair[1])
                    i += 2
                else:
                    out.append(seq[i])
                    i += 1
            seq = out
        return [token_to_id.get(s, 1) for s in seq]

    def decode(ids):
        parts = [id_to_token.get(i, b"") for i in ids if i >= 4]
        return b"".join(parts).decode("utf-8", errors="replace")

    return encode, decode, id_to_token


def compute_val_bytes_per_token(val_tokens, tokenizer_path):
    """Exact UTF-8 byte-to-token ratio on validation data for tokenizer-independent bpb."""
    try:
        _, _, id_to_token = load_bpe_tokenizer(tokenizer_path)
    except Exception:
        return None
    ids = val_tokens.tolist()
    total_bytes = sum(len(id_to_token.get(i, b"")) for i in ids if i >= 4)
    if total_bytes <= 0 or not ids:
        return None
    return total_bytes / len(ids)


def ascii_sparkline(values):
    if not values:
        return "-"
    blocks = "▁▂▃▄▅▆▇█"
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return blocks[len(blocks) // 2] * len(values)
    return "".join(blocks[min(len(blocks) - 1, int((v - lo) / (hi - lo) * (len(blocks) - 1)))] for v in values)


EVAL_PROMPTS = [
    ("English", "Once upon a time, a small "),
    ("English", "The most important thing to learn is "),
    ("Knowledge", "Wikipedia is a free "),
    ("Knowledge", "In computer science, an algorithm is "),
    ("Code", "def binary_search(items, target): "),
    ("Code", "fn main() { "),
    ("Q&A", "<|user|> What is Python? <|assistant|> "),
    ("Q&A", "<|user|> How does HTTP work? <|assistant|> "),
]


@torch.no_grad()
def generate_samples(model, tokenizer_path, device, max_new_tokens=64, temperature=0.7, top_k=40, rep_penalty=1.15):
    try:
        encode, decode, _ = load_bpe_tokenizer(tokenizer_path)
    except Exception as exc:
        return [{"category": c, "prompt": p, "output": f"(sample skipped: {exc})"} for c, p in EVAL_PROMPTS]
    model.eval()
    context = model.config[-1]
    rng = torch.Generator(device=device).manual_seed(1337)
    samples = []
    for category, prompt in EVAL_PROMPTS:
        # Match current trailing-space BPE tokenization so incomplete prompts don't trigger <EOS>.
        ids = [2] + encode(prompt)  # <BOS>
        for _ in range(max_new_tokens):
            inp = torch.tensor([ids[-context:]], dtype=torch.long, device=device)
            logits = model(inp)[0, -1].clone()
            if rep_penalty != 1.0:
                for tid in set(ids[-64:]):
                    if logits[tid] > 0:
                        logits[tid] /= rep_penalty
                    else:
                        logits[tid] *= rep_penalty
            logits = logits / max(temperature, 1e-5)
            if top_k:
                vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < vals[-1]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = int(torch.multinomial(probs, 1, generator=rng).item())
            if next_id == 3:  # <EOS>
                break
            ids.append(next_id)
        samples.append({"category": category, "prompt": prompt.strip(), "output": decode(ids)})
    model.train()
    return samples


def write_status_report(output, summary):
    """Write machine-readable JSON and human-readable text-only Markdown status."""
    (output / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    recent = summary["recent_metrics"]
    trend = ascii_sparkline([m["validation_loss"] for m in recent])
    bpb_str = f"`{summary['latest_bpb']:.3f}`" if isinstance(summary.get("latest_bpb"), (int, float)) else "-"
    delta_str = ""
    if isinstance(summary.get("loss_delta_from_start"), (int, float)):
        delta_str = f" (`{summary['loss_delta_from_start']:+.4f}` vs start)"
    world_label = f" x {summary['world_size']}" if summary.get("world_size", 1) > 1 else ""
    lines = [
        "# Compress Bridge v3 — Auto Training Status",
        "",
        f"- **Updated (UTC):** `{summary['updated_utc']}`",
        f"- **Device:** `{summary['device']}` ({summary.get('gpu_name', 'CPU')}{world_label})",
        f"- **Total Steps:** `{summary['step']:,}` (`+{summary['session_steps']:,}` this session)",
        f"- **Total Training Time:** `{summary['total_train_seconds'] / 3600:.2f} hr` (`{summary['session_seconds'] / 60:.1f} min` this session)",
        f"- **Tokens Seen (total est.):** `{summary['total_tokens_seen']:,}`",
        f"- **Throughput (this session):** `{summary.get('tokens_per_sec', 0):,.0f} tok/s` | **AMP:** `{summary.get('amp', False)}` | **Grad Accum:** `{summary.get('grad_accum', 1)}` | **LR:** `{summary.get('current_lr', 0):.2e}`",
        f"- **Latest Val Loss / PPL / BPB:** `{summary['latest_val_loss']:.4f}` / `{summary['latest_perplexity']:.2f}` / {bpb_str}{delta_str}",
        f"- **Best Val Loss / PPL:** `{summary['best_val_loss']:.4f}` / `{math.exp(min(summary['best_val_loss'], 80)):.2f}`",
        f"- **Loss Trend (last {len(recent)} evals, lower=better):** `{trend}`",
        f"- **Parameters:** `{summary['parameters']:,}` | **Config:** `{summary['config']}`",
        "",
        "## Recent Validation Metrics",
        "",
        "| Step | Val Loss | PPL | BPB | Train Loss | Total Hr | Timestamp (UTC) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for m in recent:
        tl = f"{m['train_loss']:.4f}" if isinstance(m.get("train_loss"), (int, float)) else "-"
        bpb = f"{m['bpb']:.3f}" if isinstance(m.get("bpb"), (int, float)) else "-"
        hr = f"{m['total_train_seconds'] / 3600:.2f}" if isinstance(m.get("total_train_seconds"), (int, float)) else "-"
        ts = m.get("timestamp_utc", "-")
        lines.append(f"| {m['step']:,} | {m['validation_loss']:.4f} | {m['perplexity']:.2f} | {bpb} | {tl} | {hr} | {ts} |")
    if summary.get("samples"):
        lines.extend(["", "## Fixed LLM Eval Suite (English / Knowledge / Code / Q&A)", ""])
        for s in summary["samples"]:
            cat = s.get("category", "Eval")
            clean = s["output"].replace("\n", " ").replace("\r", " ").replace("`", "'").strip()
            lines.append(f"- **[{cat}] `{s['prompt']}`** -> `{clean}`")
    (output / "TRAINING_STATUS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def compute_lr(step, base_lr, min_lr, warmup_steps, decay_steps):
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    if decay_steps > warmup_steps:
        progress = min(1.0, max(0.0, float(step - warmup_steps) / float(decay_steps - warmup_steps)))
        return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
    return base_lr


MODEL_PRESETS = {
    "tiny": (32, 1, 4, 128, 32),
    "small": (256, 4, 8, 1024, 128),
    "medium": (384, 6, 6, 1536, 256),
    "large": (512, 8, 8, 2048, 256),
    "sprout": (768, 12, 12, 2560, 1024),  # ~112M params w/ 16k vocab, 1024 ctx, RoPE + SwiGLU + tied
}


def training(args):
    # Optional torchrun DDP (e.g. `torchrun --nproc_per_node=2 training/train_gpu.py --ddp ...`).
    ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1
    if ddp:
        import torch.distributed as dist
        from torch.nn.parallel import DistributedDataParallel as DDP
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        world_size = int(os.environ["WORLD_SIZE"])
        backend = "nccl" if (args.device == "cuda" and torch.cuda.is_available()) else "gloo"
        dist.init_process_group(backend=backend)
        if args.device == "cuda":
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        is_main = rank == 0
    else:
        rank = 0
        world_size = 1
        is_main = True
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but no GPU is attached; select a Kaggle GPU accelerator")
        device = torch.device(args.device)

    torch.manual_seed(args.seed + rank)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    meta = json.loads((args.data / "metadata.json").read_text())
    v = meta["vocab_size"]
    size_key = "tiny" if args.tiny else args.size
    config = (v, *MODEL_PRESETS[size_key])
    arch = args.arch
    dropout = args.dropout if args.dropout is not None else (0.1 if arch == "v4" else 0.0)
    train = read_tokens(args.data / "train_tokens.bin", v)
    val = read_tokens(args.data / "validation_tokens.bin", v)
    tok_bytes = (args.data / "tokenizer.bin").read_bytes()
    tok_hash = hashlib.sha256(tok_bytes).hexdigest()
    train_mask = None
    if args.sft_mode:
        train_mask = build_sft_mask(train, args.data / "tokenizer.bin")
        active = int(train_mask.sum().item())
        if active == 0:
            if is_main:
                print("Warning: --sft-mode found 0 <|assistant|> tokens; falling back to full causal loss.", flush=True)
            train_mask = None
        elif is_main:
            print(f"SFT loss masking active: training on {active:,}/{len(train):,} tokens ({100.0 * active / len(train):.1f}% assistant-only)", flush=True)
    digest = hashlib.sha256()
    for name in ("train_tokens.bin", "validation_tokens.bin", "tokenizer.bin"):
        digest.update((args.data / name).read_bytes())
    data_hash = digest.hexdigest()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
    raw_model = build_model(arch, config, dropout=dropout).to(device)
    model = DDP(raw_model, device_ids=[device.index]) if (ddp and device.type == "cuda") else raw_model
    adamw_kwargs = {"lr": args.lr, "betas": (0.9, 0.95), "weight_decay": 0.01}
    if device.type == "cuda":
        try:
            opt = torch.optim.AdamW(raw_model.parameters(), fused=True, **adamw_kwargs)
        except (TypeError, RuntimeError):
            opt = torch.optim.AdamW(raw_model.parameters(), **adamw_kwargs)
    else:
        opt = torch.optim.AdamW(raw_model.parameters(), **adamw_kwargs)
    use_amp = bool(args.amp and device.type == "cuda")
    if args.amp and device.type != "cuda" and is_main:
        print("Note: --amp requested on CPU; running in FP32.", flush=True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    min_lr = args.min_lr if args.min_lr is not None else args.lr * 0.1
    rng = torch.Generator().manual_seed(args.seed + rank)
    if is_main:
        args.output.mkdir(parents=True, exist_ok=True)
        if args.data.resolve() != args.output.resolve():
            shutil.copyfile(args.data / "tokenizer.bin", args.output / "tokenizer.bin")
    if ddp:
        dist.barrier()
    log = []
    step = 0
    best_val = math.inf
    best_model = None
    prior_seconds = 0.0
    prior_tokens = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        if tuple(ckpt["config"]) != config:
            raise ValueError("Checkpoint/model config mismatch")
        if ckpt.get("arch", "v3") != arch:
            raise ValueError(f"Checkpoint arch ({ckpt.get('arch', 'v3')}) != requested --arch {arch}")
        if ckpt.get("tokenizer_sha256") and ckpt["tokenizer_sha256"] != tok_hash:
            raise ValueError("Tokenizer mismatch on resume; reuse the original tokenizer.bin from the checkpoint")
        last_metric_val = ckpt["metrics"][-1]["validation_loss"] if ckpt.get("metrics") else None
        saved_best = ckpt.get("best_val")
        auto_recover = (
            args.restore_best
            or (
                not args.sft_mode
                and last_metric_val is not None
                and saved_best is not None
                and math.isfinite(saved_best)
                and last_metric_val > saved_best * 1.15
            )
        )
        if auto_recover and ckpt.get("best_model"):
            if is_main:
                print(f"Auto-rollback: restoring best_model weights (best val {saved_best:.4f} vs last {last_metric_val:.4f}).", flush=True)
            raw_model.load_state_dict(ckpt["best_model"])
        else:
            raw_model.load_state_dict(ckpt["model"])
            opt.load_state_dict(ckpt["optimizer"])
            if use_amp and ckpt.get("scaler"):
                scaler.load_state_dict(ckpt["scaler"])
        for group in opt.param_groups:
            group["lr"] = args.lr
        rng.set_state(ckpt["rng"])
        step = ckpt["step"]
        best_val = ckpt["best_val"]
        log = ckpt["metrics"]
        best_model = ckpt["best_model"]
        prior_seconds = float(ckpt.get("total_train_seconds", 0.0))
        prior_tokens = int(ckpt.get("total_tokens_seen", 0))
        if is_main:
            best = build_model(arch, config)
            best.load_state_dict(best_model)
            best.export_cpp(args.output / "weights.bin")
    param_count = sum(p.numel() for p in raw_model.parameters())
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    eff_batch = args.batch_size * args.grad_accum * world_size
    if is_main:
        print(f"Arch: {arch}; device: {device} ({gpu_name}, world={world_size}); amp={use_amp}; dropout={dropout}; sft={train_mask is not None}; batch={args.batch_size}x{args.grad_accum}x{world_size} (eff {eff_batch}); parameters: {param_count:,}; train tokens: {len(train):,}; validation tokens: {len(val):,}", flush=True)
        if args.resume:
            print(f"Resumed from step {step:,} (prior {prior_seconds / 3600:.2f} hr, best val {best_val:.4f})", flush=True)

    session_start = time.monotonic()
    last_save_time = session_start
    session_steps = 0
    session_tokens = 0
    last_train_loss = None
    no_improve_evals = 0
    should_stop_early = False
    val_bpt = compute_val_bytes_per_token(val, args.output / "tokenizer.bin")
    current_lr = compute_lr(step, args.lr, min_lr, args.warmup_steps, args.lr_decay_steps)

    def save(final=False):
        nonlocal best_val, best_model, last_save_time, no_improve_evals, should_stop_early
        if not is_main:
            return
        elapsed = time.monotonic() - session_start
        tok_per_sec = session_tokens / elapsed if elapsed > 0 else 0.0
        total_seconds = prior_seconds + elapsed
        total_tokens = prior_tokens + session_tokens
        loss = evaluate(raw_model, val, config[-1], args.batch_size, device)
        bpb = (loss / math.log(2.0)) / val_bpt if val_bpt else None
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        metric = {
            "step": step,
            "validation_loss": loss,
            "perplexity": math.exp(min(loss, 80)),
            "bpb": round(bpb, 4) if bpb is not None else None,
            "train_loss": last_train_loss,
            "lr": round(current_lr, 8),
            "tokens_per_sec": round(tok_per_sec, 1),
            "session_seconds": round(elapsed, 2),
            "total_train_seconds": round(total_seconds, 2),
            "total_tokens_seen": total_tokens,
            "timestamp_utc": now_utc,
        }
        log.append(metric)
        print(json.dumps(metric), flush=True)
        if loss < best_val:
            best_val = loss
            no_improve_evals = 0
            best_model = {name: value.detach().cpu().clone() for name, value in raw_model.state_dict().items()}
            raw_model.export_cpp(args.output / "weights.bin")
        elif session_steps > 0:
            no_improve_evals += 1
            if args.patience > 0 and no_improve_evals >= args.patience:
                print(f"Early stopping: val loss did not improve for {no_improve_evals} consecutive evals (best {best_val:.4f}).", flush=True)
                should_stop_early = True
        raw_model.export_cpp(args.output / "last_weights.bin")
        state = {
            "arch": arch,
            "config": config,
            "data_hash": data_hash,
            "tokenizer_sha256": tok_hash,
            "model": raw_model.state_dict(),
            "optimizer": opt.state_dict(),
            "step": step,
            "rng": rng.get_state(),
            "best_val": best_val,
            "best_model": best_model,
            "metrics": log,
            "total_train_seconds": total_seconds,
            "total_tokens_seen": total_tokens,
        }
        if use_amp:
            state["scaler"] = scaler.state_dict()
        tmp = args.output / "last.tmp"
        torch.save(state, tmp)
        tmp.replace(args.output / "last.pt")
        (args.output / "metrics.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
        samples = generate_samples(raw_model, args.output / "tokenizer.bin", device) if (final or should_stop_early or args.sample_on_eval) else []
        summary = {
            "updated_utc": now_utc,
            "device": str(device),
            "gpu_name": gpu_name,
            "world_size": world_size,
            "batch_size": args.batch_size,
            "amp": use_amp,
            "grad_accum": args.grad_accum,
            "current_lr": current_lr,
            "tokens_per_sec": round(tok_per_sec, 1),
            "config": list(config),
            "arch": arch,
            "parameters": param_count,
            "step": step,
            "session_steps": session_steps,
            "session_seconds": round(elapsed, 2),
            "total_train_seconds": round(total_seconds, 2),
            "total_tokens_seen": total_tokens,
            "latest_val_loss": loss,
            "latest_perplexity": metric["perplexity"],
            "latest_bpb": round(bpb, 4) if bpb is not None else None,
            "loss_delta_from_start": round(loss - log[0]["validation_loss"], 4) if log else 0.0,
            "best_val_loss": best_val,
            "tokenizer_sha256": tok_hash,
            "recent_metrics": log[-20:],
            "samples": samples,
        }
        write_status_report(args.output, summary)
        last_save_time = time.monotonic()

    def sync_flag(flag):
        """Broadcast rank 0's boolean control decision so all DDP ranks exit/save in lockstep."""
        if not ddp:
            return bool(flag)
        t = torch.tensor([1 if flag else 0], dtype=torch.int32, device=device)
        dist.broadcast(t, src=0)
        return bool(t.item())

    if step == 0:
        save()
    end = step + args.steps
    max_session_tokens = int(args.max_epochs * len(train)) if args.max_epochs > 0 else 0
    while step < end:
        # Synchronize stop decision across all DDP ranks before next forward/backward.
        hit_time = is_main and args.max_seconds > 0 and (time.monotonic() - session_start) >= args.max_seconds
        hit_epochs = is_main and max_session_tokens > 0 and session_tokens >= max_session_tokens
        stop_code = 0
        if is_main:
            if should_stop_early:
                stop_code = 1
            elif hit_time:
                stop_code = 2
            elif hit_epochs:
                stop_code = 3
        if ddp:
            st = torch.tensor([stop_code], dtype=torch.int32, device=device)
            dist.broadcast(st, src=0)
            stop_code = int(st.item())
        if stop_code:
            if stop_code == 2 and is_main:
                print(f"Reached time budget ({args.max_seconds}s); saving checkpoint and exiting cleanly.", flush=True)
                save(final=True)
            elif stop_code == 3 and is_main:
                print(f"Reached epoch cap ({args.max_epochs} epochs / {session_tokens:,} tokens); saving checkpoint to prevent overfitting.", flush=True)
                save(final=True)
            break
        current_lr = compute_lr(step, args.lr, min_lr, args.warmup_steps, args.lr_decay_steps)
        for group in opt.param_groups:
            group["lr"] = current_lr
        opt.zero_grad(set_to_none=True)
        accum_loss = 0.0
        did_backward = False
        for micro in range(args.grad_accum):
            sync_ctx = model.no_sync() if (ddp and micro < args.grad_accum - 1) else contextlib.nullcontext()
            with sync_ctx:
                if train_mask is not None:
                    for _retry in range(8):
                        x, y, m = batch_with_mask(train, train_mask, config[-1], args.batch_size, rng, device)
                        if m.any():
                            break
                    if not m.any():
                        if ddp:
                            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                                loss = model(x).sum() * 0.0
                        else:
                            continue
                    else:
                        targets = y.masked_fill(~m, -100)
                        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                            loss = F.cross_entropy(model(x).reshape(-1, v), targets.reshape(-1), ignore_index=-100)
                else:
                    x, y = batch(train, config[-1], args.batch_size, rng, device)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        loss = F.cross_entropy(model(x).reshape(-1, v), y.reshape(-1))
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss")
                scaler.scale(loss / args.grad_accum).backward()
            did_backward = True
            accum_loss += float(loss.item())
            session_tokens += x.numel() * world_size
        if not did_backward:
            continue
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0, error_if_nonfinite=not use_amp)
        scaler.step(opt)
        scaler.update()
        step += 1
        session_steps += 1
        last_train_loss = accum_loss / args.grad_accum
        is_end = step == end
        due_time_save = sync_flag(is_main and args.save_every_seconds > 0 and (time.monotonic() - last_save_time) >= args.save_every_seconds)
        if is_end or step % args.eval_interval == 0 or due_time_save:
            if is_main:
                print(f"Step {step}: train loss {last_train_loss:.4f} | lr {current_lr:.2e}", flush=True)
            save(final=is_end)
            if ddp:
                should_stop_early = sync_flag(should_stop_early)
    else:
        if is_main and not (args.output / "TRAINING_STATUS.md").is_file():
            save(final=True)
    if is_main:
        print(f"Best held-out loss: {best_val:.4f}", flush=True)
    if ddp:
        dist.destroy_process_group()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--tiny", action="store_true", help="Alias for --size tiny")
    p.add_argument("--size", choices=tuple(MODEL_PRESETS), default="small", help="Model scaling preset (default: small ~3.8M)")
    p.add_argument("--arch", choices=("v3", "v4"), default="v3", help="Model architecture: v3 (default, compatible) or v4 (Pre-Norm + RoPE + SwiGLU + tied)")
    p.add_argument("--dropout", type=float, default=None, help="Dropout rate (default: 0.0 for v3, 0.1 for v4)")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--eval-interval", type=int, default=100)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", type=Path)
    p.add_argument("--restore-best", action="store_true", help="On --resume, roll back to best_model weights (fresh optimizer state)")
    p.add_argument("--max-seconds", type=int, default=0, help="Gracefully stop and save after this many seconds (0 = unlimited)")
    p.add_argument("--max-epochs", type=float, default=0.0, help="Stop session after this many passes over train tokens (0 = unlimited)")
    p.add_argument("--patience", type=int, default=0, help="Early-stop after N consecutive evals without val loss improvement (0 = disabled)")
    p.add_argument("--save-every-seconds", type=int, default=600, help="Crash-safe checkpoint interval in seconds (0 = disabled)")
    p.add_argument("--sample-on-eval", action="store_true", help="Generate text samples at every eval, not only final save")
    p.add_argument("--sft-mode", action="store_true", help="Compute loss ONLY on assistant tokens between <|assistant|> and <EOS>/<|user|>")
    p.add_argument("--amp", action="store_true", help="Enable FP16 mixed precision on CUDA (exports FP32 weights)")
    p.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation micro-steps")
    p.add_argument("--warmup-steps", type=int, default=0, help="Linear LR warmup steps")
    p.add_argument("--lr-decay-steps", type=int, default=0, help="Cosine decay horizon in steps (0 = constant LR)")
    p.add_argument("--min-lr", type=float, default=None, help="Minimum LR for cosine decay (default: 0.1 * lr)")
    args = p.parse_args(argv)
    if min(args.steps, args.batch_size, args.eval_interval, args.grad_accum) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        p.error("Training steps, batch size, eval interval, grad-accum and learning rate must be positive")
    if args.max_seconds < 0 or args.save_every_seconds < 0 or args.warmup_steps < 0 or args.lr_decay_steps < 0:
        p.error("Time limits and LR schedule steps cannot be negative")
    training(args)


if __name__ == "__main__":
    main()
