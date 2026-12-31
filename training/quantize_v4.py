#!/usr/bin/env python3
"""Per-row symmetric int8 quantizer for Compress Bridge v4 checkpoints.

Format (-5 header):
  <7i: (-5, vocab, d_model, num_layers, num_heads, ff_dim, max_seq_length)
  1D vectors (final_norm_gamma, ln1_gamma, ln2_gamma): raw float32
  2D matrices: for each row -> float32 scale, followed by `cols` signed int8 values.

Usage:
    python training/quantize_v4.py models/latest-v4/weights.bin models/latest-v4/weights_int8.bin
"""
import argparse
import struct
from pathlib import Path

import numpy as np


def quantize_file(src: Path, dst: Path):
    with src.open("rb") as f:
        header = struct.unpack("<7i", f.read(28))
        if header[0] != -4:
            raise ValueError(f"Expected v4 FP32 header (-4), got {header[0]}")
        _, vocab, d, layers, heads, ff, ctx = header

        def read_vec(n):
            arr = np.frombuffer(f.read(4 * n), dtype="<f4")
            if arr.size != n:
                raise ValueError("Truncated v4 vector")
            return arr

        def read_mat(rows, cols):
            arr = np.frombuffer(f.read(4 * rows * cols), dtype="<f4")
            if arr.size != rows * cols:
                raise ValueError("Truncated v4 matrix")
            return arr.reshape(rows, cols)

        out = dst.with_suffix(".tmp")
        with out.open("wb") as o:
            o.write(struct.pack("<7i", -5, vocab, d, layers, heads, ff, ctx))

            def write_mat_q8(mat):
                max_abs = np.max(np.abs(mat), axis=1).astype("<f4")
                scales = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype("<f4")
                q = np.clip(np.rint(mat / scales[:, None]), -127, 127).astype("i1")
                for i in range(mat.shape[0]):
                    o.write(scales[i : i + 1].tobytes())
                    o.write(q[i].tobytes())

            write_mat_q8(read_mat(vocab, d))        # token_embeddings
            o.write(read_vec(d).tobytes())          # final_norm_gamma
            for _ in range(layers):
                o.write(read_vec(d).tobytes())      # ln1_gamma
                write_mat_q8(read_mat(d, d))        # query
                write_mat_q8(read_mat(d, d))        # key
                write_mat_q8(read_mat(d, d))        # value
                write_mat_q8(read_mat(d, d))        # output
                o.write(read_vec(d).tobytes())      # ln2_gamma
                write_mat_q8(read_mat(d, ff))       # w_gate
                write_mat_q8(read_mat(d, ff))       # w_up
                write_mat_q8(read_mat(ff, d))       # w_down

    out.replace(dst)
    print(f"Quantized {src} ({src.stat().st_size / 1e6:.2f} MB) -> {dst} ({dst.stat().st_size / 1e6:.2f} MB)")


def main():
    p = argparse.ArgumentParser(description="Quantize v4 FP32 weights.bin to per-row int8 (-5 format)")
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    args = p.parse_args()
    quantize_file(args.src, args.dst)


if __name__ == "__main__":
    main()
