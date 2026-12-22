"""Cross-runtime checkpoint/logit comparison on CPU, before any Kaggle GPU run."""
import argparse
import subprocess
from pathlib import Path
import numpy as np
import torch
from train_gpu import CompressBridge


def compare(model, checkpoint, probe):
    tokens = [2, 4, 4, 5, 3]
    output = subprocess.check_output([str(probe.resolve()), str(checkpoint.resolve()), *map(str, tokens)], text=True)
    native = np.array([[float(v) for v in row.split()] for row in output.strip().splitlines()])
    with torch.no_grad():
        reference = model(torch.tensor([tokens]))[0].numpy()
    error = np.max(np.abs(native - reference))
    print(f"{checkpoint.name}: max C++/PyTorch logit difference = {error:.9g}")
    np.testing.assert_allclose(native, reference, rtol=1e-4, atol=2e-5)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--probe", type=Path, required=True)
    p.add_argument("--cpp-checkpoint", type=Path, required=True)
    p.add_argument("--gpu-checkpoint", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    for path in (a.cpp_checkpoint, a.gpu_checkpoint):
        compare(CompressBridge.load_cpp(path), path, a.probe)
    model = CompressBridge((17, 8, 2, 2, 16, 8))
    path = a.gpu_checkpoint.parent / "parity_random.bin"
    model.export_cpp(path)
    compare(model, path, a.probe)
