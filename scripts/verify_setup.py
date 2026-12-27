import argparse
import importlib.metadata
import platform

import torch
from rix.core import build_model, read_config

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--require-gpus", type=int, default=0)
    args = p.parse_args()
    print("Python", platform.python_version())
    for name in [
        "torch",
        "transformers",
        "datasets",
        "tokenizers",
        "safetensors",
        "numpy",
        "PyYAML",
        "tensorboard",
    ]:
        print(name, importlib.metadata.version(name))
    if torch.cuda.device_count() < args.require_gpus:
        raise SystemExit("Insufficient CUDA devices. Check the accelerator setting.")
    print("CUDA devices", torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(i, props.name, round(props.total_memory / 2**30, 2), "GiB")
        x = torch.ones(32, 32, dtype=torch.float16, device=f"cuda:{i}")
        assert (x @ x).mean().item() == 32
    model = build_model(read_config())
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("GQA, RoPE, SwiGLU, SDPA", model.config)
