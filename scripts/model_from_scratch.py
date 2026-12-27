"""Inspect the actual training architecture without downloading any weights."""

from rix.core import build_model, read_config

if __name__ == "__main__":
    model = build_model(read_config())
    print(model)
    params = sum(p.numel() for p in model.parameters())
    print(f"{params:,} parameters, {params * 2 / 2**20:.2f} MiB FP16 weights")
