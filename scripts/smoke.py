"""Short, isolated 42M training, restart and export check. Launch once with torchrun for DDP."""

import argparse
import json
import tempfile
from pathlib import Path

import torch
import yaml
from rix.core import ROOT, load_model, read_config
from rix.runtime import Runtime
from rix.storage import read_checkpoint
from rix.trainer import parser, run


def check(rt, cache, base, batch):
    config = read_config()
    config["training"].update(global_batch=2 * rt.world * batch, eval_batches=1, log_steps=1)
    config["data"]["workers"] = 0
    settings = base / "pilot.yaml"
    if rt.primary:
        settings.write_text(yaml.safe_dump(config))
    rt.barrier()
    common = [
        "--output",
        str(base / "models"),
        "--config",
        str(settings),
        "--cache",
        str(cache),
        "--batch-size",
        str(batch),
        "--tokens",
        str(2 * config["training"]["global_batch"] * 512),
    ]
    run(parser().parse_args(common + ["--stop-after", "1"]), rt)
    run(parser().parse_args(common), rt)
    if rt.primary:
        slot = base / "models/checkpoints/latest.pt"
        state = read_checkpoint(slot)
        assert state["step"] == 2 and state["complete"] and len(state["rng"]) == rt.world
        assert list(slot.parent.iterdir()) == [slot]
        folder = base / "models/final_models" / state["name"]
        del state
        model, tok = load_model(folder, rt.device)
        ids = torch.tensor([[tok.bos_token_id] + tok.encode("Once upon a time")], device=rt.device)
        with torch.inference_mode():
            tokens = model.generate(
                ids, max_new_tokens=8, use_cache=True, attention_mask=torch.ones_like(ids)
            )
        assert tokens.shape[-1] > ids.shape[-1]
        print(
            json.dumps(
                {
                    "workers": rt.world,
                    "device": str(rt.device),
                    "checkpoint_bytes": slot.stat().st_size,
                    "weights_bytes": (folder / "model.safetensors").stat().st_size,
                    "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if rt.cuda else None,
                    "result": "resume, validation, export and generation passed",
                },
                indent=2,
            )
        )
    rt.barrier()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=ROOT / "data/tokenized/tinystories")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    runtime = Runtime(args.cpu)
    try:
        with tempfile.TemporaryDirectory() as directory:
            shared = Path(runtime.gather(directory)[0])
            check(runtime, args.cache, shared, args.batch_size)
    finally:
        runtime.close()
