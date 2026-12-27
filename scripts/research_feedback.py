"""Compare a size-matched GPT-2 and Rix on the same batches without touching production state."""

import argparse
import json
import time
from pathlib import Path

import torch
from rix.core import ROOT, build_model, read_config
from rix.data import PackedStories, verify_cache
from rix.runtime import Runtime, optimizer_for, validate
from rix.trainer import update
from transformers import GPT2Config, GPT2LMHeadModel


def compare(args):
    cfg = read_config()
    t, m = cfg["training"], cfg["model"]
    rt = Runtime(args.cpu)
    if rt.world != 1:
        raise ValueError("Run this small paired pilot on one device")
    amp = rt.cuda and t["fp16"]
    length = m["max_position_embeddings"]
    if verify_cache(args.cache)["spec"]["vocab_size"] != m["vocab_size"]:
        raise ValueError("Pilot needs the configured vocabulary")
    train = PackedStories(args.cache, length)
    val = PackedStories(args.cache, length, "validation")
    results = {}
    for name in ["GPT2", "Rix"]:
        torch.manual_seed(t["seed"])
        if name == "GPT2":
            model = GPT2LMHeadModel(
                GPT2Config(
                    vocab_size=m["vocab_size"],
                    n_positions=length,
                    n_embd=m["hidden_size"],
                    n_layer=m["num_hidden_layers"],
                    n_head=m["num_attention_heads"],
                    bos_token_id=1,
                    eos_token_id=2,
                    pad_token_id=0,
                    attn_pdrop=0,
                    resid_pdrop=0,
                    embd_pdrop=0,
                    use_cache=False,
                )
            )
        else:
            model = build_model(cfg)
        model.to(rt.device)
        opt = optimizer_for(model, t, rt.cuda)
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 10))
        scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=1024)
        before = validate(model, val, args.batch_size, 4, rt, amp)
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(t["seed"]))
        rt.sync()
        begin = time.monotonic()
        for step in range(args.steps):
            batch = torch.stack(
                [
                    train[int(order[i % len(train)])]
                    for i in range(step * args.batch_size, (step + 1) * args.batch_size)
                ]
            )
            update(model, [batch.to(rt.device)], opt, scheduler, scaler, rt, t, amp)
        rt.sync()
        elapsed = time.monotonic() - begin
        tokens = args.steps * args.batch_size * length
        results[name] = {
            "params": sum(p.numel() for p in model.parameters()),
            "input_tokens": tokens,
            "tokens_per_second": tokens / elapsed,
            "before": before,
            "after": validate(model, val, args.batch_size, 4, rt, amp),
        }
        del model, opt, scheduler, scaler
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--cache", type=Path, default=ROOT / "data/tokenized/tinystories")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    if args.steps <= 0 or args.batch_size <= 0:
        p.error("Both steps and batch size must be positive")
    compare(args)
