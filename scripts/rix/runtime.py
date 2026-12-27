"""One process per GPU. Single-process CPU and Gloo also work for verification."""

import gc
import math
import os
import subprocess
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .storage import capture_rng, restore_rng


class Runtime:
    def __init__(self, cpu=False):
        self.world = int(os.getenv("WORLD_SIZE", "1"))
        self.rank = int(os.getenv("RANK", "0"))
        local = int(os.getenv("LOCAL_RANK", "0"))
        self.cuda = not cpu and torch.cuda.is_available()
        self.device = torch.device("cuda", local) if self.cuda else torch.device("cpu")
        if self.cuda:
            torch.cuda.set_device(self.device)
        else:
            torch.set_num_threads(min(4, torch.get_num_threads()))
        if self.world > 1 and not dist.is_initialized():
            dist.init_process_group("nccl" if self.cuda and dist.is_nccl_available() else "gloo")
        self.primary = self.rank == 0

    def wrap(self, model):
        if self.world == 1:
            return model
        return DDP(
            model,
            device_ids=[self.device.index] if self.cuda else None,
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
        )

    def reduce(self, tensor, op=dist.ReduceOp.SUM):
        if self.world > 1:
            dist.all_reduce(tensor, op)
        return tensor

    def gather(self, obj):
        if self.world == 1:
            return [obj]
        values = [None] * self.world
        dist.all_gather_object(values, obj)
        return values

    def log(self, *args):
        if self.primary:
            print(*args, flush=True)

    def sync(self):
        if self.cuda:
            torch.cuda.synchronize(self.device)

    def barrier(self):
        if self.world > 1:
            dist.barrier()

    def close(self):
        if self.world > 1:
            dist.destroy_process_group()


def gpu_status():
    try:
        return (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                encoding="utf8",
                timeout=3,
            )
            .strip()
            .splitlines()
        )
    except (OSError, subprocess.SubprocessError):
        return []


def optimizer_for(model, t, cuda, probe=False):
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (decay if p.ndim >= 2 else no_decay).append(p)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": t["weight_decay"]},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=0.0 if probe else t["learning_rate"],
        betas=tuple(t["betas"]),
        fused=cuda,
    )


def lr_factor(step, steps, t):
    warm = int(steps * t["warmup_ratio"])
    if step < warm:
        return (step + 1) / warm
    progress = min(1, (step - warm) / max(1, steps - warm - 1))
    return t["min_lr_ratio"] + (1 - t["min_lr_ratio"]) * (1 + math.cos(math.pi * progress)) / 2


def forward_loss(model, batch, amp):
    # Chat batches contain [inputs, masked labels]. Padding is always on the right.
    ids, labels = batch.unbind(1) if batch.ndim == 3 else (batch, batch)
    with torch.autocast(batch.device.type, dtype=torch.float16, enabled=amp):
        return model(input_ids=ids, labels=labels, use_cache=False).loss


def trial(model, t, rt, size, context, amp):
    # No collectives in this region. A rank can OOM without hanging its peers.
    ids = torch.randint(3, model.config.vocab_size, (size, context), device=rt.device)
    opt = optimizer_for(model, t, rt.cuda, probe=True)
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=128)
    if rt.cuda:
        torch.cuda.reset_peak_memory_stats()
    for i in range(6):
        if i == 2:
            rt.sync()
            start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = forward_loss(model, ids, amp)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    rt.sync()
    if not torch.isfinite(loss) or not opt.state:
        return 0.0
    if (
        rt.cuda
        and torch.cuda.max_memory_allocated()
        > 0.90 * torch.cuda.get_device_properties(rt.device).total_memory
    ):
        return 0.0
    return 4 * ids.numel() / (time.perf_counter() - start)


def tune(model, t, rt, context, amp, compile_test):
    """Zero-LR probes keep the same initial weights and do not advance the real optimizer."""
    local = t["global_batch"] // rt.world
    sizes = sorted({v for v in t["candidates"] if v > 0 and local % v == 0})
    if not sizes:
        sizes = [1]
    initial = capture_rng(rt.device)
    best, chosen, compiled = 0.0, None, None
    for size in sizes:
        try:
            speed = trial(model, t, rt, size, context, amp)
        except torch.cuda.OutOfMemoryError:
            speed = 0.0
        finally:
            model.zero_grad(set_to_none=True)
            gc.collect()
            if rt.cuda:
                torch.cuda.empty_cache()
        score = min(rt.gather(speed))
        rt.log(f"Probe batch {size}/device, slowest worker {score:,.0f} tokens/s (0 = skipped)")
        if score > best:
            best, chosen = score, size
    if not chosen:
        raise RuntimeError("No safe batch. Lower training.candidates or context length.")
    if compile_test:
        try:
            compiled = torch.compile(model)
            speed = trial(compiled, t, rt, chosen, context, amp)
        except (RuntimeError, ImportError) as exc:
            rt.log("Compile probe skipped", str(exc)[:200])
            speed = 0.0
        finally:
            model.zero_grad(set_to_none=True)
            gc.collect()
            if rt.cuda:
                torch.cuda.empty_cache()
        if min(rt.gather(speed)) < best * 1.03:
            compiled = None
    restore_rng(initial, rt.device)
    return chosen, compiled


@torch.inference_mode()
def validate(model, data, micro, batches, rt, amp):
    model.eval()
    # Fixed, evenly spaced evaluation examples independent of batch size and GPU count.
    count = min(len(data), batches * 8) if batches else len(data)
    stats = torch.zeros(2, device=rt.device, dtype=torch.float64)
    indices = range(rt.rank, count, rt.world)
    for i in range(0, len(indices), micro):
        batch = torch.stack([data[j * len(data) // count] for j in indices[i : i + micro]]).to(rt.device)
        labels = batch[:, 1] if batch.ndim == 3 else batch
        weight = (labels[:, 1:] != -100).sum()
        stats[0] += forward_loss(model, batch, amp).double() * weight
        stats[1] += weight
    rt.reduce(stats)
    model.train()
    loss = (stats[0] / stats[1]).item()
    if not math.isfinite(loss):
        raise FloatingPointError("Non-finite validation loss")
    return {
        "validation_loss": loss,
        "perplexity": math.exp(min(loss, 80)),
        "evaluated_tokens": int(stats[1].item()),
    }
