import argparse
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .core import (
    DEFAULT_CONFIG,
    ROOT,
    build_model,
    fingerprint,
    get_tokenizer,
    read_config,
)
from .data import BatchPlan, PackedStories, verify_cache
from .runtime import (
    Runtime,
    forward_loss,
    gpu_status,
    lr_factor,
    optimizer_for,
    tune,
    validate,
)
from .storage import (
    capture_rng,
    export,
    next_name,
    read_checkpoint,
    replace_checkpoint,
    restore_rng,
)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parser(chat=False):
    p = argparse.ArgumentParser(description="Rix training. Defaults to auto-resume.")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--output", type=Path, default=ROOT / "models")
    p.add_argument("--cache", type=Path, default=ROOT / "data/tokenized/tinystories")
    budget = p.add_mutually_exclusive_group()
    budget.add_argument("--tokens", type=positive_int, help="Total input positions for the whole run")
    budget.add_argument(
        "--epochs",
        type=positive_int,
        default=3 if chat else None,
        help="Total training epochs across all sessions (default for chat: 3)",
    )
    p.add_argument("--batch-size", type=int, help="Per-device microbatch, bypasses tuning")
    p.add_argument("--workers", type=int)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--benchmark", action="store_true", help="Probe batches and exit without saving")
    p.add_argument("--try-compile", action="store_true")
    p.add_argument("--stop-after", type=int, help="Pause safely after this many updates in this session")
    p.add_argument("--minutes", type=float, help="Pause and save after this many training minutes")
    p.add_argument("--no-tensorboard", action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--resume", type=Path, nargs="?", const=Path("latest"))
    group.add_argument(
        "--new-run", action="store_true", help="Replace current recovery slot on first save"
    )
    if chat:
        p.add_argument("--base", type=Path, required=True)
        p.add_argument("--messages", type=Path, help="Local JSONL with a messages array")
        p.add_argument("--samples", type=int, default=20000)
        p.add_argument("--learning-rate", type=float, default=0.00005)
    return p


def checkpoint(rt, path, model, optimizer, scheduler, scaler, info):
    states = rt.gather(capture_rng(rt.device))
    if rt.primary:
        replace_checkpoint(
            path,
            dict(
                info,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                scaler=scaler.state_dict(),
                rng=states,
            ),
        )
        rt.log(f"Saved {path} at step {info['step']}")
    rt.barrier()


def update(model, batches, opt, scheduler, scaler, rt, t, amp):
    # Count supervised tokens across all ranks so short answers aren't overweighted.
    if batches[0].ndim == 3:
        weights = torch.stack([(b[:, 1, 1:] != -100).sum() for b in batches])
        weights = weights * rt.world / rt.reduce(weights.sum())
    else:
        weights = [1 / len(batches)] * len(batches)

    for _ in range(10):
        opt.zero_grad(set_to_none=True)
        total = torch.zeros((), device=rt.device)
        for i, (batch, weight) in enumerate(zip(batches, weights)):
            sync = rt.world == 1 or i == len(batches) - 1
            with nullcontext() if sync else model.no_sync():
                loss = forward_loss(model, batch, amp) * weight
                total += loss.detach()
                scaler.scale(loss).backward()
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), t["max_grad_norm"])
        if not (torch.isfinite(total) & torch.isfinite(norm)):
            if not torch.isfinite(total):
                raise FloatingPointError("Nonfinite training loss. Previous checkpoint preserved.")
            if not amp:
                raise FloatingPointError("Nonfinite gradients")
            scaler.update(new_scale=scaler.get_scale() / 2)
            continue
        scaler.step(opt)
        scaler.update()
        scheduler.step()
        return total, norm
    raise FloatingPointError("Repeated gradient overflow")


def plan_training(args, t, train_size, context, saved):
    """Resolve an explicit budget or inherit it on a base-model restart."""
    batch = t["global_batch"]
    if hasattr(args, "base"):
        # prepare_chat already sets the supervised budget from its filtered examples.
        if args.tokens is not None:
            t["target_tokens"] = args.tokens
    else:
        epochs, tokens = args.epochs, args.tokens
        if saved is not None and epochs is None and tokens is None:
            prior = saved["settings"]["training"]
            epochs = prior.get("epochs")
            tokens = prior["target_tokens"]
        if epochs is not None:
            # One global update includes every rank and accumulation microstep.
            # Round once per epoch, keeping the last partial global batch in that epoch.
            t["epochs"] = epochs
            t["target_tokens"] = epochs * train_size * context
            per_epoch = math.ceil(train_size / batch)
            return epochs * per_epoch, per_epoch
        if tokens is not None:
            t["target_tokens"] = tokens
    return math.ceil(t["target_tokens"] / (context * batch)), None


def run(args, rt):
    cfg = read_config(args.config)
    t = cfg["training"]
    seed = t["seed"]
    random.seed(seed)
    torch.manual_seed(seed)
    context = cfg["model"]["max_position_embeddings"]
    workers = cfg["data"]["workers"] if args.workers is None else args.workers
    if workers < 0 or any(
        x is not None and x <= 0 for x in (args.tokens, args.minutes, args.stop_after, args.batch_size)
    ):
        raise ValueError("Invalid worker count, token budget, duration or batch")
    if t["global_batch"] % rt.world:
        raise ValueError("global_batch must divide evenly across devices")
    local = t["global_batch"] // rt.world
    amp = t["fp16"] and rt.cuda
    if hasattr(args, "base"):
        from .chat import prepare_chat

        model, tok, train, val, data_id = prepare_chat(args, cfg)
        stage = "Chat"
    else:
        meta = verify_cache(args.cache)
        if meta["spec"]["vocab_size"] != cfg["model"]["vocab_size"]:
            raise ValueError("Cache vocabulary does not match the configuration")
        tok = get_tokenizer(args.cache / "tokenizer")
        model = build_model(cfg)
        train = PackedStories(args.cache, context)
        val = PackedStories(args.cache, context, "validation")
        data_id = fingerprint(meta)
        stage = "Base"
    slot = args.output / "checkpoints/latest.pt"
    finals = args.output / "final_models"
    source = slot if args.resume in (None, Path("latest")) else args.resume
    if args.resume is not None and not source.is_file():
        raise FileNotFoundError(source)
    if args.resume and slot.exists() and source.resolve() != slot.resolve():
        raise ValueError("A local latest.pt already exists. Use it or choose a separate --output.")
    saved = None
    if source.exists() and not args.new_run and not args.benchmark:
        saved = read_checkpoint(source)
    steps, per_epoch = plan_training(args, t, len(train), context, saved)
    per_update = context * t["global_batch"]
    if per_epoch:
        rt.log(
            f"{t['epochs']} epochs | {len(train):,} packed training blocks | "
            f"{per_epoch:,} updates/epoch | {steps * per_update:,} scheduled input positions"
        )
    rt.log(
        f"{stage} | {sum(p.numel() for p in model.parameters()):,} parameters | "
        f"{rt.world} x {rt.device.type} | {steps:,} steps | {per_update:,} input slots/update"
    )
    settings = {
        "model": cfg["model"],
        "training": t,
        "data": data_id,
        "world": rt.world,
        "precision": "fp16" if amp else "fp32",
        "stage": stage,
        "format": 1,
    }
    identity = fingerprint(settings)
    model.to(rt.device)
    if saved is not None:
        if saved["identity"] != identity:
            raise ValueError(
                "Checkpoint mismatch. Resume with the original epochs or tokens, configuration, "
                "cache and number of workers. Use a separate --output for a new experiment."
            )
        model.load_state_dict(saved.pop("model"))
        name = saved["name"]
        if Path(name).name != name or not name.startswith(f"Rix-42M-{stage}-v"):
            raise ValueError("Invalid checkpoint model name")
        if saved["complete"]:
            if saved["step"] != steps:
                raise ValueError("Invalid completion marker")
            if rt.primary and not (finals / name).exists():
                export(
                    model,
                    tok,
                    finals / name,
                    {
                        k: saved[k]
                        for k in (
                            "settings",
                            "step",
                            "tokens",
                            "metrics",
                            "name",
                            "identity",
                            "complete",
                            "micro",
                            "epochs",
                            "completed_epochs",
                            "steps_per_epoch",
                        )
                        if k in saved
                    },
                )
            rt.log(f"Already complete: {finals / name}")
            rt.barrier()
            return
    else:
        name = next_name(finals, stage)
    dest = finals / name
    if dest.exists() and not args.benchmark:
        raise FileExistsError(dest)
    micro = saved["micro"] if saved else args.batch_size
    compiled = None
    if saved and args.batch_size and args.batch_size != micro:
        raise ValueError("Resume uses the original batch size")
    if micro is None and (rt.cuda or args.benchmark):
        micro, compiled = tune(model, t, rt, context, amp, args.try_compile)
    elif micro is None:
        micro = 1
    elif args.benchmark:
        raise ValueError("Omit --batch-size when benchmarking")
    if micro < 1 or local % micro:
        raise ValueError("Per-device batch must divide global_batch / world_size")
    accum = local // micro
    rt.log(f"Per GPU/CPU {micro}, accumulation {accum}, compiled {compiled is not None}")
    if args.benchmark:
        return
    wrapped = rt.wrap(compiled if compiled is not None else model)
    optimizer = optimizer_for(model, t, rt.cuda)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_factor(s, steps, t))
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=1024)
    start, metrics = 0, {}
    if saved is not None:
        start, metrics = saved["step"], saved["metrics"]
        if not 0 <= start < steps or saved["tokens"] != start * per_update:
            raise ValueError("Inconsistent checkpoint position")
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        restore_rng(saved["rng"][rt.rank], rt.device)
        del saved
        rt.log(f"Resuming at update {start + 1}")
    else:
        torch.manual_seed(seed + rt.rank)

    writer = None
    if rt.primary and not args.no_tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(args.output.parent / "logs" / name), purge_step=start + 1)
    sampler = BatchPlan(train, t, rt.rank, rt.world, micro, start, steps)
    loader = DataLoader(
        train,
        batch_sampler=sampler,
        num_workers=workers,
        pin_memory=rt.cuda,
        generator=torch.Generator().manual_seed(seed),
        persistent_workers=workers > 0,
    )
    stream = iter(loader)
    loss_sum = torch.zeros((), device=rt.device)
    began = last_log = last_save = time.monotonic()
    logged = start
    flags = torch.zeros(2, dtype=torch.int32, device=rt.device)
    try:
        for step in range(start + 1, steps + 1):
            batches = [next(stream).to(rt.device, non_blocking=True) for _ in range(accum)]
            applied_lr = optimizer.param_groups[0]["lr"]
            loss, norm = update(wrapped, batches, optimizer, scheduler, scaler, rt, t, amp)
            loss_sum += loss
            complete = step == steps
            epoch_end = per_epoch is not None and step % per_epoch == 0
            progress = ""
            if per_epoch:
                epoch_index, offset = divmod(step - 1, per_epoch)
                progress = f"Epoch {epoch_index + 1}/{t['epochs']} ({offset + 1}/{per_epoch}) | "
            # Rank zero alone makes clock-based decisions. Every worker takes the same branch.
            if step % 10 == 0 or complete or (args.stop_after and step - start >= args.stop_after):
                if rt.primary:
                    now = time.monotonic()
                    pause = bool(
                        (args.stop_after and step - start >= args.stop_after)
                        or (args.minutes and now - began >= 60 * args.minutes)
                    )
                    flags[0] = int(now - last_save >= t["checkpoint_minutes"] * 60)
                    flags[1] = int(pause)
                if rt.world > 1:
                    torch.distributed.broadcast(flags, 0)
                due, pause = flags.tolist()
            else:
                due = pause = False
            if step % t["log_steps"] == 0 or complete or epoch_end or pause or step == start + 1:
                avg = rt.reduce(loss_sum).item() / (rt.world * (step - logged))
                rate = (step - logged) * per_update / max(1e-6, time.monotonic() - last_log)
                metrics.update(
                    loss=avg,
                    grad_norm=norm.item(),
                    lr=applied_lr,
                    tokens_per_second=rate,
                    eta_minutes=(steps - step) * per_update / rate / 60,
                )
                rt.log(
                    f"{progress}{step}/{steps} | {step * per_update:,} slots | loss {avg:.4f} | "
                    f"lr {metrics['lr']:.3g} | norm {metrics['grad_norm']:.2f} | "
                    f"{rate:,.0f} slots/s | ETA {metrics['eta_minutes']:.1f} min"
                )
                if rt.primary and rt.cuda and (step == start + 1 or step % (5 * t["log_steps"]) == 0):
                    rt.log("GPU index, utilization %, used MiB, capacity MiB", gpu_status())
                loss_sum.zero_()
                logged, last_log = step, time.monotonic()
                if writer:
                    for key in ("loss", "grad_norm", "lr", "tokens_per_second", "eta_minutes"):
                        writer.add_scalar("train/" + key, metrics[key], step)
            if step % t["eval_steps"] == 0 or epoch_end or complete:
                result = validate(model, val, micro, t["eval_batches"], rt, amp)
                metrics.update(result)
                rt.log(progress + "Evaluation", result)
                if writer:
                    for key, value in result.items():
                        writer.add_scalar("eval/" + key, value, step)
            if due or epoch_end or complete or pause:
                info = {
                    "identity": identity,
                    "settings": settings,
                    "step": step,
                    "name": name,
                    "tokens": step * per_update,
                    "micro": micro,
                    "complete": complete,
                    "metrics": metrics,
                }
                if per_epoch:
                    info.update(
                        epochs=t["epochs"], completed_epochs=step // per_epoch, steps_per_epoch=per_epoch
                    )
                checkpoint(rt, slot, model, optimizer, scheduler, scaler, info)
                last_save = time.monotonic()
                if complete and rt.primary:
                    export(model, tok, dest, info)
                    rt.log("Exported", dest)
                if complete or pause:
                    rt.barrier()
                    return
    finally:
        if writer:
            writer.close()


def main(chat=False):
    args = parser(chat).parse_args()
    rt = Runtime(args.cpu)
    try:
        run(args, rt)
    finally:
        rt.close()
