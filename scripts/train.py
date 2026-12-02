"""
LLM Training Loop for Rix-17M
=========================================================
Trains the language model on the prepared dataset using settings
optimized for a 4GB VRAM GPU (RTX 3050). Includes TensorBoard,
progress bars, auto-resume checkpointing, and validation tracking.
"""

import os
import sys
import math
import hashlib
import json
import secrets
import copy
import pickle
import zipfile
import yaml
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
from transformers import get_cosine_schedule_with_warmup

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import our data pipeline
from scripts.prepare_data import prepare_dataloaders, RAW_DATA_DIR, TOKENIZER_DIR
CONFIG_PATH = PROJECT_ROOT / "configs" / "model_config.yaml"
CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints" / "rix-100m"
LOG_DIR = PROJECT_ROOT / "logs"
FINAL_DIR = PROJECT_ROOT / "models" / "final_models"


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_torch_save(value, path):
    """Write beside the destination, then replace it only after a complete save."""
    temporary = path.with_name(path.name + '.partial')
    torch.save(value, temporary)
    temporary.replace(path)


def load_recovery_checkpoint(path, identity, legacy_identity, allow_fallback=False):
    """Try older checkpoints from the same run if the latest is unreadable."""
    candidates = [path]
    if allow_fallback:
        latest_step = int(path.stem.removeprefix('checkpoint_step_'))
        candidates.extend(sorted(
            (p for p in path.parent.glob('checkpoint_step_*.pt') if p != path
             and p.stem.removeprefix('checkpoint_step_').isdigit()
             and int(p.stem.removeprefix('checkpoint_step_')) < latest_step),
            key=lambda p: int(p.stem.removeprefix('checkpoint_step_')), reverse=True))
    required = ('identity', 'model_state_dict', 'optimizer_state_dict',
                'scheduler_state_dict', 'scaler_state_dict', 'rng_state',
                'cuda_rng_state', 'step', 'epoch', 'next_batch')
    errors = []
    for candidate in candidates:
        try:
            state = torch.load(candidate, map_location='cpu', weights_only=False)
            if not isinstance(state, dict) or any(key not in state for key in required):
                raise ValueError('required recovery state is missing')
        except (OSError, EOFError, RuntimeError, ValueError, KeyError, TypeError, ImportError, AttributeError, IndexError, OverflowError, pickle.UnpicklingError, zipfile.BadZipFile) as exc:
            errors.append(f'{candidate.name}: {exc}')
            print(f'[WARNING] Cannot read checkpoint {candidate}: {exc}')
            continue
        if state['identity'] not in (identity, legacy_identity):
            raise ValueError('Checkpoint does not match the current dataset, tokenizer, configuration, epochs, or GPU count.')
        if candidate != path:
            print(f'[WARNING] Falling back to earlier checkpoint: {candidate}')
        return candidate, state
    raise RuntimeError('No readable recovery checkpoint found in this run: ' + '; '.join(errors))

def load_config():
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)

def setup_model(config, tokenizer):
    print("[INFO] Initializing GPT-2 architecture...")
    model_cfg = config["model"]
    
    # Use tokenizer's actual IDs
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    eos_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    bos_token_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else eos_token_id
    
    hf_config = GPT2Config(
        vocab_size=tokenizer.vocab_size,
        n_embd=model_cfg["hidden_size"],
        n_layer=model_cfg["num_hidden_layers"],
        n_head=model_cfg["num_attention_heads"],
        n_inner=model_cfg["intermediate_size"],
        n_positions=model_cfg["max_position_embeddings"],
        resid_pdrop=model_cfg.get("dropout", 0.1),
        embd_pdrop=model_cfg.get("dropout", 0.1),
        attn_pdrop=model_cfg.get("dropout", 0.1),
        activation_function=model_cfg.get("activation", "gelu_new"),
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
    )
    
    model = GPT2LMHeadModel(hf_config)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] Model Parameter Count: {num_params / 1e6:.2f} M")
    return model

def unwrap_model(model):
    """Return the underlying Hugging Face model when DataParallel is active."""
    return model.module if isinstance(model, torch.nn.DataParallel) else model

@torch.no_grad()
def evaluate(model, val_loader, device, eval_iters=50):
    """Calculates validation loss without keeping gradients to save VRAM."""
    model.eval()
    losses = []
    
    device_type = "cuda" if "cuda" in str(device) else "cpu"
    
    for idx, batch in enumerate(val_loader):
        if idx >= eval_iters:
            break
        
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        
        # Use autocast for eval to save memory and speed up (only on CUDA)
        if device_type == "cuda":
            with torch.amp.autocast("cuda"):
                outputs = model(input_ids, labels=labels)
        else:
            outputs = model(input_ids, labels=labels)
            
        # DataParallel gathers one loss value from each GPU; use their mean.
        losses.append(outputs.loss.mean().item())
        
    model.train()
    return sum(losses) / len(losses)

def main(epochs, verify_only=False, resume_checkpoint=None, batch_size=None, accumulation=None, resume_latest=False):
    print("+" * 60)
    print("  Initializing Rix-100M Training Pipeline")
    print("+" * 60)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    
    config = load_config()
    train_cfg = config["training"]
    if batch_size is not None:
        train_cfg['batch_size'] = batch_size
    if accumulation is not None:
        train_cfg['gradient_accumulation_steps'] = accumulation
    
    hardware_cfg = config.get("hardware", {})
    device_name = hardware_cfg.get("device", "cuda")
    device = torch.device(device_name if torch.cuda.is_available() else "cpu")
    device_type = "cuda" if "cuda" in str(device) else "cpu"
    print(f"[INFO] Using device: {device}")

    gpu_count = torch.cuda.device_count() if device_type == "cuda" else 0
    multi_gpu_setting = hardware_cfg.get("multi_gpu", "auto")
    use_multi_gpu = multi_gpu_setting in (True, "auto") and gpu_count > 1
    if device_type == "cuda":
        print(f"[INFO] CUDA GPUs detected: {gpu_count}")
    
    if not TOKENIZER_DIR.exists():
        print(f"[ERROR] Tokenizer not found at {TOKENIZER_DIR}. Run prepare_data.py first.")
        sys.exit(1)
        
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(TOKENIZER_DIR))
    
    raw_path = config.get("data", {}).get("raw_file", "data/raw/cosmopedia_middle_school.txt")
    raw_text_file = PROJECT_ROOT / raw_path
    
    if not raw_text_file.exists():
        print(f"[ERROR] Data file not found: {raw_text_file}. Run prepare_data.py first.")
        sys.exit(1)

    identity = {
        'data_sha256': file_hash(raw_text_file),
        'tokenizer_sha256': file_hash(TOKENIZER_DIR / 'tokenizer.json'),
        'config_sha256': hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        'planned_epochs': epochs,
        'gpu_count': gpu_count if use_multi_gpu else min(gpu_count, 1),
    }
    # Checkpoints created before retention was configurable lack this setting.
    legacy_config = copy.deepcopy(config)
    legacy_config.get('checkpointing', {}).pop('save_total_limit', None)
    legacy_identity = dict(identity, config_sha256=hashlib.sha256(
        json.dumps(legacy_config, sort_keys=True).encode()).hexdigest())
    run_id = resume_checkpoint.parent.name if resume_checkpoint else secrets.token_hex(5)
    run_dir = CHECKPOINT_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    final_path = FINAL_DIR / f"100M{epochs}ep_model{run_id}.pt"
    if final_path.exists() and not verify_only:
        raise FileExistsError(f"Completed model already exists: {final_path}")
    print(f"[INFO] Run ID: {run_id}; checkpoints: {run_dir}")
        
    print(f"[INFO] Using dataset: {raw_text_file.name}")
        
    train_loader, val_loader = prepare_dataloaders(
        raw_text_file=raw_text_file,
        tokenizer=tokenizer,
        max_length=config["model"]["max_position_embeddings"],
        batch_size=train_cfg["batch_size"]
    )
    
    model = setup_model(config, tokenizer)
    model.to(device)

    if use_multi_gpu:
        device_ids = list(range(gpu_count))
        model = torch.nn.DataParallel(model, device_ids=device_ids, output_device=device_ids[0])
        print(f"[INFO] Multi-GPU training enabled across GPUs: {device_ids}")
    
    optimizer = AdamW(
        model.parameters(), 
        lr=float(train_cfg["learning_rate"]), 
        weight_decay=float(train_cfg["weight_decay"])
    )
    
    grad_accum_steps = train_cfg["gradient_accumulation_steps"]
    total_steps = math.ceil(len(train_loader) / grad_accum_steps) * epochs
    warmup_steps = train_cfg["warmup_steps"]
    
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    scaler = torch.amp.GradScaler(device_type, enabled=(device_type == "cuda" and train_cfg.get("fp16", True)))

    global_step = 0
    start_epoch = 0
    batch_idx_start = 0
    saved_rng = None
    best_val_loss = float('inf')

    # Resume from checkpoint if requested
    if resume_checkpoint is not None:
        print(f"\n[INFO] Loading checkpoint state from: {resume_checkpoint}")
        resume_checkpoint, ckpt = load_recovery_checkpoint(resume_checkpoint, identity, legacy_identity, resume_latest)
        unwrap_model(model).load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt and hasattr(scaler, "load_state_dict"):
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        if "step" in ckpt:
            global_step = ckpt["step"]
        if "epoch" in ckpt:
            start_epoch = ckpt["epoch"]
            # Calculate where in the epoch we were
            batch_idx_start = ckpt['next_batch']
        saved_rng = ckpt['rng_state'].cpu()
        saved_cuda_rng = [state.cpu() for state in ckpt.get('cuda_rng_state', [])]
        best_val_loss = ckpt.get('best_val_loss', float('inf'))
            
        print(f"[INFO] Successfully resumed! Starting from Step {global_step}, Epoch {start_epoch + 1}")

    # Setup TensorBoard
    tb_writer = SummaryWriter(log_dir=str(LOG_DIR))
    
    print("\n" + "=" * 60)
    print("  TRAINING STARTED")
    print("=" * 60)
    
    model.train()
    save_steps = config.get("checkpointing", {}).get("save_steps", 5000)
    save_total_limit = config.get("checkpointing", {}).get("save_total_limit", 2)
    if not isinstance(save_total_limit, int) or isinstance(save_total_limit, bool) or save_total_limit < 1:
        raise ValueError('checkpointing.save_total_limit must be a positive integer')
    eval_steps = 250  # Evaluate validation loss every 250 steps
    
    for epoch in range(start_epoch, epochs):
        generator = torch.Generator().manual_seed(train_cfg.get('seed', 42) + epoch)
        train_loader.sampler.generator = generator
        train_loader.generator = generator
        epoch_iterator = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", dynamic_ncols=True)
        
        for batch_idx, batch in enumerate(epoch_iterator):
            # Fast-forward if resuming mid-epoch
            if epoch == start_epoch and batch_idx < batch_idx_start:
                continue

            if saved_rng is not None:
                torch.set_rng_state(saved_rng)
                if device_type == 'cuda':
                    torch.cuda.set_rng_state_all(saved_cuda_rng)
                saved_rng = None
                
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            group_start = (batch_idx // grad_accum_steps) * grad_accum_steps
            group_size = min(grad_accum_steps, len(train_loader) - group_start)
            
            if device_type == "cuda" and train_cfg.get("fp16", True):
                with torch.amp.autocast("cuda"):
                    outputs = model(input_ids, labels=labels)
                    loss = outputs.loss.mean() / group_size
            else:
                outputs = model(input_ids, labels=labels)
                loss = outputs.loss.mean() / group_size
            
            scaler.scale(loss).backward()
            
            if (batch_idx + 1) % grad_accum_steps == 0 or (batch_idx + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["max_grad_norm"])
                
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scaler.get_scale() < old_scale:
                    continue
                scheduler.step()
                
                global_step += 1
                actual_loss = loss.item() * group_size
                
                # Update progress bar and TensorBoard
                epoch_iterator.set_postfix({"Loss": f"{actual_loss:.4f}", "LR": f"{scheduler.get_last_lr()[0]:.2e}"})
                tb_writer.add_scalar("Train/Loss", actual_loss, global_step)
                tb_writer.add_scalar("Train/LearningRate", scheduler.get_last_lr()[0], global_step)
                
                # Periodic Validation
                if global_step % eval_steps == 0:
                    val_loss = evaluate(model, val_loader, device)
                    tb_writer.add_scalar("Validation/Loss", val_loss, global_step)
                    print(f"\n[Step {global_step}] Validation Loss: {val_loss:.4f}")
                    if math.isfinite(val_loss) and val_loss < best_val_loss:
                        tokenizer.save_pretrained(str(run_dir / 'tokenizer'))
                        atomic_torch_save(unwrap_model(model).state_dict(), run_dir / 'best_model.pt')
                        best_val_loss = val_loss
                        print(f"[INFO] New best validation model saved to {run_dir / 'best_model.pt'}")
                
                # Periodic Checkpointing
                if global_step % save_steps == 0:
                    ckpt_path = run_dir / f"checkpoint_step_{global_step}.pt"
                    save_dict = {
                        'step': global_step,
                        'epoch': epoch,
                        'next_batch': batch_idx + 1,
                        'planned_epochs': epochs,
                        'identity': identity,
                        'rng_state': torch.get_rng_state(),
                        'cuda_rng_state': torch.cuda.get_rng_state_all() if device_type == 'cuda' else [],
                        'best_val_loss': best_val_loss,
                        'model_state_dict': unwrap_model(model).state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'scheduler_state_dict': scheduler.state_dict(),
                        'loss': actual_loss
                    }
                    if hasattr(scaler, "state_dict"):
                        save_dict['scaler_state_dict'] = scaler.state_dict()
                    atomic_torch_save(save_dict, ckpt_path)
                    print(f"\n[INFO] Checkpoint successfully saved to {ckpt_path.name}")
                    checkpoints = sorted(run_dir.glob('checkpoint_step_*.pt'),
                                         key=lambda path: int(path.stem.split('_')[-1]))
                    for old_checkpoint in checkpoints[:-save_total_limit]:
                        old_checkpoint.unlink()
                        print(f"[INFO] Removed old checkpoint: {old_checkpoint.name}")
                
                if verify_only and global_step >= 5:
                    print("\n[SUCCESS] Verification complete. Stopping early.")
                    tb_writer.close()
                    return
                    
        # Reset batch_idx_start for next epoch
        batch_idx_start = 0

    tb_writer.close()
    
    # Final save (Raw PyTorch Checkpoint)
    save_dict = {
        'step': global_step,
        'epoch': epochs - 1,
        'model_state_dict': unwrap_model(model).state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
    }
    # Final save (Hugging Face Format - Needed for Ollama/GGUF Conversion)
    hf_save_dir = FINAL_DIR / f"100M{epochs}ep_model{run_id}-HF"
    unwrap_model(model).save_pretrained(str(hf_save_dir))
    tokenizer.save_pretrained(str(hf_save_dir))
    atomic_torch_save(save_dict, final_path)
    
    print(f"\n[INFO] Training complete!")
    print(f"  -> Raw PyTorch checkpoint saved to: {final_path}")
    print(f"  -> Hugging Face format (for Ollama conversion) saved to: {hf_save_dir}")

def find_latest_checkpoint():
    """Finds the most recent checkpoint in models/checkpoints/"""
    ckpts = [path for path in CHECKPOINT_DIR.glob("*/checkpoint_step_*.pt")
             if path.stem.removeprefix('checkpoint_step_').isdigit()]
    if not ckpts:
        return None
    # Sort by step number
    return max(ckpts, key=lambda p: p.stat().st_mtime_ns)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, required=True, help='Total number of training epochs')
    parser.add_argument('--batch-size', type=int, help='Global micro-batch across all GPUs')
    parser.add_argument('--accumulation', type=int, help='Gradient accumulation steps')
    parser.add_argument("--verify", action="store_true", help="Run for 5 steps")
    parser.add_argument("--resume", "-r", type=str, nargs="?", const="latest", default=None,
                        help="Resume training from a checkpoint file, or 'latest' for the newest checkpoint")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    if (args.batch_size is not None and args.batch_size < 1) or (args.accumulation is not None and args.accumulation < 1):
        parser.error('--batch-size and --accumulation must be positive')

    # Pass resume path if requested
    resume_path = None
    if args.resume:
        if args.resume == "latest":
            resume_path = find_latest_checkpoint()
            if resume_path is None:
                parser.error('No 100M checkpoint found to resume.')
        else:
            resume_path = Path(args.resume)
            if not resume_path.exists():
                print(f"[ERROR] Specified checkpoint not found: {resume_path}")
                sys.exit(1)

    main(epochs=args.epochs, verify_only=args.verify, resume_checkpoint=resume_path,
         batch_size=args.batch_size, accumulation=args.accumulation, resume_latest=args.resume == 'latest')
