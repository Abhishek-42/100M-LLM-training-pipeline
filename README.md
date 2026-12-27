# Rix-42M

A 41,955,840-parameter English story model trained from scratch with PyTorch and Hugging Face Transformers. The default architecture is a bias-free Llama decoder with 12 layers, width 512, eight query heads, four KV heads, 1,536-wide SwiGLU, RoPE, RMSNorm and tied 8,192-token embeddings. The initial context is **512 tokens including the prompt and continuation**.

## How to train Rix-42M on Kaggle with two T4 GPUs

### 1. Load the training code from GitHub

1. Open [final_model.ipynb](final_model.ipynb) in Kaggle and select **two T4 GPUs**. Enable internet for GitHub, dependencies and TinyStories.
2. Leave `PREVIOUS = None` for a fresh run. Section 1 clones [the training repository](https://github.com/Abhishek-42/100M-LLM-training-pipeline) into `/kaggle/working/Rix`. No source ZIP is needed.
3. Check the commit printed by section 1. Rerunning that cell reuses the checkout. A fresh run in a new session picks up the latest default branch. For recovery the notebook reads `rix-commit.txt` from the previous output and checks out the recorded revision.

If your existing copy of the notebook still asks for a source ZIP, run this extra cell **before section 1** in a fresh session. The older notebook will detect the cloned folder and skip the ZIP step.

```python
!git clone https://github.com/Abhishek-42/100M-LLM-training-pipeline.git /kaggle/working/Rix
```

### 2. Choose a pilot or full training run

For a fresh run, set the **Epochs** field in section 4 before launching section 9. The default is two. For unattended runs without a widget, set the environment variable `RIX_EPOCHS` before section 4 or use the command line below. The notebook reads the field at launch. Changing it during training has no effect.

| Setting | Short pilot | Full training |
|---|---:|---:|
| `SAMPLES` | `10_000` | `None` |
| **Epochs** | `1` | `2` |
| `MINUTES` | `None` | `None` or a time limit |

I recommend the pilot first to verify the GPUs and estimate throughput. **Start the full run in a fresh working directory with `PREVIOUS = None`.** The pilot cache and checkpoint belong to a different dataset and token budget.

For a planned pause, set `MINUTES` to the number of training minutes available. For example, `MINUTES = 180` requests a pause after about three hours of training. Leave time for data preparation, GPU tests, validation, checkpoint writes and saving outputs.

### 3. Run the notebook in order

| Notebook sections | What to check |
|---|---|
| 1–3 · Setup | Section 3 must report two CUDA devices. If it fails, check the accelerator selection before continuing. |
| 4–7 · Data and model | Expect `Fresh run` or `Resume`, the training and validation story counts, the vocabulary size and 41,955,840 model parameters. |
| 8 · GPU check | A fresh run performs two temporary updates on both GPUs, testing checkpoint recovery, validation, export and generation. |
| 9 · Training | The trainer benchmarks per-GPU batch sizes on a fresh run or restores the saved size on resume. Watch loss, throughput, ETA and GPU utilization. |
| 10–12 · Evaluation and download | A completed run evaluates the model, generates a sample and packages the final weights. A paused run skips these steps. |

Section 9 launches both GPUs with one command. You do not need to start a second training process manually.

### 4. Save progress and resume in another session

**Save the notebook outputs before ending the session.** The trainer replaces `latest.pt` about every 30 minutes, at epoch boundaries, at a planned pause and on completion. A checkpoint in a discarded working directory cannot be recovered.

1. Save the output containing `rix-commit.txt`, `models/checkpoints/latest.pt` and `data/tokenized/tinystories/`. Older outputs without a commit file use the current checkout.
2. In a new session, attach the previous output. In **section 1**, point `PREVIOUS` to the directory that contains both `models/` and `data/`. Replace the example input name below with your actual path.

   ```python
   PREVIOUS = Path('/kaggle/input/previous-rix-output')
   ```

3. Keep the same two GPUs, training configuration and `SAMPLES`. Section 9 restores the saved epoch count or legacy token budget. You may change `MINUTES` for the new session.
4. Run the notebook from the top. Check that section 4 prints `Resume` and section 9 reports the next update. If you expected a resume and see the Epochs field, stop before section 9 and check the input path.

### 5. Download the trained model

For the first completed base run, look under `/kaggle/working/` for these files.

| Output | Purpose |
|---|---|
| `Rix-42M-Base-v1.zip` | Download and extract on your laptop for local inference. |
| `models/final_models/Rix-42M-Base-v1/` | Keep the complete model and tokenizer together for future fine-tuning. |
| `models/checkpoints/latest.pt` | Retained training state. Keep the matching token cache with it. |
| `evaluation.json` | Validation metrics, continuation checks and generated samples. |

Keep a copy of each final model you want to retain. The recovery step copies the active checkpoint and cache only. It leaves older final models in their original saved outputs.

## Command-line setup

Use Python 3.11 or 3.12 and a compatible PyTorch build. On Kaggle keep the accelerator-enabled installation. For the laptop install the CUDA build that supports your GPU or use CPU PyTorch. Run commands at the repository root, inside a virtual environment.

```bash
python -m pip install -r requirements.txt
python scripts/verify_setup.py
python scripts/prepare_data.py
python -m torch.distributed.run --standalone --nproc-per-node=2 scripts/smoke.py
python -m torch.distributed.run --standalone --nproc-per-node=2 scripts/train.py --epochs 2
```

For one GPU or CPU use `python scripts/train.py`. A laptop is primarily an inference target. On low-memory hardware use `--batch-size 1 --workers 0` or `--cpu` for a small smoke test. The full training budget is intended for Kaggle.

### Data and curriculum

The [TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories) is pinned to a revision in `configs/model_config.yaml`. Observe its dataset license if redistributing data. Preparation streams validation first, filters empty or highly repetitive text, and removes matches after case, whitespace and punctuation normalization. This catches formatting variants, not all paraphrases. It preserves paragraph boundaries and trains byte BPE using training stories alone. Each story gets BOS and EOS. Dense packing can split stories across blocks and permits attention across story boundaries. Unused final partial blocks are excluded.

The unsigned 16-bit token cache includes the tokenizer, split counts and SHA-256 checksums. Reuse the exact cache across sessions. To prepare a different sample, select a separate directory with `--cache` and use that path for all related commands. A very small pilot may learn fewer than 8,192 tokens. Its weights are for pipeline testing only.

- First 70% of updates sample shuffled story blocks.
- Next 20% mix in approximately 25% extra draws from TinyStories blocks containing temporal or causal markers.
- Last 10% mix roughly 75% ordinary stories, 15% selected stories and 10% simple synthetic examples about object movement, relative ordering, negation and ownership.

Set `training.curriculum: false` for pure TinyStories. The enrichment is experimental. Validate it before crediting it with reasoning improvements. The token budget counts input positions and rounds up to full updates. Repeated passes may be needed depending on the measured corpus size.

### Training controls

From a blank Kaggle notebook, after cloning the repository, installing dependencies and preparing the data in the project root, run one of these cells. Use the same working directory and output location on resume.

```python
!torchrun --standalone --nproc-per-node=2 scripts/train.py --epochs 2
```

Change just the number to choose the total epochs. To continue an existing run, use the saved budget.

```python
!torchrun --standalone --nproc-per-node=2 scripts/train.py --resume
```

One base epoch draws one dataset-sized round of complete packed blocks. The trainer rounds up to full global updates, padding the final batch from the same shuffled epoch. The curriculum may substitute enrichment blocks in later updates. With the default 512-token context and 64-block global batch, updates per epoch equal `ceil(floor(train_tokens / 512) / 64)` across both GPUs combined. Validation and the single rolling checkpoint also run at each epoch boundary.

Choose either `--epochs` or `--tokens`. With neither flag, a fresh terminal run keeps the configured token budget. A base-model resume inherits the original budget and rejects conflicting overrides. For a different training length, start a new run in a separate output directory.

| Option | Effect |
|---|---|
| `--epochs 2` | Total number of epochs across all sessions, including prior progress |
| `--tokens 500000000` | Total planned input positions for the entire run, including prior progress |
| `--batch-size 16` | Per-worker microbatch, bypass tuning. Must divide the global batch divided by worker count |
| `--benchmark` | Probe eligible per-device sizes and exit without writing weights |
| `--try-compile` | Also probe compiled execution on a fresh tuned run. Eager remains the default |
| `--stop-after 250` | Save and pause after 250 more updates |
| `--minutes 60` | Save and pause after approximately 60 training minutes |
| `--resume` | Require a local recovery file. Without this flag an existing slot resumes automatically |
| `--resume PATH` | Read a trusted external checkpoint into an empty output location |
| `--new-run` | Start fresh and replace the active recovery slot at the next successful save |
| `--output PATH` | Choose a models root for an independent experiment |
| `--no-tensorboard` | Disable TensorBoard files. By default use `tensorboard --logdir logs` |

The default update holds 64 × 512 = 32,768 positions across both GPUs. Each T4 benchmarks 8, 16 and 32 sequences using FP16, backward and a zero-learning-rate optimizer step. The slowest worker determines the score. The probe excludes DDP communication and data loading, so measure actual training speed too. DDP synchronizes gradients only at the end of accumulation. Validation uses fixed evenly spaced blocks and globally weighted loss. Training uses AdamW, 2% warmup, cosine decay to 10% of the peak, and gradient clipping. Nonfinite losses abort training. Overflowing gradients cause a retry on the same data at a lower loss scale.

### Recovery and deployment

```text
models/
  checkpoints/latest.pt
  final_models/Rix-42M-Base-v1/
    model.safetensors
    config.json
    generation_config.json
    tokenizer.json
    tokenizer_config.json
    chat_template.jinja
    training_summary.json
```

Rank zero saves every 30 minutes at update boundaries, at the end of each requested base epoch, at a scheduled pause and at completion. It writes a temporary file, syncs it, checks the archive and reloads the recovery state before replacing the previous slot. Allow disk space for **two recovery files during replacement**. Only `latest.pt` is retained. There is no numbered or best-model backup. Avoid simultaneous independent jobs in the same output directory.

The slot holds FP32 weights, optimizer, scheduler, gradient scaler, rank-specific RNG states, configuration, data identity, progress and metrics. Data position is derived from completed updates and a deterministic global permutation. The original config, precision, device count, and cache must match. If a job is interrupted, rerun with the same total budget. CUDA operations can still introduce numerical differences. A completed run is idempotent and can restore a missing export from its final checkpoint. Final weights are the **last** trained weights in FP16, not the optimizer state. Existing final folders are versioned and never deliberately replaced. Earlier GPT-2 weights are incompatible and left untouched.

### Generation, evaluation and comparison

```bash
python scripts/generate.py "Once upon a time" --model models/final_models/Rix-42M-Base-v1 --tokens 100
python scripts/evaluate_model.py --model models/final_models/Rix-42M-Base-v1 --report evaluation.json
python scripts/export.py models/final_models/Rix-42M-Base-v1
python scripts/research_feedback.py --steps 100 --batch-size 4
```

Generation streams tokens using the KV cache. Use `--temperature 0` for greedy decoding, or adjust `--top-k`, `--top-p` and `--repetition-penalty`. Inference needs only the extracted model folder. Evaluation also requires the matching cache. It measures token-weighted loss, perplexity, eight matched continuation preferences, repetition and sample latency. A 32-token copy check covers only the first generated span of each sample. Read the generated samples for grammar and consistency. These small probes cannot establish general reasoning or memorization rates. The research script runs an independent, same-data GPT-2 comparison on one device with no checkpoint writes.

### Later chat fine-tuning

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 scripts/finetune_chat.py --base models/final_models/Rix-42M-Base-v1 --messages conversations.jsonl --epochs 3 --new-run
python scripts/generate.py "Where is my ball?" --model models/final_models/Rix-42M-Chat-v1 --chat
```

Omit `--new-run` on resume. Starting a new stage reuses the single recovery slot while keeping final model folders. If the base recovery slot must also be kept separately, use a separate output root. Each JSONL row contains a `messages` array of objects with `role` (system, user or assistant) and `content`. Without a file the script streams a subset of `HuggingFaceTB/smol-smoltalk`. Full fine-tuning masks everything except assistant responses and end-of-turn tokens. Overlength conversations are excluded. Chat budgets count padded positions. The base model is a text continuation model. Persistent chat memory, longer-context training, LoRA and GGUF conversion are future application work.

### Verification

```bash
python -m pip install pytest nbformat
python -m pytest -q
python scripts/smoke.py --cpu
```

The tests build temporary fixtures without downloading a corpus. The smoke script needs a prepared cache. It runs the actual 42M model and discards test weights after verification.
