# Rix-100M

Rix is a GPT-style language model training project. The current configuration builds a model of approximately **97.7 million parameters**, trained from scratch on a subset of SmolLM-Corpus. The earlier 17M model has a different architecture and cannot be resumed with this configuration.

Pretraining teaches text continuation. Conversation fine-tuning is a separate stage; neither stage guarantees factual or assistant-quality answers. Long-term memory requires an application that stores and supplies relevant conversation context.

## Model and training settings

| Setting | Current value |
| --- | --- |
| Architecture | Decoder-only GPT-style Transformer |
| Vocabulary | 16,000-token byte-level BPE |
| Layers / hidden size / heads | 12 / 768 / 12 |
| Context window | 512 tokens |
| Dataset | `HuggingFaceTB/smollm-corpus`, `cosmopedia-v2`, filtered to `middle_school_students` |
| Data split | Approximately 90% training and 10% validation, by document |
| Default global micro-batch | 8 sequences across all GPUs |
| Default gradient accumulation | 4 steps; effective batch size 32 |
| Optimizer | AdamW with cosine learning-rate schedule |
| GPU | CUDA when available; multiple visible GPUs are used automatically |
| Periodic checkpoints | Every 2,000 optimizer steps |

The number of documents is not the number of tokens. Preparation prints the actual training and validation token counts. GPU memory use and training time must be measured on the target hardware.

## Command reference

Run these commands from the project root, the directory containing `scripts/` and `configs/`. In a Kaggle notebook, put `!` before a shell command, for example `!python scripts/train.py --epochs 10`. Notebook Python code, such as `import torch`, does not use `!`.

### 1. Set up the environment

On Windows PowerShell, create and activate a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\activate
```

Install a CUDA-enabled PyTorch build appropriate for your system, then install the project dependencies. For the CUDA 12.4 build shown in the original setup:

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

On Kaggle, select a GPU accelerator in notebook settings. Check the environment and available GPUs:

```bash
python scripts/verify_setup.py
nvidia-smi
```

Or check PyTorch from a notebook cell:

```python
import torch
print('CUDA available:', torch.cuda.is_available())
print('GPU count:', torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i))
```

The trainer prints `[INFO] Using device: cuda` when it selects CUDA. With two GPUs it also prints a multi-GPU message. A warning from another library about CUDA does not by itself establish whether PyTorch can use the GPU.

### 2. Prepare the dataset and tokenizer

Enable internet access if using Kaggle, then stream a starting sample of 10,000 documents:

```bash
python scripts/prepare_data.py --samples 10000
```

The script filters for `middle_school_students`, saves the text at `data/raw/cosmopedia_middle_school.txt`, creates or reuses the tokenizer in `models/tokenizer/`, and prints token and chunk counts. Change `--samples` to request a different document count **when downloading a new dataset**. If the completed data file already exists, it is reused and `--samples` does not change it.

If a download is interrupted, the `.partial` file is retained. Inspect it and move or delete it before trying a fresh download. To create a new dataset sample, first move the existing completed data file elsewhere.

The script reuses an existing tokenizer by default. To train a new tokenizer, first move the **entire existing tokenizer folder** to a safe location, then run:

```bash
python scripts/prepare_data.py --samples 10000 --retrain-tokenizer
```

Keep each trained model and its exact tokenizer together. Replacing a tokenizer can make existing model weights produce incorrect output even if their vocabulary sizes match.

### 3. Check and benchmark before a long run

Run the five-step check with the intended total epoch count:

```bash
python scripts/train.py --epochs 10 --verify
```

For two T4s, compare the default settings with a larger global micro-batch while keeping the effective batch size at 32:

```bash
python scripts/train.py --epochs 10 --batch-size 16 --accumulation 2 --verify
```

The progress display reports batches per second. Compare settings on the same hardware and data; multiply batches per second by the global batch size and 512 to approximate input tokens per second. `--verify` performs five optimizer steps and stops without saving a trained model. Monitor memory with `nvidia-smi`; if a run runs out of memory, choose a smaller batch. High VRAM usage alone does not guarantee better speed.

These checks do not guarantee that a full run will finish within a Kaggle session or a 24-hour budget. Estimate active training time from the printed training-token count, selected epochs, and measured tokens per second; allow additional time for validation, data loading, and checkpoint saves.

### 4. Start training

Choose the number of epochs in the command:

```bash
python scripts/train.py --epochs 10
```

For a run with custom batch settings:

```bash
python scripts/train.py --epochs 10 --batch-size 16 --accumulation 2
```

Both commands start a new model from random weights. The trainer prints a run ID and automatically uses multiple visible CUDA GPUs. A larger batch is not guaranteed to be faster: compare it with the five-step check. The model is much larger than Rix-17M, so the old 4 GB VRAM estimate does not apply.

Validation runs every 250 optimizer steps. The best observed validation weights are saved in the run folder. Monitor validation loss: if it stops improving or rises, more epochs may not help. The best epoch cannot be known before measuring it.

### 5. Resume an interrupted run

To resume the most recently saved periodic checkpoint:

```bash
python scripts/train.py --epochs 10 --resume
```

To select a specific run and checkpoint, replace the example ID and step with your own:

```bash
python scripts/train.py --epochs 10 --resume models/checkpoints/rix-100m/a1b2c3d4e5/checkpoint_step_2000.pt
```

Use the same epoch count, dataset, tokenizer, configuration, GPU count, batch size, and accumulation settings as the original run. For example, if you started with custom batch settings, include them again:

```bash
python scripts/train.py --epochs 10 --batch-size 16 --accumulation 2 --resume
```

Resume checks these inputs and restores the saved data position and random state. Exact results can still differ across hardware or library versions. `--resume` selects the most recently modified periodic checkpoint across runs; use an explicit path when multiple experiments exist. It cannot resume until a periodic checkpoint has been saved.

On Kaggle, keep or save the checkpoint folder, raw data, and tokenizer together so they are available to the next session. The checkpoint interval is 2,000 **optimizer steps**, not batches or epochs. A session that ends before the first save has no periodic checkpoint to resume.

Each run keeps the latest two recovery checkpoints. Once a new checkpoint is saved successfully, older recovery checkpoints in that run are deleted. `best_model.pt` is maintained separately and replaced when validation improves.

With `--resume` (without a path), if the newest checkpoint cannot be read, the trainer tries an earlier checkpoint from the same run. A dataset, tokenizer, configuration, epoch, or GPU-count mismatch stops resume rather than falling back to a different run. Supplying a checkpoint path explicitly attempts only that file. Keep your dataset, tokenizer, and checkpoints backed up outside the Kaggle session.

### 6. Find models and checkpoints

| Location | Contents |
| --- | --- |
| `models/checkpoints/rix-100m/<run-id>/checkpoint_step_<step>.pt` | Periodic model, optimizer, scheduler, scaler, and recovery state |
| `models/checkpoints/rix-100m/<run-id>/best_model.pt` | Weights with the lowest observed validation loss in that run |
| `models/checkpoints/rix-100m/<run-id>/tokenizer/` | Tokenizer saved with the best weights |
| `models/final_models/100M<epochs>ep_model<run-id>.pt` | Completed model checkpoint |
| `models/final_models/100M<epochs>ep_model<run-id>-HF/` | Hugging Face model export and matching tokenizer |
| `logs/` | TensorBoard training logs |

The final name includes a random run ID, for example `100M10ep_modela1b2c3d4e5.pt`. Use the ID printed by your own run; the ID in the examples is a placeholder. Model checkpoints, final-model files, data, and logs are ignored by Git. Save them separately from the repository.

List files on Kaggle/Linux:

```bash
ls -lh models/final_models
ls -lh models/checkpoints/rix-100m
```

In Windows PowerShell:

```powershell
Get-ChildItem models\final_models
Get-ChildItem models\checkpoints\rix-100m -Recurse
```

### 7. Generate text

Make sure `models/tokenizer/` contains the **exact tokenizer used to train the model**. Replace the example filename with the actual file printed by your run:

```bash
python scripts/generate.py --checkpoint models/final_models/100M10ep_modela1b2c3d4e5.pt --tokens 120 --temp 0.7 "The sun is"
```

To try the best validation weights instead, use the appropriate run ID:

```bash
python scripts/generate.py --checkpoint models/checkpoints/rix-100m/a1b2c3d4e5/best_model.pt --tokens 120 --temp 0.7 "The sun is"
```

`--tokens` controls the maximum number of new tokens, `--temp` controls sampling temperature, and `--top_k` changes the sampling cutoff. The prompt plus generated tokens must fit the model's 512-token context. A model without conversation fine-tuning will normally continue text rather than answer like an assistant.

### 8. Fine-tune for conversation

The fine-tuning script downloads `HuggingFaceTB/smol-smoltalk`, selects up to 20,000 examples, and skips conversations exceeding the context limit. It needs the base model and its exact tokenizer:

```bash
python scripts/finetune_chat.py --checkpoint models/final_models/100M10ep_modela1b2c3d4e5.pt
```

Change the sample count, epochs, batch size, or learning rate if needed:

```bash
python scripts/finetune_chat.py --checkpoint models/final_models/100M10ep_modela1b2c3d4e5.pt --samples 20000 --epochs 3 --batch-size 8 --learning-rate 0.00005
```

By default, the best and final fine-tuned weights are written to `models/checkpoints/chat/`; use `--output` to choose a separate folder for each experiment. Existing files in that output folder may be overwritten. The fine-tuning script does not resume an interrupted run. It saves the tokenizer with the best weights, but `generate.py` reads its tokenizer from `models/tokenizer/`, so ensure that folder contains the matching tokenizer.

For a prompt with the same user/assistant layout, a PowerShell example is:

```powershell
$chatPrompt = "User: Hello!`nAssistant: "
python scripts/generate.py --checkpoint models/checkpoints/chat/best_model.pt --tokens 80 $chatPrompt
```

This is a text-generation example, not a persistent chat interface. Conversation history must be supplied in the prompt and kept within the context limit.

### 9. Monitor and inspect

Start TensorBoard in a terminal and open the address printed by the command:

```bash
tensorboard --logdir logs
```

For the full options supported by each script:

```bash
python scripts/prepare_data.py --help
python scripts/train.py --help
python scripts/finetune_chat.py --help
python scripts/generate.py --help
```

`scripts/model_from_scratch.py` is a separate educational 17M simulation with random data, not the current 100M training pipeline. `scripts/research_feedback.py` produces simulated metrics. The older `scripts/evaluate_model.py` expects FineWeb file names and is not yet adapted to the current Cosmopedia dataset; use the training validation loss and prompt tests for the current workflow.
