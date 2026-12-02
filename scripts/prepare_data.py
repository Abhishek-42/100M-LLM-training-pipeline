"""
Data Preprocessing & Tokenization Pipeline for ~100M LLM
=========================================================
Target:
  - Dataset: SmolLM-Corpus cosmopedia-v2, middle-school audience
  - Tokenizer: Byte-Pair Encoding (BPE), 16,000 vocabulary
  - Target Context: 512 tokens
  - DataLoaders: Batch size 8, 90/10 train/validation split
"""

import os
import sys
import argparse
import hashlib
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from transformers import PreTrainedTokenizerFast
from tqdm import tqdm

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
TOKENIZER_DIR = PROJECT_ROOT / "models" / "tokenizer"

def load_config():
    with open(PROJECT_ROOT / "configs" / "model_config.yaml", "r") as f:
        return yaml.safe_load(f)

config = load_config()
VOCAB_SIZE = config["model"]["vocab_size"]
CONTEXT_LENGTH = config["model"]["max_position_embeddings"]
BATCH_SIZE = config["training"]["batch_size"]
TARGET_NUM_SAMPLES = 10000  # Approximate 8M-token starting sample; verify actual count


def ensure_dirs():
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)


def is_validation(text):
    return int.from_bytes(hashlib.sha256(text.encode('utf-8')).digest()[:8], 'big') % 10 == 0


def download_or_stream_cosmopedia(num_samples=TARGET_NUM_SAMPLES):
    """
    Stream a shuffled sample of middle-school Cosmopedia documents.
    """
    raw_text_file = PROJECT_ROOT / config['data']['raw_file']
    if raw_text_file.exists() and raw_text_file.stat().st_size > 0:
        print(f"[INFO] Reusing existing dataset: {raw_text_file}. --samples applies only to new downloads.")
        return raw_text_file

    print(f"[INFO] Streaming {num_samples} middle-school Cosmopedia documents...")
    dataset = load_dataset(
        "HuggingFaceTB/smollm-corpus",
        name="cosmopedia-v2",
        split="train",
        streaming=True
    ).shuffle(seed=42, buffer_size=10000)

    count = 0
    temp_file = raw_text_file.with_suffix('.txt.partial')
    if temp_file.exists():
        raise FileExistsError(f"Partial download exists at {temp_file}; inspect or remove it before retrying.")
    with open(temp_file, "x", encoding="utf-8") as f:
        for item in tqdm(dataset, total=num_samples, desc="Streaming Cosmopedia"):
            if item.get('audience') != 'middle_school_students':
                continue
            text = " ".join(item.get("text", "").split())
            if len(text) > 50:  # Skip empty or negligible lines
                f.write(text + "\n<|endoftext|>\n")
                count += 1
                if count >= num_samples:
                    break

    if count != num_samples:
        raise RuntimeError(f"Only {count} documents obtained; partial data is at {temp_file}")
    temp_file.rename(raw_text_file)
    print(f"[SUCCESS] Downloaded and cached {count} documents to {raw_text_file}")
    return raw_text_file


def train_bpe_tokenizer(raw_text_file, vocab_size=VOCAB_SIZE, force_retrain=False):
    """
    Trains a Byte-Level BPE tokenizer (GPT-2 style) with specified vocab size.
    """
    tokenizer_file = TOKENIZER_DIR / "tokenizer.json"
    if tokenizer_file.exists() and not force_retrain:
        print(f"[INFO] Using existing tokenizer from {tokenizer_file}")
        fast_tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=str(tokenizer_file),
            bos_token="<|endoftext|>",
            eos_token="<|endoftext|>",
            unk_token="<unk>",
            pad_token="<pad>"
        )
        return fast_tokenizer

    if tokenizer_file.exists() and force_retrain:
        raise FileExistsError(f"Move the existing tokenizer directory before retraining: {TOKENIZER_DIR}")

    print(f"[INFO] Training Byte-Level BPE Tokenizer (vocab_size={vocab_size})...")
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()

    special_tokens = ["<pad>", "<unk>", "<|endoftext|>"]
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=special_tokens,
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=True
    )

    def text_iterator():
        with open(raw_text_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip() and line.strip() != '<|endoftext|>' and not is_validation(line.strip()):
                    yield line

    tokenizer.train_from_iterator(text_iterator(), trainer=trainer)
    tokenizer.save(str(tokenizer_file))

    # Wrap into Hugging Face fast tokenizer
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(tokenizer_file),
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        unk_token="<unk>",
        pad_token="<pad>"
    )
    fast_tokenizer.save_pretrained(str(TOKENIZER_DIR))
    print(f"[SUCCESS] Tokenizer trained and saved to {TOKENIZER_DIR}")
    return fast_tokenizer


class TextChunkDataset(Dataset):
    """
    Splits token stream into fixed-size context chunks (e.g., 512 tokens).
    Prepares input_ids and labels for causal language modeling.
    """
    def __init__(self, token_ids, max_length=CONTEXT_LENGTH):
        self.max_length = max_length
        # Chunk tokens into sequences of max_length
        num_chunks = len(token_ids) // max_length
        self.chunks = [
            token_ids[i * max_length : (i + 1) * max_length]
            for i in range(num_chunks)
        ]

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        chunk = self.chunks[idx]
        x = torch.tensor(chunk, dtype=torch.long)
        # In causal LM, labels are typically equal to input_ids (shifted in loss calc)
        return {
            "input_ids": x,
            "labels": x.clone()
        }


def prepare_dataloaders(raw_text_file, tokenizer, max_length=CONTEXT_LENGTH, batch_size=BATCH_SIZE):
    """
    Tokenizes raw text, creates fixed chunks, and splits 90/10 into PyTorch DataLoaders.
    """
    print(f"[INFO] Tokenizing text data into {max_length}-token sequences...")
    train_tokens, val_tokens = [], []
    eos_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    with open(raw_text_file, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Tokenizing"):
            text = line.strip()
            if not text:
                continue

            # The downloader writes one explicit delimiter after each story.
            # Keep that delimiter as the only EOS token for the story.
            if text == "<|endoftext|>":
                continue
            target = val_tokens if is_validation(text) else train_tokens
            target.extend(tokenizer.encode(text, add_special_tokens=False))
            target.append(eos_token_id)

    print(f"[INFO] Tokens: {len(train_tokens):,} train, {len(val_tokens):,} validation")
    train_dataset = TextChunkDataset(train_tokens, max_length=max_length)
    val_dataset = TextChunkDataset(val_tokens, max_length=max_length)
    if not len(train_dataset) or not len(val_dataset):
        raise ValueError('Not enough data for train and validation chunks.')

    print(f"[INFO] Train chunks: {len(train_dataset):,} | Validation chunks: {len(val_dataset):,}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader


def test_and_verify(tokenizer, train_loader):
    """
    Verifies tokenization with sample strings, inspects token IDs,
    decodes them back to text, and inspects DataLoader batches.
    """
    print("\n" + "=" * 60)
    print("  VERIFICATION & SANITY CHECKS")
    print("=" * 60)

    # 1. Test encoding/decoding on sample text
    sample_sentence = "Once upon a time, a little puppy found a shiny red ball in the garden."
    encoded = tokenizer(sample_sentence)
    tokens = encoded["input_ids"]
    decoded = tokenizer.decode(tokens)

    print(f"\n[SAMPLE TEST]")
    print(f"  Original Text : '{sample_sentence}'")
    print(f"  Token IDs     : {tokens}")
    print(f"  Token Count   : {len(tokens)}")
    print(f"  Decoded Text  : '{decoded}'")
    assert decoded.strip() == sample_sentence.strip(), "Decoded text doesn't match original!"
    print("  Status        : [MATCH] Perfect reconstruction!")

    # 2. Inspect a DataLoader batch
    first_batch = next(iter(train_loader))
    input_ids = first_batch["input_ids"]
    labels = first_batch["labels"]

    print(f"\n[DATALOADER BATCH TEST]")
    print(f"  Batch Input Shape : {input_ids.shape} (Expected: [{BATCH_SIZE}, {CONTEXT_LENGTH}])")
    print(f"  Batch Labels Shape: {labels.shape}")
    print(f"  First 10 tokens   : {input_ids[0][:10].tolist()}")
    print(f"  Decoded excerpt   : '{tokenizer.decode(input_ids[0][:20].tolist())}...'")
    print("\n[SUCCESS] Pipeline is fully functional and ready for training!")


def main():
    parser = argparse.ArgumentParser(description="Cosmopedia data and BPE tokenizer")
    parser.add_argument("--samples", "-s", type=int, default=TARGET_NUM_SAMPLES,
                        help=f"Number of documents to stream (default: {TARGET_NUM_SAMPLES})")
    parser.add_argument("--retrain-tokenizer", action="store_true",
                        help="Force retraining of the 16k BPE tokenizer on the new dataset")
    args = parser.parse_args()
    if args.samples < 2:
        parser.error('--samples must be at least 2')

    print("+" * 60)
    print("  Cosmopedia Pipeline & BPE Tokenizer Setup")
    print("+" * 60)

    ensure_dirs()
    raw_file = download_or_stream_cosmopedia(num_samples=args.samples)

    # 2. Train or Load Tokenizer
    tokenizer = train_bpe_tokenizer(raw_file, vocab_size=VOCAB_SIZE, force_retrain=args.retrain_tokenizer)

    # 3. Create DataLoaders
    train_loader, val_loader = prepare_dataloaders(raw_file, tokenizer)

    # 4. Verify & Sample Output
    test_and_verify(tokenizer, train_loader)


if __name__ == "__main__":
    main()
