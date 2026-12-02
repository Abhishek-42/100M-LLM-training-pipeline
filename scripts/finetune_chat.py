"""Fine-tune Rix on short user/assistant conversations."""
import argparse
import math
import random
import sys
from pathlib import Path

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedTokenizerFast, get_cosine_schedule_with_warmup
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.train import load_config, setup_model


def encode_conversation(messages, tokenizer, max_length):
    """Train on assistant text and EOS; user text supplies context only."""
    ids, labels = [], []
    if not isinstance(messages, list):
        return None
    for message in messages:
        if not isinstance(message, dict):
            return None
        role, content = message.get('role'), message.get('content')
        if role not in ('user', 'assistant') or not isinstance(content, str) or not content.strip():
            continue
        prefix = tokenizer.encode(('User: ' if role == 'user' else 'Assistant: '), add_special_tokens=False)
        body = tokenizer.encode(content.strip() + '\n', add_special_tokens=False)
        ids.extend(prefix + body)
        labels.extend([-100] * len(prefix) + (body if role == 'assistant' else [-100] * len(body)))
    if not ids or not any(x != -100 for x in labels):
        return None
    # Skip long examples rather than silently training on a truncated answer.
    ids.append(tokenizer.eos_token_id)
    labels.append(tokenizer.eos_token_id if labels[-1] != -100 else -100)
    if len(ids) > max_length:
        return None
    return {'input_ids': ids, 'labels': labels}


class Conversations(Dataset):
    def __init__(self, rows, tokenizer, max_length):
        self.items = []
        for row in tqdm(rows, desc='Encoding conversations'):
            item = encode_conversation(row.get('messages'), tokenizer, max_length)
            if item is not None:
                self.items.append(item)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def collate(items, pad_id):
    length = max(len(item['input_ids']) for item in items)
    return {key: torch.tensor([item[key] + [pad_id if key == 'input_ids' else -100] * (length - len(item[key])) for item in items], dtype=torch.long) for key in ('input_ids', 'labels')} | {
        'attention_mask': torch.tensor([[1] * len(item['input_ids']) + [0] * (length - len(item['input_ids'])) for item in items], dtype=torch.long)
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, help='Path to the trained base model checkpoint')
    p.add_argument('--tokenizer', default=str(ROOT / 'models/tokenizer'))
    p.add_argument('--dataset', default='HuggingFaceTB/smol-smoltalk', help='Hugging Face dataset with a messages column')
    p.add_argument('--samples', type=int, default=20000)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--learning-rate', type=float, default=5e-5)
    p.add_argument('--output', default=str(ROOT / 'models/checkpoints/chat'))
    args = p.parse_args()
    if min(args.samples, args.epochs, args.batch_size) < 1 or args.learning_rate <= 0:
        p.error('samples, epochs, batch size, and learning rate must be positive')
    if not (Path(args.tokenizer) / 'tokenizer.json').is_file():
        p.error('tokenizer.json is missing. Copy the exact tokenizer used for the base checkpoint from Kaggle.')
    if not Path(args.checkpoint).is_file():
        p.error(f'checkpoint not found: {args.checkpoint}')
    tokenizer = PreTrainedTokenizerFast.from_pretrained(args.tokenizer)
    if tokenizer.pad_token_id is None or tokenizer.eos_token_id is None:
        p.error('tokenizer must define pad and EOS tokens')
    config = load_config()
    model = setup_model(config, tokenizer)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(state.get('model_state_dict', state), strict=True)
    torch.manual_seed(42)
    random.seed(42)
    data = load_dataset(args.dataset, split='train').shuffle(seed=42)
    data = data.select(range(min(args.samples, len(data))))
    dataset = Conversations(data, tokenizer, config['model']['max_position_embeddings'])
    if len(dataset) < 2:
        raise ValueError('Not enough usable conversations after filtering; check the dataset messages format and context limit.')
    indices = list(range(len(dataset)))
    random.shuffle(indices)
    val_size = max(1, len(indices) // 10)
    train = torch.utils.data.Subset(dataset, indices[val_size:])
    val = torch.utils.data.Subset(dataset, indices[:val_size])
    make_batch = lambda items: collate(items, tokenizer.pad_token_id)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=make_batch)
    val_loader = DataLoader(val, batch_size=args.batch_size, collate_fn=make_batch)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    if device.type == 'cuda' and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    print(f'[INFO] Device: {device}; GPUs: {torch.cuda.device_count() if device.type == "cuda" else 0}; train: {len(train)}; validation: {len(val)}')
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    total = len(train_loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total * 0.05), total)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    best = math.inf
    for epoch in range(args.epochs):
        model.train()
        for batch in tqdm(train_loader, desc=f'Epoch {epoch + 1}/{args.epochs}'):
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
                logits = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask']).logits
                loss = torch.nn.functional.cross_entropy(
                    logits[:, :-1, :].reshape(-1, logits.size(-1)).float(),
                    batch['labels'][:, 1:].reshape(-1), ignore_index=-100,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                scheduler.step()
        model.eval()
        total_loss, total_tokens = 0.0, 0
        with torch.no_grad():
            # Evaluate one example at a time for exact per-token weighting.
            for item in val:
                batch = {k: v.to(device) for k, v in make_batch([item]).items()}
                count = (batch['labels'][:, 1:] != -100).sum().item()
                if count:
                    total_loss += model(**batch).loss.mean().item() * count
                    total_tokens += count
        if not total_tokens:
            raise ValueError('Validation set contains no assistant response tokens.')
        score = total_loss / total_tokens
        print(f'[INFO] Epoch {epoch + 1}: validation loss {score:.4f}')
        base = model.module if isinstance(model, torch.nn.DataParallel) else model
        if score < best:
            best = score
            torch.save(base.state_dict(), output / 'best_model.pt')
            tokenizer.save_pretrained(output / 'tokenizer')
            print(f'[INFO] Saved best model to {output / "best_model.pt"}')
    torch.save(base.state_dict(), output / 'final_model.pt')
    print(f'[INFO] Saved final model to {output / "final_model.pt"}')


if __name__ == '__main__':
    main()
