"""Assistant-only supervision with the same tokenizer and DDP recovery logic as pretraining."""

import json
import random

import torch

from .core import SPECIAL, digest, fingerprint, load_model


def encode_chat(messages, tok, limit):
    if not isinstance(messages, list):
        return None
    ids, labels = [], []
    for msg in messages:
        role, content = msg.get("role"), msg.get("content")
        if role not in ("user", "assistant", "system") or not isinstance(content, str):
            return None
        if not content.strip() or any(tag in content for tag in SPECIAL):
            return None
        role_id = tok.convert_tokens_to_ids(f"<|{role}|>")
        body = tok.encode(content, add_special_tokens=False) + [
            tok.convert_tokens_to_ids("<|end_turn|>")
        ]
        ids.extend([role_id, *body])
        labels.extend([-100] + (body if role == "assistant" else [-100] * len(body)))
        if len(ids) > limit:
            return None
    if not ids or all(label == -100 for label in labels):
        return None
    return ids, labels


class Chats:
    def __init__(self, rows, limit):
        self.rows, self.limit = rows, limit

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        i = key[1] if isinstance(key, tuple) else key
        ids, labels = self.rows[i]
        pad = self.limit - len(ids)
        return torch.tensor([ids + [0] * pad, labels + [-100] * pad])


def prepare_chat(args, cfg):
    from itertools import islice

    if min(args.samples, args.epochs, args.learning_rate) <= 0:
        raise ValueError("Invalid fine-tuning settings")
    model, tok = load_model(args.base, train=True)
    for k, v in cfg["model"].items():
        if getattr(model.config, k) != v:
            raise ValueError(f"Base config differs in {k}")
    limit, t = model.config.max_position_embeddings, cfg["training"]
    if args.messages:
        with args.messages.open(encoding="utf8") as stream:
            raw = [json.loads(line) for line in islice(stream, args.samples)]
    else:
        from datasets import load_dataset

        raw = load_dataset("HuggingFaceTB/smol-smoltalk", split="train", streaming=True)
        raw = raw.shuffle(seed=t["seed"], buffer_size=5000).take(args.samples)
    examples = {}
    for row in raw:
        result = encode_chat(row.get("messages"), tok, limit)
        if result:
            examples[fingerprint(result)] = result
    rows = list(examples.values())
    if len(rows) < 2:
        raise ValueError("Need at least two unique conversations fitting the context")
    random.Random(t["seed"]).shuffle(rows)
    n = max(1, len(rows) // 10)
    print(f"Using {len(rows) - n} training and {n} validation conversations")
    t.update(
        curriculum=False,
        learning_rate=args.learning_rate,
        target_tokens=(len(rows) - n) * limit * args.epochs,
    )
    data_id = fingerprint(
        [digest(args.base / "model.safetensors"), digest(args.base / "tokenizer.json"), list(examples)]
    )
    return model, tok, Chats(rows[n:], limit), Chats(rows[:n], limit), data_id
