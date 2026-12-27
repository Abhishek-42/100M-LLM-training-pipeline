"""Build an immutable, portable TinyStories cache. The training process only reads it."""

import hashlib
import json
import random
import re
import tempfile
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from tqdm import tqdm
from transformers import PreTrainedTokenizerFast

from .core import SPECIAL, digest


def normalize(text):
    text = text.strip()
    if len(text) < 30 or "\x00" in text or "\ufffd" in text or "<|" in text:
        return None
    words = text.lower().split()
    if len(words) < 7 or len(set(words)) < 0.10 * len(words):
        return None
    # Conservative near-duplicate check. Keep names, disregard case and punctuation.
    key = " ".join(re.findall(r"\w+", text.casefold()))
    return hashlib.blake2b(key.encode(), digest_size=16).digest()


def clean_rows(rows, file, seen, limit):
    count = 0
    with file.open("w", encoding="utf8", newline="\n") as out:
        for row in tqdm(rows, desc=file.stem, unit=" stories", mininterval=5):
            text = row["text"].strip()
            key = normalize(text)
            if key is None or key in seen:
                continue
            seen.add(key)
            out.write(json.dumps(text, ensure_ascii=False) + "\n")
            count += 1
            if limit and count >= limit:
                break
    if not count:
        raise ValueError(f"No usable stories for {file.stem}")
    return count


def stories(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def train_tokenizer(iterator, size):
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        iterator,
        trainer=trainers.BpeTrainer(
            vocab_size=size,
            special_tokens=SPECIAL,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token=SPECIAL[0],
        bos_token=SPECIAL[1],
        eos_token=SPECIAL[2],
        additional_special_tokens=SPECIAL[3:],
    )
    tok.chat_template = (
        "{% for message in messages %}{{ '<|' + message['role'] + '|>' + "
        "message['content'] + '<|end_turn|>' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|assistant|>' }}{% endif %}"
    )
    return tok


def reasoning_examples(seed, count=32000):
    """Synthetic training-only supplements. Evaluation uses different names and phrasing."""
    rng = random.Random(seed)
    names = [
        "Sam",
        "Lily",
        "Tom",
        "Jane",
        "Joy",
        "Oliver",
        "Pete",
        "Mia",
        "Leo",
        "May",
        "Emma",
        "Jack",
        "Lucy",
        "Ann",
    ]
    for i in range(count):
        a, b, c = rng.sample(names, 3)
        item = rng.choice(["book", "shell", "key", "doll", "ball", "kite", "apple", "hat"])
        color = rng.choice(["blue", "red", "green", "yellow", "brown", "white"])
        x, y = rng.sample(["bag", "box", "drawer", "basket", "cupboard"], 2)
        adj, opposite = rng.choice([("older", "youngest"), ("taller", "shortest")])
        yield (
            (
                f"{a} put the {color} {item} in the {x}. {b} moved it to the {y}. "
                f"When {a} looked for the {item}, it was in the {y}."
            ),
            f"{a} was {adj} than {b}. {b} was {adj} than {c}. Of the three, {c} was the {opposite}.",
            (
                f"{a} had a {color} {item}. {a} gave it to {b}. Then {b} gave it to {c}. "
                f"Now {c} had the {color} {item}."
            ),
            (
                f"{a} took a {color} {item} out of the {x}. The {y} was empty. "
                f"{a} did not put the {item} in the {y}. The {y} was still empty."
            ),
        )[i % 4]


def encode(iterator, tok, path, rich=None):
    from itertools import islice

    count = 0
    with path.open("wb") as stream:
        while batch := list(islice(iterator, 1024)):
            encoded = tok.backend_tokenizer.encode_batch(batch, add_special_tokens=False)
            tokens, selected = [], []
            for text, sequence in zip(batch, encoded):
                ids = [tok.bos_token_id, *sequence.ids, tok.eos_token_id]
                tokens.extend(ids)
                if rich is not None and re.search(
                    r"\b(because|before|after|instead|until)\b", text, re.IGNORECASE
                ):
                    selected.extend(ids)
            np.asarray(tokens, dtype="<u2").tofile(stream)
            count += len(tokens)
            if rich is not None:
                np.asarray(selected, dtype="<u2").tofile(rich)
    return count


def verify_cache(cache):
    meta = json.loads((cache / "manifest.json").read_text())
    if meta["version"] != 1:
        raise ValueError("Unsupported cache version")
    for filename, checksum in meta["files"].items():
        if digest(cache / filename) != checksum:
            raise ValueError(f"Cache integrity check failed for {filename}")
    return meta


def prepare(cfg, cache, samples=None, source=None):
    from itertools import islice

    opts = cfg["data"]
    size = cfg["model"]["vocab_size"]
    spec = {k: opts[k] for k in ("dataset", "revision", "tokenizer_stories")}
    spec.update(samples=samples, vocab_size=size, seed=cfg["training"]["seed"])
    if cache.exists():
        meta = verify_cache(cache)
        if meta["spec"] != spec:
            raise ValueError("Cache parameters differ. Choose a new --cache directory.")
        return meta
    if source is None:
        from datasets import load_dataset

        source = load_dataset(opts["dataset"], revision=opts["revision"], streaming=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache.parent) as tmp:
        root = Path(tmp)
        output = root / "prepared"
        output.mkdir()
        seen, counts = set(), {}
        for split, limit in [
            ("validation", min(1000, samples) if samples else None),
            ("train", samples),
        ]:
            counts[split] = clean_rows(source[split], root / split, seen, limit)
        del seen
        tok = train_tokenizer(islice(stories(root / "train"), opts["tokenizer_stories"]), size)
        tok.save_pretrained(output / "tokenizer")
        with (output / "rich.bin").open("wb") as rich:
            train = encode(stories(root / "train"), tok, output / "train.bin", rich)
        val = encode(stories(root / "validation"), tok, output / "validation.bin")
        encode(reasoning_examples(spec["seed"]), tok, output / "reason.bin")
        if min(train, val) < cfg["model"]["max_position_embeddings"]:
            raise ValueError("Need at least one context of train and validation tokens")
        files = {p.relative_to(output).as_posix(): digest(p) for p in output.rglob("*") if p.is_file()}
        meta = {
            "version": 1,
            "spec": spec,
            "stories": counts,
            "train_tokens": train,
            "validation_tokens": val,
            "vocab": len(tok),
            "files": files,
        }
        (output / "manifest.json").write_text(json.dumps(meta, indent=2))
        output.rename(cache)
    return meta


class PackedStories(torch.utils.data.Dataset):
    """Fixed-size consecutive blocks, one complete EOS/BOS pair per story boundary."""

    def __init__(self, cache, context, split="train"):
        self.context = context
        self.paths = [cache / f"{split}.bin"]
        if split == "train":
            self.paths += [cache / "rich.bin", cache / "reason.bin"]
        self.lengths = [p.stat().st_size // (2 * context) for p in self.paths]
        self.arrays = {}
        if not len(self):
            raise ValueError("Not enough tokens for one context")

    def __len__(self):
        return self.lengths[0]

    def __getitem__(self, key):
        pool, index = key if isinstance(key, tuple) else (0, key)
        if pool not in self.arrays:
            self.arrays[pool] = np.memmap(self.paths[pool], dtype="<u2", mode="r")
        start = index * self.context
        return torch.from_numpy(self.arrays[pool][start : start + self.context].astype(np.int64))


class BatchPlan:
    """Global permutation sliced by rank. Resume directly at an optimizer boundary."""

    def __init__(self, dataset, training, rank, world, micro, start, steps):
        self.lengths = getattr(dataset, "lengths", [len(dataset)])
        self.t, self.rank, self.world = training, rank, world
        self.micro, self.start, self.steps = micro, start, steps

    def __iter__(self):
        total, seed = self.t["global_batch"], self.t["seed"]
        local = total // self.world
        n = self.lengths[0]
        # Epoch runs pad the final update from the same permutation. Legacy token
        # runs continue directly into the next permutation even within a batch.
        span = ((n + total - 1) // total) * total if self.t.get("epochs") else n
        active_epoch = None
        for step in range(self.start, self.steps):
            batch = []
            while len(batch) < total:
                epoch, offset = divmod(step * total + len(batch), span)
                if active_epoch != epoch:
                    order = np.random.default_rng(seed + epoch).permutation(n)
                    active_epoch = epoch
                offset %= n
                take = min(total - len(batch), n - offset)
                batch.extend((0, int(i)) for i in order[offset : offset + take])
            if self.t["curriculum"] and step >= 0.7 * self.steps:
                rng = random.Random(seed + step)
                for j in range(total):
                    p = rng.random()
                    pool = 2 if p < 0.1 and step >= 0.9 * self.steps else (1 if p < 0.25 else 0)
                    if pool and self.lengths[pool]:
                        batch[j] = pool, rng.randrange(self.lengths[pool])
            for i in range(self.rank * local, (self.rank + 1) * local, self.micro):
                yield batch[i : i + self.micro]
