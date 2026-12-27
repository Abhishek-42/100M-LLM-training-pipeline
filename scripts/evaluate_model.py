"""Evaluate a deployment export against its own tokenizer and the untouched validation split."""

import argparse
import json
import mmap
import time
from pathlib import Path

import numpy as np
import torch
from rix.core import ROOT, digest, load_model
from rix.data import PackedStories, verify_cache
from rix.runtime import Runtime, validate

PROBES = [
    (
        "ownership",
        "Nora lent the drum to Dan. Dan passed the drum to Eva. The drum was now with",
        " Eva",
        " Nora",
    ),
    (
        "ownership",
        "Eva lent the drum to Dan. Dan passed the drum to Nora. The drum was now with",
        " Nora",
        " Eva",
    ),
    (
        "location",
        "Kim carried a coin from the shed to the tent. The coin was now in the",
        " tent",
        " shed",
    ),
    (
        "location",
        "Kim carried a coin from the tent to the shed. The coin was now in the",
        " shed",
        " tent",
    ),
    ("cause", "The towel fell into the pool and got", " wet", " dry"),
    ("cause", "The towel stayed in the sun all day until it was", " dry", " wet"),
    ("ordering", "Ava came first in the race and Max came last. The winner was", " Ava", " Max"),
    ("ordering", "Max came first in the race and Ava came last. The winner was", " Max", " Ava"),
]
PROMPTS = [
    "A little fox named Pip lost his favorite toy.",
    "It was cold outside. When the snow began to fall,",
    "Two children found a tiny wooden door under a tree.",
]


def score(model, tok, prompt, ending):
    prefix = [tok.bos_token_id] + tok.encode(prompt)
    ids = prefix + tok.encode(ending)
    x = torch.tensor([ids], device=model.device)
    logits = model(x[:, :-1], use_cache=False).logits[0, len(prefix) - 1 :].float()
    return -torch.nn.functional.cross_entropy(logits, x[0, len(prefix) :]).item()


@torch.inference_mode()
def report(model, tok, cache, rt, batches, micro):
    meta = verify_cache(cache)
    if meta["files"]["tokenizer/tokenizer.json"] != digest(Path(tok.name_or_path) / "tokenizer.json"):
        # Re-saving a fast tokenizer can change its serialization. Compare the actual BPE mapping.
        from rix.core import get_tokenizer

        other = get_tokenizer(cache / "tokenizer")
        if (
            json.loads(tok.backend_tokenizer.to_str())["model"]
            != json.loads(other.backend_tokenizer.to_str())["model"]
        ):
            raise ValueError("Cache and export tokenizers differ")
    length = model.config.max_position_embeddings
    data = PackedStories(cache, length, "validation")
    result = validate(model, data, micro, batches, rt, rt.cuda)
    model.eval()
    checks = []
    for task, prompt, yes, no in PROBES:
        margin = score(model, tok, prompt, yes) - score(model, tok, prompt, no)
        checks.append(
            {"task": task, "prompt": prompt, "expected": yes, "alternative": no, "margin": margin}
        )
    result["preferred_expected_endings"] = sum(x["margin"] > 0 for x in checks)
    result["probes"] = checks
    result["samples"] = []
    with (
        (cache / "train.bin").open("rb") as file,
        mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as train,
    ):
        for prompt in PROMPTS:
            x = torch.tensor([[tok.bos_token_id] + tok.encode(prompt)], device=rt.device)
            room = length - x.shape[1]
            if room <= 0:
                continue
            rt.sync()
            began = time.perf_counter()
            ids = model.generate(
                x,
                max_new_tokens=min(80, room),
                do_sample=False,
                attention_mask=torch.ones_like(x),
                use_cache=True,
            )[0, x.shape[1] :].tolist()
            elapsed = time.perf_counter() - began
            grams = list(zip(ids, ids[1:], ids[2:]))
            matched = None
            if len(ids) >= 32:
                prefix = np.asarray(ids[:32], dtype="<u2").tobytes()
                pos = train.find(prefix)
                while pos >= 0 and pos % 2:
                    pos = train.find(prefix, pos + 1)
                matched = pos >= 0
            result["samples"].append(
                {
                    "prompt": prompt,
                    "text": tok.decode(ids, skip_special_tokens=True),
                    "repeated_trigram_fraction": 1 - len(set(grams)) / len(grams) if grams else 0,
                    "first_32_tokens_found_in_training": matched,
                    "seconds": elapsed,
                    "tokens_per_second": len(ids) / elapsed,
                }
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--cache", type=Path, default=ROOT / "data/tokenized/tinystories")
    p.add_argument("--batches", type=int, default=0, help="0 uses all validation blocks")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.batches < 0 or args.batch_size < 1:
        p.error("Bad evaluation batch count or size")
    runtime = Runtime(args.cpu)
    model, tokenizer = load_model(args.model, runtime.device)
    result = report(model, tokenizer, args.cache, runtime, args.batches, args.batch_size)
    output = json.dumps(result, indent=2)
    print(output)
    if args.report:
        args.report.write_text(output, encoding="utf8")
