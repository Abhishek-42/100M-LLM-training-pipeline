import hashlib
import json
import math
from pathlib import Path

import torch
import yaml
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/model_config.yaml"
SPECIAL = ["<|pad|>", "<|bos|>", "<|eos|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end_turn|>"]


def read_config(path=DEFAULT_CONFIG):
    with open(path, encoding="utf8") as stream:
        cfg = yaml.safe_load(stream)
    m, t = cfg["model"], cfg["training"]
    if not 263 <= m["vocab_size"] <= 65536:
        raise ValueError("Byte BPE requires 263..65536 vocabulary entries")
    if (
        min(
            m[k]
            for k in (
                "hidden_size",
                "num_hidden_layers",
                "num_attention_heads",
                "num_key_value_heads",
                "intermediate_size",
                "max_position_embeddings",
            )
        )
        < 1
        or m["hidden_size"] % (2 * m["num_attention_heads"])
        or m["num_attention_heads"] % m["num_key_value_heads"]
    ):
        raise ValueError("Invalid GQA or rotary dimensions")
    if any(
        t[k] <= 0
        for k in (
            "global_batch",
            "target_tokens",
            "learning_rate",
            "max_grad_norm",
            "checkpoint_minutes",
            "log_steps",
            "eval_steps",
            "eval_batches",
        )
    ):
        raise ValueError("Training sizes, rates and intervals must be positive")
    if not 0 <= t["warmup_ratio"] < 1 or not 0 <= t["min_lr_ratio"] <= 1:
        raise ValueError("Invalid schedule")
    return cfg


def digest(path):
    with open(path, "rb") as stream:
        hasher = hashlib.sha256()
        for block in iter(lambda: stream.read(2**20), b""):
            hasher.update(block)
        return hasher.hexdigest()


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def get_tokenizer(path):
    tok = PreTrainedTokenizerFast.from_pretrained(str(path), local_files_only=True)
    if tok.convert_tokens_to_ids(SPECIAL) != list(range(len(SPECIAL))):
        raise ValueError("Wrong Rix tokenizer or special token IDs")
    return tok


def build_model(cfg):
    config = LlamaConfig(
        **cfg["model"],
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        hidden_act="silu",
        tie_word_embeddings=True,
        use_cache=False,
        attention_bias=False,
        mlp_bias=False,
        attn_implementation="sdpa",
    )
    model = LlamaForCausalLM(config)
    # Scale residual branches so their variance does not grow linearly with depth.
    with torch.no_grad():
        scale = 1 / math.sqrt(2 * config.num_hidden_layers)
        for layer in model.model.layers:
            layer.self_attn.o_proj.weight.mul_(scale)
            layer.mlp.down_proj.weight.mul_(scale)
    return model


def load_model(path, device="cpu", train=False):
    path = Path(path)
    tok = get_tokenizer(path)
    dtype = torch.float16 if torch.device(device).type == "cuda" and not train else torch.float32
    model = LlamaForCausalLM.from_pretrained(
        str(path), local_files_only=True, use_safetensors=True, dtype=dtype, attn_implementation="sdpa"
    )
    if len(tok) > model.config.vocab_size:
        raise ValueError("Tokenizer larger than the model vocabulary")
    model.config.use_cache = not train
    return model.to(device).train(train), tok


def configure_runtime():
    # Keep CPU fallback responsive on machines with many logical cores.
    if not torch.cuda.is_available():
        torch.set_num_threads(min(4, torch.get_num_threads()))
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
