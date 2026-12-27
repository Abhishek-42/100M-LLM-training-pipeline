import json
import os
import random
import tempfile
import zipfile
from pathlib import Path

import torch
from safetensors.torch import save_file


def capture_rng(device):
    return {
        "python": random.getstate(),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def read_checkpoint(path, identity=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    required = {
        "model",
        "optimizer",
        "scheduler",
        "scaler",
        "rng",
        "step",
        "tokens",
        "identity",
        "settings",
        "micro",
        "name",
        "complete",
        "metrics",
    }
    if not required.issubset(state) or not state["model"] or not state["rng"]:
        raise ValueError("Missing recovery state")
    if identity is not None and state["identity"] != identity:
        raise ValueError("Checkpoint mismatch. Check the model, data, training settings and rank count.")
    return state


def replace_checkpoint(path, state):
    """Only rank zero writes. Never unlink the previous good checkpoint first."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".pt.partial")
    try:
        with temp.open("wb") as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        with zipfile.ZipFile(temp) as archive:
            if archive.testzip() is not None:
                raise OSError("Checkpoint checksum failed")
        checked = read_checkpoint(temp, state["identity"])
        if checked["step"] != state["step"] or checked["model"].keys() != state["model"].keys():
            raise ValueError("Checkpoint did not round-trip")
        del checked
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def next_name(root, stage):
    version = 1
    while (root / f"Rix-42M-{stage}-v{version}").exists():
        version += 1
    return f"Rix-42M-{stage}-v{version}"


def export(model, tokenizer, dest, summary):
    """Publish an immutable Transformers directory. Cast on CPU, keeping training state intact."""
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "model"
        folder.mkdir()
        weights = {
            key: value.detach().to(device="cpu", dtype=torch.float16).contiguous()
            for key, value in model.state_dict().items()
            if key != "lm_head.weight"
        }
        if not model.config.tie_word_embeddings:
            raise ValueError("Rix exports require tied embeddings")
        if any(not torch.isfinite(value).all() for value in weights.values()):
            raise FloatingPointError("Nonfinite weights in FP16 export")
        save_file(weights, folder / "model.safetensors", metadata={"format": "pt"})
        import copy

        cfg = copy.deepcopy(model.config)
        cfg.use_cache = True
        cfg.dtype = torch.float16
        cfg.architectures = ["LlamaForCausalLM"]
        cfg.save_pretrained(folder)
        generation = copy.deepcopy(model.generation_config)
        generation.use_cache = True
        generation.eos_token_id = [
            tokenizer.eos_token_id,
            tokenizer.convert_tokens_to_ids("<|end_turn|>"),
        ]
        generation.save_pretrained(folder)
        tokenizer.save_pretrained(folder)
        (folder / "training_summary.json").write_text(json.dumps(summary, indent=2))
        folder.rename(dest)


def package(folder, target):
    """Package only deployment files. Recovery stays outside the inference archive."""
    if not (folder / "model.safetensors").is_file():
        raise FileNotFoundError(folder / "model.safetensors")
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_STORED) as archive:
        for file in sorted(folder.iterdir()):
            if file.suffix in {".json", ".safetensors", ".jinja"}:
                archive.write(file, f"{folder.name}/{file.name}")
