import json
import os
import sys
import zipfile
from pathlib import Path

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import functools
import operator

from evaluate_model import report
from generate import main as generate
from rix.chat import encode_chat
from rix.core import build_model, digest, get_tokenizer, load_model, read_config
from rix.data import BatchPlan, PackedStories, prepare, verify_cache
from rix.runtime import Runtime, tune
from rix.storage import package, read_checkpoint, replace_checkpoint
from rix.trainer import parser, plan_training, run


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    torch.set_num_threads(2)
    cfg = read_config()
    cfg["model"].update(
        vocab_size=384,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    cfg["training"].update(
        target_tokens=1024, global_batch=4, candidates=[1, 2], log_steps=2, eval_steps=2, eval_batches=1
    )
    cfg["data"]["workers"] = 0
    base = tmp_path_factory.mktemp("test")
    config, cache = base / "cfg.yaml", base / "cache"
    config.write_text(yaml.safe_dump(cfg))
    validation = [
        {"text": f"The friendly zebra has {i} apples in its bag.\nIt went home."} for i in range(10)
    ]
    train = [
        {"text": f"A bird found {i} green leaves before it flew to a tree.\nIt was happy."}
        for i in range(100)
    ]
    source = {"train": train + [train[0], validation[2], {"text": "!"}], "validation": validation}
    meta = prepare(cfg, cache, source=source)
    assert meta["stories"] == {"train": 100, "validation": 10}
    return config, cache


def arguments(example, out):
    return [
        "--cpu",
        "--no-tensorboard",
        "--config",
        str(example[0]),
        "--cache",
        str(example[1]),
        "--output",
        str(out),
        "--batch-size",
        "2",
    ]


def test_default_model():
    torch.set_num_threads(2)
    model = build_model(read_config())
    assert sum(p.numel() for p in model.parameters()) == 41955840
    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert model.config._attn_implementation == "sdpa"
    ids = torch.randint(0, 8192, (1, 512))
    out = model(ids, labels=ids)
    assert out.logits.shape == (1, 512, 8192) and torch.isfinite(out.loss)
    out.loss.backward()


def test_cache_chat_and_validation(example):
    config, cache = example
    assert prepare(read_config(config), cache) == verify_cache(cache)
    tok = get_tokenizer(cache / "tokenizer")
    text = "Kabir's puppy!\nIt's happy. 🐶"
    assert tok.decode(tok.encode(text)) == text
    messages = [{"role": "user", "content": "Hi!"}, {"role": "assistant", "content": "Hello!"}]
    ids, labels = encode_chat(messages, tok, 64)
    assert ids == tok.apply_chat_template(messages)
    assert all(i == -100 for i in labels[: ids.index(5) + 1])
    assert labels[-1] == 6
    assert encode_chat(messages, tok, 2) is None
    assert encode_chat(messages[:1], tok, 64) is None


def test_rank_sharding_and_resume(example):
    config, cache = example
    t = read_config(config)["training"]
    train = PackedStories(cache, 64)

    def plan(rank, start):
        return list(BatchPlan(train, t, rank, 2, 1, start, 80))

    left, right = plan(0, 0), plan(1, 0)
    assert left[74:] == plan(0, 37)
    assert right[142:] == plan(1, 71)
    assert not set(functools.reduce(operator.iadd, left[:12], [])).intersection(
        functools.reduce(operator.iadd, right[:12], [])
    )
    assert any(row[0][0] == 2 for row in left[-16:] + right[-16:])


def test_probe_preserves_weights_and_rng(example):
    cfg = read_config(example[0])
    model = build_model(cfg)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    rng = torch.get_rng_state()
    best, _ = tune(model, cfg["training"], Runtime(True), 64, False, False)
    assert best in (1, 2)
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


def test_atomic_failure_preserves_old_file(tmp_path):
    path = tmp_path / "latest.pt"
    path.write_bytes(b"previous")
    with pytest.raises(ValueError):
        replace_checkpoint(path, {"identity": "broken"})
    assert path.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [path]


def test_resume_export_and_finetune(example, tmp_path):
    rt = Runtime(True)
    reference, out = tmp_path / "reference", tmp_path / "models"
    args = arguments(example, out)
    run(parser().parse_args(arguments(example, reference)), rt)
    run(parser().parse_args(args + ["--stop-after", "2"]), rt)
    slot = out / "checkpoints/latest.pt"
    assert read_checkpoint(slot)["step"] == 2 and not (out / "final_models").exists()
    with pytest.raises(ValueError, match="mismatch"):
        run(parser().parse_args(args + ["--tokens", "4096"]), rt)
    run(parser().parse_args(args), rt)
    assert list(slot.parent.iterdir()) == [slot]
    after = read_checkpoint(slot)
    original = read_checkpoint(reference / "checkpoints/latest.pt")
    assert after["complete"] and after["step"] == 4
    for key, value in original["model"].items():
        torch.testing.assert_close(value, after["model"][key], atol=0, rtol=0)
    final = out / "final_models/Rix-42M-Base-v1"
    file = final / "model.safetensors"
    sha = digest(file)
    model, _tok = load_model(final)
    assert model.config.use_cache and model.model.embed_tokens.weight is model.lm_head.weight
    ids = torch.tensor([[1, 20, 30]])
    assert model.generate(ids, max_new_tokens=2).shape[-1] > 3
    package(final, tmp_path / "model.zip")
    with zipfile.ZipFile(tmp_path / "model.zip") as z:
        assert all(not name.endswith(".pt") for name in z.namelist())
    run(parser().parse_args(args), rt)
    assert len(list(final.parent.iterdir())) == 1
    run(parser().parse_args(args + ["--new-run"]), rt)
    assert (final.parent / "Rix-42M-Base-v2/model.safetensors").is_file()
    messages = tmp_path / "messages.jsonl"
    messages.write_text(
        "\n".join(
            json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": f"Where is toy {i}?"},
                        {"role": "assistant", "content": "At home."},
                    ]
                }
            )
            for i in range(9)
        )
    )
    run(
        parser(True).parse_args(
            args + ["--new-run", "--base", str(final), "--messages", str(messages), "--epochs", "1"]
        ),
        rt,
    )
    assert (final.parent / "Rix-42M-Chat-v1/model.safetensors").is_file()
    assert digest(file) == sha
    assert read_checkpoint(slot)["complete"]
    assert list(slot.parent.iterdir()) == [slot]


def test_evaluate_and_stream_cli(example, tmp_path, monkeypatch, capsys):
    rt = Runtime(True)
    args = arguments(example, tmp_path)
    run(parser().parse_args(args), rt)
    dest = tmp_path / "final_models/Rix-42M-Base-v1"
    model, tok = load_model(dest)
    result = report(model, tok, example[1], rt, 1, 2)
    assert len(result["probes"]) == 8 and len(result["samples"]) == 3
    assert result["evaluated_tokens"] > 0 and result["perplexity"] > 0
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate.py",
            "Hello",
            "--model",
            str(dest),
            "--cpu",
            "--tokens",
            "3",
            "--temperature",
            "0",
            "--chat",
        ],
    )
    capsys.readouterr()
    generate()
    assert capsys.readouterr().out.endswith("\n")


def test_completed_checkpoint_restores_missing_export(example, tmp_path):
    rt = Runtime(True)
    args = arguments(example, tmp_path)
    run(parser().parse_args(args), rt)
    folder = tmp_path / "final_models/Rix-42M-Base-v1"
    original = tmp_path / "original"
    folder.rename(original)
    run(parser().parse_args(args), rt)
    assert digest(original / "model.safetensors") == digest(folder / "model.safetensors")


def distributed_worker(rank, rendezvous, args):
    os.environ.update(RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank))
    torch.distributed.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    rt = Runtime(True)
    try:
        run(parser().parse_args(args + ["--epochs", "2", "--stop-after", "2"]), rt)
        run(parser().parse_args(args + ["--resume"]), rt)
    finally:
        rt.close()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Gloo unavailable")
def test_two_workers(example, tmp_path):
    args = arguments(example, tmp_path)
    args[-1] = "1"
    torch.multiprocessing.spawn(distributed_worker, args=((tmp_path / "init").as_uri(), args), nprocs=2)
    state = read_checkpoint(tmp_path / "checkpoints/latest.pt")
    assert state["complete"] and len(state["rng"]) == 2
    assert state["completed_epochs"] == 2
    assert state["tokens"] == 2 * state["steps_per_epoch"] * 4 * 64


@pytest.mark.parametrize(
    "args",
    [
        ["--epochs", "0"],
        ["--epochs", "-1"],
        ["--epochs", "1.5"],
        ["--tokens", "0"],
        ["--epochs", "2", "--tokens", "1024"],
    ],
)
def test_invalid_budgets(args):
    with pytest.raises(SystemExit):
        parser().parse_args(args)


def test_epochs_are_global_and_padding_stays_inside_epoch():
    t = {"seed": 42, "global_batch": 4, "curriculum": False}
    steps, per_epoch = plan_training(parser().parse_args(["--epochs", "2"]), t, 9, 64, None)
    assert (steps, per_epoch) == (6, 3)
    assert t["target_tokens"] == 9 * 64 * 2

    def draws(rank, start=0):
        return list(BatchPlan(range(9), t, rank, 2, 2, start, steps))

    a, b = draws(0), draws(1)
    assert draws(0, 2) == a[2:] and draws(1, 3) == b[3:]
    for start in (0, 3):
        ids = [idx for j in range(start, start + 3) for pool, idx in a[j] + b[j]]
        assert sorted(ids[:9]) == list(range(9))
        assert ids[9:] == ids[:3]


def test_epoch_resume_and_conflict(example, tmp_path, capsys):
    rt = Runtime(True)
    ref, out = tmp_path / "ref", tmp_path / "actual"
    args = arguments(example, out)
    flags = ["--epochs", "2"]
    cfg = read_config(example[0])
    per_epoch = (len(PackedStories(example[1], 64)) + 3) // 4
    run(parser().parse_args(arguments(example, ref) + flags), rt)
    run(parser().parse_args(args + flags + ["--stop-after", str(per_epoch)]), rt)
    slot = out / "checkpoints/latest.pt"
    first = read_checkpoint(slot)
    assert first["step"] == per_epoch and first["completed_epochs"] == 1 and not first["complete"]
    assert first["metrics"]["validation_loss"] > 0
    before = digest(slot)
    with pytest.raises(ValueError, match="mismatch"):
        run(parser().parse_args(args + ["--epochs", "3"]), rt)
    assert digest(slot) == before
    run(parser().parse_args(args + ["--resume"]), rt)
    state = read_checkpoint(slot)
    assert state["complete"] and state["completed_epochs"] == 2
    assert state["step"] == 2 * per_epoch
    assert state["tokens"] == state["step"] * cfg["training"]["global_batch"] * 64
    assert list(slot.parent.iterdir()) == [slot]
    original = read_checkpoint(ref / "checkpoints/latest.pt")
    for k, v in original["model"].items():
        torch.testing.assert_close(v, state["model"][k], atol=0, rtol=0)
    summary = json.loads((out / "final_models" / state["name"] / "training_summary.json").read_text())
    assert summary["completed_epochs"] == 2 and summary["steps_per_epoch"] == per_epoch
    assert "Epoch 2/2" in capsys.readouterr().out


def test_explicit_legacy_token_budget_inherited_on_resume(example, tmp_path):
    args = arguments(example, tmp_path)
    rt = Runtime(True)
    run(parser().parse_args(args + ["--tokens", "512", "--stop-after", "1"]), rt)
    run(parser().parse_args(args + ["--resume"]), rt)
    saved = read_checkpoint(tmp_path / "checkpoints/latest.pt")
    assert saved["complete"] and saved["step"] == 2 and saved["tokens"] == 512
    assert "epochs" not in saved["settings"]["training"]
