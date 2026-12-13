import json
import random

import numpy as np
import pytest
import torch

from language_model_lab import runner
from language_model_lab.checkpoint import load_checkpoint, load_training, save_training
from language_model_lab.data import corpus_splits, fingerprint, load_records
from language_model_lab.diagnostics import external_evaluation, original_split
from language_model_lab.runner import run_experiment, resume_experiment, run_lock
from language_model_lab.tokenizers import fit_tokenizer, UNK


def corpus(path):
    records = [{"text": f"example {n} from chapter {n // 2}.", "source": f"ch{n // 2}"} for n in range(16)]
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def assert_identical(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            if key not in {"elapsed_seconds", "update_seconds"}:
                assert_identical(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_identical(x, y)
    else:
        assert a == b


@pytest.mark.parametrize(
    "kind,mode,varied,layout",
    [
        ("gpt", "sequence", False, "fixed"),
        ("gpt", "sequence", False, "all_offsets"),
        ("gpt", "final", True, "fixed"),
        ("mlp", "final", False, "fixed"),
    ],
)
def test_resume_mid_interval_replays_optimizer_dropout_sampling_and_best(
    tmp_path, kind, mode, varied, layout
):
    dataset = corpus(tmp_path / "data.jsonl")
    model = {"kind": kind, "context_length": 6, "embedding_dim": 12, "num_layers": 1, "dropout": 0.25}
    config = {
        "mode": mode,
        "vary_context": varied,
        "sequence_layout": layout,
        "max_targets": 240 if layout == "all_offsets" else None,
        "steps": 13,
        "batch_size": 5,
        "eval_every": 4,
    }
    kwargs = dict(corpus=dataset, group_by="source", verbose=False, reporting_checkpoint="best")
    full, split = tmp_path / "full", tmp_path / "split"
    expected = run_experiment(full, model, config, **kwargs)
    partial = run_experiment(split, model, config, stop_after=6, **kwargs)
    assert not partial["finished"] and not (split / "metrics.json").exists()
    state = load_training(split / "training.pt")["state"]
    assert state["progress"]["interval_targets"] > 0 and state["progress"]["best_row"]["step"] == 4
    torch.rand(99)
    random.random()
    np.random.randn(10)
    actual = resume_experiment(split, expected={"training": config}, verbose=False)
    for k in ("history", "work", "sample", "validation", "test", "best"):
        assert_identical(expected[k], actual[k])
    assert_identical(load_training(full / "training.pt"), load_training(split / "training.pt"))
    for name in ("best", "last"):
        assert_identical(
            load_checkpoint(full / name)[0].state_dict(), load_checkpoint(split / name)[0].state_dict()
        )
    with pytest.raises(ValueError, match="already complete"):
        resume_experiment(split)


def test_resume_checks_recipe_text_and_group_identity_without_refitting(tmp_path, monkeypatch):
    path = corpus(tmp_path / "source.jsonl")
    directory = tmp_path / "run"
    run_experiment(
        directory,
        {"context_length": 4, "embedding_dim": 8, "num_layers": 1},
        {"steps": 4, "eval_every": 2},
        corpus=path,
        group_by="source",
        stop_after=1,
        verbose=False,
    )
    with pytest.raises(ValueError, match="Incompatible resume configuration"):
        resume_experiment(directory, expected={"training": {"mode": "sequence"}})
    other = tmp_path / "changed.jsonl"
    other.write_text(path.read_text().replace('"source": "ch0"', '"source": "ch7"'))
    with pytest.raises(ValueError, match="fingerprint"):
        resume_experiment(directory, corpus=other)
    other.write_text(path.read_text().replace("example", "story"))
    with pytest.raises(ValueError, match="fingerprint"):
        resume_experiment(directory, corpus=other)
    monkeypatch.setattr(runner, "fit_tokenizer", lambda *a: pytest.fail("A frozen tokenizer was refitted"))
    resume_experiment(directory, verbose=False)
    model, tok, meta = load_checkpoint(directory / "last")
    other.write_text('{"text":"🌱"}\n', encoding="utf-8")
    result = external_evaluation(model, tok, other, meta)
    assert result["token_count"] == 2 and result["unknown_character_rate"] == 1
    assert result["bits_per_byte"] is None and result["evaluation_corpus_sha256"] == fingerprint(["🌱"])
    other.write_text(path.read_text().replace('"source": "ch0"', '"source": "ch7"'))
    with pytest.raises(ValueError, match="Split fingerprint"):
        original_split(other, meta)
    with pytest.raises(ValueError, match="training.pt"):
        resume_experiment(directory / "last")


def test_snapshot_failure_preserves_previous_commit_and_export_digest_detects_mixing(tmp_path, monkeypatch):
    import language_model_lab.files as files

    target = tmp_path / "training.pt"
    save_training(target, {"seed": 1}, {"step": 1})
    with pytest.raises(OSError, match="partial write"):
        with files.atomic_file(target) as stream:
            stream.write(b"partial")
            raise OSError("partial write")
    assert not list(tmp_path.glob(".training.pt.*"))
    assert load_training(target)["state"]["step"] == 1
    with monkeypatch.context() as changes:

        def interrupt(source, dest):
            raise OSError("interrupted")

        changes.setattr(files.os, "replace", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            save_training(target, {"seed": 2}, {"step": 2})
    assert load_training(target)["state"]["step"] == 1
    with run_lock(tmp_path):
        with pytest.raises(ValueError, match="Another trainer"):
            with run_lock(tmp_path):
                pytest.fail("Second writer acquired the same run")
    path = corpus(tmp_path / "docs.jsonl")
    out = tmp_path / "example"
    run_experiment(out, {"kind": "mlp", "context_length": 3}, {"steps": 2, "eval_every": 1}, corpus=path)
    (out / "last/weights.pt").write_bytes(b"interrupted")
    with pytest.raises(ValueError, match="digest mismatch"):
        load_checkpoint(out / "last")


def test_grouped_natural_text_and_normalized_duplicate_contract(tmp_path):
    splits, m = corpus_splits("@alice")
    groups = m["groups"]
    assert len(set.union(*(set(x) for x in groups.values()))) == sum(map(len, groups.values())) == 12
    examples = [t for part in splits.values() for t in part]
    assert len(examples) == len(set(examples)) == 167
    char = fit_tokenizer("char", splits["train"])
    assert any(len(t.encode()) > len(t) for t in splits["validation"])
    assert UNK in char.encode("🌱")
    path = tmp_path / "duplicates.jsonl"
    path.write_text('{"text":"café  A"}\n{"text":"CAFE\\u0301 a"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_records(path)


def test_finished_snapshot_recovers_after_export_interruption(tmp_path, monkeypatch):
    dataset = corpus(tmp_path / "data.jsonl")
    directory = tmp_path / "interrupted"
    expected = run_experiment(
        tmp_path / "complete",
        {"kind": "mlp", "context_length": 5},
        {"steps": 3, "eval_every": 3},
        corpus=dataset,
        verbose=False,
    )
    with monkeypatch.context() as changes:

        def fail_export(*args, **kwargs):
            raise OSError("interrupted export")

        changes.setattr(runner, "save_checkpoint", fail_export)
        with pytest.raises(OSError, match="interrupted export"):
            run_experiment(
                directory,
                {"kind": "mlp", "context_length": 5},
                {"steps": 3, "eval_every": 3},
                corpus=dataset,
                verbose=False,
            )
    assert load_training(directory / "training.pt")["state"]["progress"]["finished"]
    actual = resume_experiment(directory, verbose=False)
    assert_identical(actual["history"], expected["history"])
    assert_identical(actual["test"], expected["test"])
    for name in ("last", "best"):
        assert_identical(
            load_checkpoint(directory / name)[0].state_dict(),
            load_checkpoint(tmp_path / "complete" / name)[0].state_dict(),
        )


def test_rng_checkpoint_restores_advanced_python_numpy_torch_and_private_streams():
    from language_model_lab.checkpoint import rng_state, restore_rng

    generator = torch.Generator().manual_seed(82)

    def draw():
        return (random.random(), np.random.randn(), torch.rand(2), torch.rand(3, generator=generator))

    draw()
    saved = rng_state(generator, "cpu")
    expected = draw()
    draw()
    restore_rng(saved, generator)
    assert_identical(draw(), expected)
