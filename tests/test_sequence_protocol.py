import torch
import pytest
from torch.nn import functional as F

from language_model_lab.data import WindowDataset, SequenceDataset, IGNORE
from language_model_lab.models import ModelConfig, build_model
from language_model_lab.diagnostics import position_diagnostic
from language_model_lab.tokenizers import CharacterTokenizer, ByteTokenizer, BPETokenizer, BOS, EOS, PAD
from language_model_lab.training import TrainConfig, train, draw_batch, evaluate


def test_shifted_blocks_partition_real_targets_and_restart_documents():
    tok = CharacterTokenizer.fit(["abcde"])
    a, b, c, d, e = tok.encode("abcde")
    data = WindowDataset(["abcde", "d", ""], tok, 3)
    blocks = SequenceDataset(data)
    x, y = blocks.batch(range(len(blocks)))
    assert x.tolist() == [[BOS, a, b], [c, d, e], [BOS, d, PAD], [BOS, PAD, PAD]]
    assert y.tolist() == [[a, b, c], [d, e, EOS], [d, EOS, IGNORE], [EOS, IGNORE, IGNORE]]
    loc = blocks.target_locations(range(len(blocks)))
    torch.testing.assert_close(loc[loc >= 0], data.positions)
    assert x[y == IGNORE].eq(PAD).all() and not y.eq(BOS).any()


def test_masked_teacher_forcing_matches_independent_prefixes_and_gradients():
    tok = CharacterTokenizer.fit(["abcd"])
    blocks = SequenceDataset(WindowDataset(["abcd", "b"], tok, 3))
    x, y = blocks.batch(range(len(blocks)))
    model = build_model(ModelConfig(vocab_size=tok.vocab_size, context_length=3, embedding_dim=8))
    logits, attention = model.sequence_logits(x, True)
    for layer in attention:
        assert not layer.triu(1).any()
        assert not layer.masked_select((x == PAD)[:, None, None, :]).any()
    logits.retain_grad()
    actual = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=IGNORE)
    terms = [
        -model(row[: j + 1][None]).log_softmax(-1)[0, labels[j]]
        for row, labels in zip(x, y)
        for j in range(len(row))
        if labels[j] != IGNORE
    ]
    torch.testing.assert_close(actual, torch.stack(terms).mean())
    actual.backward()
    assert torch.count_nonzero(logits.grad[y == IGNORE]) == 0
    assert (logits.grad[y != IGNORE].abs().sum(-1) > 0).all()


@pytest.mark.parametrize("kind", ["char", "byte", "bpe"])
def test_raw_byte_accounting_including_unknown_codepoints_and_bpe_pieces(kind):
    train_text = ["ééAA"]
    tok = {
        "char": CharacterTokenizer.fit(train_text),
        "byte": ByteTokenizer(),
        "bpe": BPETokenizer.fit(train_text * 2, 4),
    }[kind]
    text = "é🙂A"
    data = WindowDataset([text], tok, 2)
    assert int(data.byte_lengths.sum()) == len(text.encode())
    expected = []
    positions = data.positions.tolist()
    for p in positions:
        expected.append(sum(data.byte_lengths[max(0, p - 2) : p]).item())
    assert data.mean_context_bytes() == pytest.approx(sum(expected) / len(expected))
    model = build_model(ModelConfig(vocab_size=tok.vocab_size, context_length=2, embedding_dim=8))
    metrics = evaluate(model, data)
    assert metrics["unknown_character_rate"] == (1 / 3 if kind == "char" else 0)
    assert (metrics["bits_per_byte"] is None) == (kind == "char")


def test_interval_loss_work_and_distributions_match_manual_updates():
    tok = CharacterTokenizer.fit(["abcde"])
    data = WindowDataset(["abcde", "b"], tok, 3)
    config = TrainConfig(steps=20, batch_size=2, eval_every=20, mode="sequence", max_targets=13)
    model = build_model(ModelConfig(vocab_size=tok.vocab_size, context_length=3, embedding_dim=8))
    import copy

    manual = copy.deepcopy(model)
    optimizer = torch.optim.AdamW(
        manual.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    blocks = SequenceDataset(data)
    generator = torch.Generator().manual_seed(config.seed)
    n, total_nll, lengths, targets, locations = 0, 0.0, [], [], []
    # Independently draw blocks and enumerate the valid label coordinates, including the clipped last batch.
    while n < 13:
        indices = torch.randint(len(blocks), (2,), generator=generator)
        x, y = blocks.batch(indices)
        valid = y.ne(IGNORE).nonzero()[: 13 - n]
        logits = manual.sequence_logits(x)
        terms = []
        for i, j in valid.tolist():
            terms.append(-logits[i, j].log_softmax(-1)[y[i, j]])
            lengths.append(j + 1)
            targets.append(int(y[i, j]))
            locations.append(int(blocks.starts[indices[i]]) + j)
        loss = torch.stack(terms).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(manual.parameters(), config.grad_clip)
        optimizer.step()
        n += len(terms)
        total_nll += float(loss.detach()) * len(terms)
    result = train(model, data, data, config)
    work = result["work"]
    assert work["predicted_targets"] == 13 and result["step"] < 20
    assert work["context_length_histogram"] == torch.bincount(torch.tensor(lengths), minlength=4).tolist()
    assert (
        work["target_id_histogram"]
        == torch.bincount(torch.tensor(targets), minlength=tok.vocab_size).tolist()
    )
    assert work["target_bytes"] == int(data.byte_lengths[locations].sum())
    assert work["unique_target_bytes"] == int(data.byte_lengths[sorted(set(locations))].sum())
    assert result["history"][-1]["train_nll"] == pytest.approx(total_nll / n, abs=1e-6)


def test_varied_final_limits_and_paired_position_diagnostic():
    tok = CharacterTokenizer.fit(["abcde"])
    data = WindowDataset(["abcde" * 10, "a"], tok, 8)
    config = TrainConfig(batch_size=300, vary_context=True)
    x, y, loc, lengths = draw_batch(data, None, config, torch.Generator().manual_seed(1))
    assert len(set(lengths.tolist())) == 8
    assert torch.equal(data.tokens[loc], y)
    for row, target_loc, length in zip(x, loc, lengths):
        torch.testing.assert_close(row[-length:], data.tokens[target_loc - length : target_loc])
    model = build_model(ModelConfig(vocab_size=tok.vocab_size, context_length=8, embedding_dim=8))
    groups = position_diagnostic(model, data, keep=4)["groups"]
    assert groups["all"]["targets"] == len(data)
    assert groups["all"]["full"] == pytest.approx(evaluate(model, data)["nll"], abs=1e-6)
    for col in ("full", "suffix_reset", "suffix_retained"):
        assert groups["prefix"][col] == pytest.approx(groups["prefix"]["full"], abs=1e-6)
        weighted = sum(
            groups[k][col] * groups[k]["targets"] for k in ("prefix", "partial_history", "full_window")
        )
        assert weighted / len(data) == pytest.approx(groups["all"][col])
    assert model.training
    with pytest.raises(ValueError, match="position_ids"):
        model.sequence_logits(x[:1], position_ids=torch.full_like(x[:1], 100))


def test_only_gpt_accepts_sequence_supervision():
    tok = CharacterTokenizer.fit(["a"])
    data = WindowDataset(["a"], tok, 4)
    model = build_model(ModelConfig(kind="mlp", vocab_size=tok.vocab_size, context_length=4))
    with pytest.raises(ValueError, match="requires a GPT"):
        train(model, data, data, TrainConfig(mode="sequence"))


def test_all_offsets_sampler_has_constant_target_multiplicity_including_edges():
    tok = CharacterTokenizer.fit(["abcdef"])
    data = WindowDataset(["abcdef", "a", ""], tok, 4)
    rows = SequenceDataset(data, "all_offsets")
    locations = rows.target_locations(range(len(rows)))
    counts = torch.bincount(locations[locations >= 0], minlength=len(data.tokens))
    assert (counts[data.positions] == 4).all()
    assert (counts[data.tokens == BOS] == 0).all()
    x, y = rows.batch(range(len(rows)))
    assert not (x == EOS).any() and not (y == BOS).any()
    assert torch.equal(x[y != IGNORE], data.tokens[locations[locations >= 0] - 1])


def test_block_diagnostic_only_scores_each_label_once_at_both_alignments():
    from language_model_lab.diagnostics import block_evaluation

    tok = CharacterTokenizer.fit(["abcdef"])
    data = WindowDataset(["abcdef", "a"], tok, 4)
    model = build_model(ModelConfig(vocab_size=tok.vocab_size, context_length=4, embedding_dim=8))
    for first in [1, 2, 4]:
        blocks = SequenceDataset(data, first_length=first)
        x, y = blocks.batch(range(len(blocks)))
        terms = [
            -model(row[: j + 1][None]).log_softmax(-1)[0, labels[j]]
            for row, labels in zip(x, y)
            for j in range(len(row))
            if labels[j] != IGNORE
        ]
        result = block_evaluation(model, data, first, batch_size=2)
        assert result["targets"] == len(data) == len(terms)
        assert sum(result["context_length_histogram"]) == len(data)
        assert result["nll"] == pytest.approx(torch.stack(terms).detach().mean().item(), abs=1e-6)
