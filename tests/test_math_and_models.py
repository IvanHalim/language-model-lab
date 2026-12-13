import math
import numpy as np
import pytest
import torch
from torch.nn import functional as F
from language_model_lab.models import ModelConfig, build_model
from language_model_lab.ngram import NGramLM, metric_summary
from language_model_lab.tokenizers import CharacterTokenizer, BOS, EOS
from language_model_lab.data import WindowDataset
from language_model_lab.training import evaluate


def test_ngram_matches_hand_calculation():
    model = NGramLM(6, order=1, alpha=1).fit([[4, 4]])
    p = model.probabilities([BOS])
    np.testing.assert_allclose(p, [1 / 9, 1 / 9, 1 / 9, 2 / 9, 3 / 9, 1 / 9])
    assert math.isclose(p.sum(), 1)


def test_ngram_backoff_and_eos():
    model = NGramLM(7, order=3, alpha=0.1).fit([[4, 5]])
    np.testing.assert_allclose(model.probabilities([6, 6]), model.probabilities([]))
    assert model.probabilities([4, 5]).argmax() == EOS
    assert model.probabilities([BOS]).argmax() == 4


def test_ngram_refit_resets_counts():
    model = NGramLM(7).fit([[4]]).fit([[5]])
    assert model.probabilities([BOS]).argmax() == 5


def test_metrics_units_and_unknowns():
    result = metric_summary(4 * math.log(2), 2, 4)
    assert result["perplexity"] == pytest.approx(4)
    assert result["bits_per_byte"] == pytest.approx(1)
    assert metric_summary(1, 2, 4, 1)["bits_per_byte"] is None


def test_causal_invariance_and_normalized_attention():
    model = build_model(ModelConfig(vocab_size=12, context_length=8, embedding_dim=16, num_layers=2)).eval()
    a = torch.tensor([[BOS, 4, 5, 6, 7]])
    b = torch.tensor([[BOS, 4, 5, 9, 10]])
    logits, attention = model.sequence_logits(a, True)
    other = model.sequence_logits(b)
    torch.testing.assert_close(logits[:, :3], other[:, :3], rtol=0, atol=0)
    for weights in attention:
        assert torch.count_nonzero(torch.triu(weights, diagonal=1)) == 0
        torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights.sum(-1)))


def test_left_padding_does_not_change_gpt_predictions():
    model = build_model(ModelConfig(vocab_size=12, context_length=8, embedding_dim=16)).eval()
    short = torch.tensor([[BOS, 4, 5]])
    padded = torch.tensor([[0, 0, BOS, 4, 5]])
    torch.testing.assert_close(model(short), model(padded), rtol=1e-5, atol=1e-6)
    _, weights = model.sequence_logits(padded, True)
    for w in weights:
        assert torch.isfinite(w).all()
        assert (w[..., :2] == 0).all()


@pytest.mark.parametrize("kind", ["gpt", "mlp"])
def test_gradients_are_finite_and_reach_embeddings(kind):
    model = build_model(ModelConfig(kind=kind, vocab_size=12, context_length=4, embedding_dim=16))
    loss = F.cross_entropy(model(torch.tensor([[0, BOS, 4, 5], [BOS, 6, 7, 8]])), torch.tensor([6, 9]))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    embedding = model.token_embedding if kind == "gpt" else model.embedding
    assert embedding.weight.grad.abs().sum() > 0


def test_full_evaluation_weighting_and_batch_invariance():
    tok = CharacterTokenizer.fit(["aba", "b"])
    data = WindowDataset(["aba", "b"], tok, 4)
    model = build_model(ModelConfig(kind="mlp", vocab_size=tok.vocab_size, context_length=4, embedding_dim=8))
    x, y = data.batch(range(len(data)))
    manual = F.cross_entropy(model(x), y, reduction="none").double().sum().item()
    result = evaluate(model, data, batch_size=4)
    assert result["total_nll"] == pytest.approx(manual, rel=1e-6)
    assert result["token_count"] == 6  # four text tokens + two EOS
    assert evaluate(model, data, batch_size=1)["nll"] == pytest.approx(result["nll"], abs=1e-6)
    assert model.training  # evaluation restores caller's mode


@pytest.mark.parametrize("kwargs", [{"context_length": 0}, {"embedding_dim": 7}, {"dropout": 1}])
def test_model_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        ModelConfig(**kwargs)


def test_ngram_streaming_documents_keep_byte_and_character_denominators():
    tok = CharacterTokenizer.fit(["éa"])
    model = NGramLM(tok.vocab_size).fit([tok.encode("éa")])
    result = model.evaluate(iter(["éa", "a"]), tok)
    assert result == model.evaluate(["éa", "a"], tok)
    assert result["byte_count"] == 4 and result["character_count"] == 3
