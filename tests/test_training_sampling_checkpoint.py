import pytest
import torch
from language_model_lab.models import ModelConfig, build_model
from language_model_lab.tokenizers import CharacterTokenizer, PAD, BOS, UNK
from language_model_lab.data import WindowDataset
from language_model_lab.training import TrainConfig, seed_everything, train
from language_model_lab.sampling import sampling_probabilities, generate
from language_model_lab.checkpoint import save_checkpoint, load_checkpoint


@pytest.mark.parametrize("kind", ["mlp", "gpt"])
def test_training_learns_and_is_reproducible(kind):
    tok = CharacterTokenizer.fit(["abababab", "babababa"])
    data = WindowDataset(["abababab", "babababa"], tok, 4)
    histories, states = [], []
    for _ in range(2):
        seed_everything(5)
        model = build_model(
            ModelConfig(
                kind=kind,
                vocab_size=tok.vocab_size,
                context_length=4,
                embedding_dim=16,
                hidden_dim=32,
                num_layers=1,
            )
        )
        result = train(
            model, data, data, TrainConfig(steps=40, batch_size=16, eval_every=20, seed=5, learning_rate=0.02)
        )
        histories.append(result["history"])
        states.append({k: v.clone() for k, v in model.state_dict().items()})
    assert histories[0] == histories[1]
    assert histories[0][-1]["validation_nll"] < histories[0][0]["validation_nll"] * 0.5
    for key in states[0]:
        torch.testing.assert_close(states[0][key], states[1][key], rtol=0, atol=0)


def test_top_p_includes_crossing_token():
    logits = torch.log(torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64))
    result = sampling_probabilities(logits, top_p=0.6, blocked=())
    torch.testing.assert_close(result, torch.tensor([0.625, 0.375, 0.0], dtype=torch.float64))


def test_top_k_and_greedy_exclude_reserved_tokens():
    logits = torch.tensor([100.0, 90.0, 80.0, 1.0, 3.0, 2.0])
    greedy = sampling_probabilities(logits, temperature=0)
    assert greedy[4] == 1 and greedy.sum() == 1
    result = sampling_probabilities(logits, top_k=2)
    assert torch.count_nonzero(result) == 2
    assert result[[PAD, BOS, UNK]].sum() == 0


@pytest.mark.parametrize(
    "options", [{"temperature": -1}, {"top_p": 0}, {"top_k": -1}, {"temperature": float("nan")}]
)
def test_invalid_sampling(options):
    with pytest.raises(ValueError):
        sampling_probabilities(torch.ones(8), **options)


@pytest.mark.parametrize("kind", ["mlp", "gpt"])
def test_checkpoint_and_seeded_generation(tmp_path, kind):
    tok = CharacterTokenizer.fit(["abc "])
    model = build_model(
        ModelConfig(kind=kind, vocab_size=tok.vocab_size, context_length=4, embedding_dim=16)
    ).eval()
    x = torch.tensor([[0, BOS, 4, 5]])
    save_checkpoint(tmp_path, model, tok, {"step": 2})
    restored, tokenizer, metadata = load_checkpoint(tmp_path)
    assert metadata == {"step": 2}
    torch.testing.assert_close(model(x), restored(x), rtol=0, atol=0)
    first = generate(model, tok, "abc", 30, seed=9)
    assert generate(restored, tokenizer, "abc", 30, seed=9) == first
    assert generate(model, tok, "", 0)["text"] == ""
