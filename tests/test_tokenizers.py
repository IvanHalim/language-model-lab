import json
import pytest
from language_model_lab.tokenizers import (
    CharacterTokenizer,
    ByteTokenizer,
    BPETokenizer,
    tokenizer_from_dict,
    merge_pair,
    UNK,
)


@pytest.mark.parametrize("text", ["", "hello world", "你好, Jakarta! 🌱", "a\n\t b", "aaaaa"])
@pytest.mark.parametrize("kind", ["char", "byte", "bpe"])
def test_roundtrip_and_serialization(text, kind, tmp_path):
    tok = {
        "char": lambda: CharacterTokenizer.fit([text]),
        "byte": ByteTokenizer,
        "bpe": lambda: BPETokenizer.fit([text, text], 12),
    }[kind]()
    assert tok.decode(tok.encode(text)) == text
    path = tmp_path / "tokenizer.json"
    tok.save(path)
    loaded = tokenizer_from_dict(json.loads(path.read_text(encoding="utf-8")))
    assert loaded.encode(text) == tok.encode(text)
    assert loaded.decode(loaded.encode(text)) == text


def test_character_vocab_fitted_only_on_training():
    tok = CharacterTokenizer.fit(["abc"])
    assert tok.encode("z") == [UNK]
    assert tok.decode(tok.encode("z")) == "�"


def test_nonoverlapping_bpe_merge():
    assert merge_pair([4, 4, 4, 4, 4], (4, 4), 260) == [260, 260, 4]


def test_bpe_is_deterministic_and_compresses():
    texts = ["banana banana", "bandana banana"]
    a, b = BPETokenizer.fit(texts, 10), BPETokenizer.fit(texts, 10)
    assert a.to_dict() == b.to_dict()
    assert len(a.encode(texts[0])) < len(ByteTokenizer().encode(texts[0]))
    assert a.decode(a.encode("unseen 🐱")) == "unseen 🐱"


def test_invalid_bpe_reference():
    with pytest.raises(ValueError):
        BPETokenizer([(900, 4)])
