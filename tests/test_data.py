import pytest
from language_model_lab.data import load_documents, split_documents, WindowDataset
from language_model_lab.tokenizers import CharacterTokenizer, BOS, EOS, PAD


def test_split_disjoint_complete_reproducible():
    documents = load_documents()
    a, manifest = split_documents(documents)
    b, other = split_documents(documents)
    assert a == b and manifest == other
    assert len(a["train"]) == 288 and len(a["validation"]) == len(a["test"]) == 36
    assert set(a["train"]).isdisjoint(a["validation"])
    assert set(a["train"]).isdisjoint(a["test"])
    assert set(a["validation"]).isdisjoint(a["test"])
    assert sorted(i for ids in manifest["indices"].values() for i in ids) == list(range(len(documents)))


def test_windows_respect_boundaries_and_predict_every_target_once():
    texts = ["ab", "c"]
    tok = CharacterTokenizer.fit(texts)
    data = WindowDataset(texts, tok, 3)
    x, y = data.batch(range(len(data)))
    a, b, c = tok.encode("abc")
    assert x.tolist() == [[PAD, PAD, BOS], [PAD, BOS, a], [BOS, a, b], [PAD, PAD, BOS], [PAD, BOS, c]]
    assert y.tolist() == [a, b, EOS, c, EOS]
    assert data.byte_count == 3


def test_context_truncates_from_left():
    tok = CharacterTokenizer.fit(["abcd"])
    data = WindowDataset(["abcd"], tok, 2)
    assert data[-1][0].tolist() == tok.encode("cd")
    assert data[-1][1] == EOS


def test_duplicate_corpus_rejected(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text("\n".join(['{"text":"duplicate"}'] * 10))
    with pytest.raises(ValueError, match="Duplicate"):
        load_documents(path)


def test_malformed_record_explains_line(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"text": 4}')
    with pytest.raises(ValueError, match="line 1"):
        load_documents(path)
