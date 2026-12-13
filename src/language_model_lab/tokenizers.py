"""Small, deterministic tokenizers. Learned vocabulary is fitted on training text only."""

from collections import Counter
import json
from pathlib import Path

PAD, UNK, BOS, EOS = range(4)
SPECIAL = ["<pad>", "<unk>", "<bos>", "<eos>"]


class Tokenizer:
    pad_id, unk_id, bos_id, eos_id = PAD, UNK, BOS, EOS

    def to_dict(self):
        raise NotImplementedError

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    def label(self, index):
        if index < 4:
            return SPECIAL[index]
        return self.decode([index]).replace("\n", "↵").replace(" ", "␠")


class CharacterTokenizer(Tokenizer):
    """One Unicode code point per token. Unseen characters map to UNK."""

    def __init__(self, characters):
        self.characters = list(characters)
        if len(set(self.characters)) != len(self.characters) or any(len(c) != 1 for c in self.characters):
            raise ValueError("Character vocabulary must contain unique code points.")
        self.lookup = {c: i + 4 for i, c in enumerate(self.characters)}
        self.vocab_size = 4 + len(self.characters)

    @classmethod
    def fit(cls, texts):
        return cls(sorted(set("".join(texts))))

    def encode(self, text):
        return [self.lookup.get(c, UNK) for c in text]

    def byte_lengths(self, text, ids):
        return [len(c.encode("utf-8")) for c in text]

    def decode(self, ids):
        return "".join(self.characters[i - 4] if i >= 4 else "�" if i == UNK else "" for i in ids)

    def to_dict(self):
        return {"kind": "char", "characters": self.characters}


class ByteTokenizer(Tokenizer):
    """Lossless UTF-8 input encoding; generated invalid byte sequences decode with replacement."""

    vocab_size = 260

    def encode(self, text):
        return [b + 4 for b in text.encode("utf-8")]

    def byte_lengths(self, text, ids):
        return [1] * len(ids)

    def decode(self, ids):
        return bytes(i - 4 for i in ids if i >= 4).decode("utf-8", errors="replace")

    def label(self, index):
        if index < 4:
            return SPECIAL[index]
        b = index - 4
        return super().label(index) if 32 <= b < 127 else f"0x{b:02x}"

    def to_dict(self):
        return {"kind": "byte"}


def merge_pair(sequence, pair, new_id):
    """Replace non-overlapping occurrences, scanning left to right."""
    out, i = [], 0
    while i < len(sequence):
        if i + 1 < len(sequence) and (sequence[i], sequence[i + 1]) == tuple(pair):
            out.append(new_id)
            i += 2
        else:
            out.append(sequence[i])
            i += 1
    return out


class BPETokenizer(ByteTokenizer):
    """Educational byte-pair encoding; no regex pretokenization or external tokenizer dependency."""

    def __init__(self, merges=()):
        self.merges = [tuple(p) for p in merges]
        self.pieces = {i + 4: bytes([i]) for i in range(256)}
        for index, (left, right) in enumerate(self.merges, 260):
            if left not in self.pieces or right not in self.pieces:
                raise ValueError("BPE merge references a token that does not exist yet.")
            self.pieces[index] = self.pieces[left] + self.pieces[right]
        self.vocab_size = 260 + len(self.merges)

    @classmethod
    def fit(cls, texts, num_merges=32):
        if num_merges < 0:
            raise ValueError("num_merges must be non-negative")
        sequences = [ByteTokenizer().encode(t) for t in texts]
        merges = []
        for new_id in range(260, 260 + num_merges):
            counts = Counter(pair for seq in sequences for pair in zip(seq, seq[1:]))
            if not counts:
                break
            # Stable tie-break independent of dictionary insertion order.
            pair = min(counts, key=lambda p: (-counts[p], p))
            if counts[pair] < 2:
                break
            merges.append(pair)
            sequences = [merge_pair(seq, pair, new_id) for seq in sequences]
        return cls(merges)

    def encode(self, text):
        ids = super().encode(text)
        for new_id, pair in enumerate(self.merges, 260):
            ids = merge_pair(ids, pair, new_id)
        return ids

    def byte_lengths(self, text, ids):
        return [len(self.pieces[i]) for i in ids]

    def decode(self, ids):
        return b"".join(self.pieces[i] for i in ids if i >= 4).decode("utf-8", errors="replace")

    def label(self, index):
        if index < 260:
            return super().label(index)
        return (
            self.pieces[index].decode("utf-8", errors="backslashreplace").replace(" ", "␠").replace("\n", "↵")
        )

    def to_dict(self):
        return {"kind": "bpe", "merges": [list(p) for p in self.merges]}


def tokenizer_from_dict(state):
    kind = state["kind"]
    if kind == "char":
        return CharacterTokenizer(state["characters"])
    if kind == "byte":
        return ByteTokenizer()
    if kind == "bpe":
        return BPETokenizer(state["merges"])
    raise ValueError(f"Unknown tokenizer: {kind}")


def fit_tokenizer(kind, texts, num_merges=32):
    if kind == "char":
        return CharacterTokenizer.fit(texts)
    if kind == "byte":
        return ByteTokenizer()
    if kind == "bpe":
        return BPETokenizer.fit(texts, num_merges)
    raise ValueError(f"Unknown tokenizer: {kind}")
