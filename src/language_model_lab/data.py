"""Document-disjoint splits and exactly one next-token example per target."""

from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path
import random
import torch
from torch.utils.data import Dataset
from .tokenizers import BOS, EOS, PAD


def bundled_corpus():
    return Path(str(files("language_model_lab").joinpath("assets/field_notes.jsonl")))


def load_documents(path=None):
    path = bundled_corpus() if path is None else Path(path)
    documents = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("text"), str)
                or not item["text"].strip()
            ):
                raise ValueError("Each record needs a nonempty text string")
        except (ValueError, TypeError) as error:
            raise ValueError(f"Invalid JSONL record at line {line_number}: {error}") from error
        documents.append(item["text"])
    if len(documents) < 10:
        raise ValueError("Provide at least 10 nonempty documents for train/validation/test splitting.")
    if len(set(documents)) != len(documents):
        raise ValueError("Duplicate documents found; deduplicate the corpus before splitting.")
    return documents


def fingerprint(documents):
    # JSON avoids ambiguity from document separators embedded in text.
    return sha256(json.dumps(documents, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def split_documents(documents, seed=42):
    if len(documents) < 10 or len(set(documents)) != len(documents):
        raise ValueError("Need at least 10 distinct documents.")
    order = list(range(len(documents)))
    random.Random(seed).shuffle(order)
    a, b = int(0.8 * len(order)), int(0.9 * len(order))
    ids = {"train": order[:a], "validation": order[a:b], "test": order[b:]}
    splits = {k: [documents[i] for i in v] for k, v in ids.items()}
    manifest = {
        "seed": seed,
        "corpus_sha256": fingerprint(documents),
        "indices": ids,
        "document_sha256": [sha256(t.encode()).hexdigest() for t in documents],
    }
    return splits, manifest


class WindowDataset(Dataset):
    """Left-padded contexts ending immediately before each target, including EOS.

    Contexts never cross a document boundary. Every text token and EOS is a target
    exactly once. Windows are built on access so memory scales with token count,
    not token count times context length.
    """

    def __init__(self, texts, tokenizer, context_length):
        if context_length < 1:
            raise ValueError("context_length must be positive")
        self.context_length = context_length
        self.texts = list(texts)
        self.byte_count = sum(len(t.encode("utf-8")) for t in self.texts)
        self.unknown_count = sum(tokenizer.encode(t).count(tokenizer.unk_id) for t in self.texts)
        tokens, positions, starts = [], [], []
        for text in self.texts:
            start = len(tokens)
            encoded = [BOS] + tokenizer.encode(text) + [EOS]
            tokens.extend(encoded)
            positions.extend(range(start + 1, start + len(encoded)))
            starts.extend([start] * (len(encoded) - 1))
        self.tokens = torch.tensor(tokens, dtype=torch.long)
        self.positions = torch.tensor(positions, dtype=torch.long)
        self.starts = torch.tensor(starts, dtype=torch.long)
        self.offsets = torch.arange(-context_length, 0)
        if not positions:
            raise ValueError("Dataset must contain at least one document.")

    def __len__(self):
        return len(self.positions)

    def batch(self, indices):
        indices = torch.as_tensor(indices, dtype=torch.long)
        positions = self.positions[indices]
        locations = positions[:, None] + self.offsets
        valid = locations >= self.starts[indices, None]
        x = self.tokens[locations.clamp(min=0)].masked_fill(~valid, PAD)
        return x, self.tokens[positions]

    def __getitem__(self, index):
        x, y = self.batch([index])
        return x[0], y[0]
