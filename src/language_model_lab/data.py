"""Document splits and two views of the same next-token prediction task."""

from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path
import random
import unicodedata

import torch
from torch.utils.data import Dataset

from .tokenizers import BOS, EOS, PAD, UNK

IGNORE = -100  # PyTorch cross_entropy ignore_index, outside the vocabulary


def bundled_corpus():
    return Path(str(files("language_model_lab").joinpath("assets/field_notes.jsonl")))


def natural_corpus():
    return Path(str(files("language_model_lab").joinpath("assets/alice.jsonl")))


def duplicate_key(text):
    """Canonical identity for grouping/import checks. Model input keeps its original text."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def load_records(path=None):
    if path is None:
        path = bundled_corpus()
    elif str(path) == "@alice":
        path = natural_corpus()
    else:
        path = Path(path)
    records = []
    seen = set()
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
        key = duplicate_key(item["text"])
        if key in seen:
            raise ValueError(f"Duplicate document at line {line_number}; deduplicate before splitting.")
        seen.add(key)
        records.append(item)
    if not records:
        raise ValueError("Provide at least one nonempty document.")
    return records


def load_documents(path=None):
    documents = [r["text"] for r in load_records(path)]
    if len(documents) < 10:
        raise ValueError("Provide at least 10 nonempty documents for train/validation/test splitting.")
    return documents


def fingerprint(documents):
    # JSON avoids ambiguity from document separators embedded in text.
    return sha256(json.dumps(documents, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def split_documents(documents, seed=42, *, groups=None, group_by=None):
    if len(documents) < 10 or len({duplicate_key(t) for t in documents}) != len(documents):
        raise ValueError("Need at least 10 distinct documents.")
    extra = {}
    if groups is None:
        order = list(range(len(documents)))
        random.Random(seed).shuffle(order)
        a, b = int(0.8 * len(order)), int(0.9 * len(order))
        ids = {"train": order[:a], "validation": order[a:b], "test": order[b:]}
    else:
        if len(groups) != len(documents) or any(not isinstance(g, str) or not g.strip() for g in groups):
            raise ValueError("Every document needs a nonempty string group.")
        order = sorted(set(groups))
        if len(order) < 3:
            raise ValueError("Need at least three distinct groups for group-disjoint splits.")
        random.Random(seed).shuffle(order)
        # Hold out at least one whole group each. Fractions are of groups, not documents.
        a = min(int(0.8 * len(order)), len(order) - 2)
        b = max(a + 1, int(0.9 * len(order)))
        assignment = {"train": order[:a], "validation": order[a:b], "test": order[b:]}
        ids = {k: [i for i, g in enumerate(groups) if g in names] for k, names in assignment.items()}
        extra = {"group_by": group_by, "groups": assignment, "group_sha256": fingerprint(list(groups))}
    splits = {k: [documents[i] for i in v] for k, v in ids.items()}
    manifest = {
        "seed": seed,
        "corpus_sha256": fingerprint(documents),
        "indices": ids,
        "document_sha256": [sha256(t.encode()).hexdigest() for t in documents],
        **extra,
    }
    return splits, manifest


def corpus_splits(corpus=None, seed=42, group_by=None):
    records = load_records(corpus)
    if group_by is None and (
        str(corpus) == "@alice" or (corpus and Path(corpus).resolve() == natural_corpus().resolve())
    ):
        group_by = "chapter"
    groups = [r.get(group_by) for r in records] if group_by else None
    return split_documents([r["text"] for r in records], seed, groups=groups, group_by=group_by)


class WindowDataset(Dataset):
    """One left-padded maximal document-local context per text token and EOS.

    Adjacent evaluation windows can share input tokens. Only the final logit in
    each window is scored, so every target gets its full available history once.
    """

    def __init__(self, texts, tokenizer, context_length):
        if context_length < 1:
            raise ValueError("context_length must be positive")
        self.context_length = context_length
        self.texts = list(texts)
        self.character_count = sum(map(len, self.texts))
        self.byte_count = sum(len(t.encode("utf-8")) for t in self.texts)
        self.unknown_count = 0
        tokens, positions, starts, byte_lengths = [], [], [], []
        self.doc_ranges = []
        for text in self.texts:
            start = len(tokens)
            ids = tokenizer.encode(text)
            self.unknown_count += ids.count(UNK)
            tokens.extend([BOS, *ids, EOS])
            byte_lengths.extend([0, *tokenizer.byte_lengths(text, ids), 0])
            stop = len(tokens)
            self.doc_ranges.append((start, stop))
            positions.extend(range(start + 1, stop))
            starts.extend([start] * (stop - start - 1))
        self.tokens = torch.tensor(tokens, dtype=torch.long)
        self.positions = torch.tensor(positions, dtype=torch.long)
        self.starts = torch.tensor(starts, dtype=torch.long)
        self.byte_lengths = torch.tensor(byte_lengths, dtype=torch.long)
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

    def mean_context_bytes(self):
        prefix = torch.cat([torch.zeros(1, dtype=torch.long), self.byte_lengths.cumsum(0)])
        first = torch.maximum(self.positions - self.context_length, self.starts)
        return (prefix[self.positions] - prefix[first]).double().mean().item()


class SequenceDataset(Dataset):
    """Partition each document's *targets* into consecutive blocks of at most C.

    Inputs are the tokens one place to the left of those targets. A later block
    starts with the preceding real token. Its local positions start at zero.
    The tail is right padded. Documents never share a row. all_offsets offers
    every possible alignment for training. Only fixed partitions score each target once.
    """

    def __init__(self, windows, layout="fixed", *, first_length=None):
        self.windows = windows
        width = windows.context_length
        if layout not in {"fixed", "all_offsets"}:
            raise ValueError("Unknown sequence block layout.")
        if first_length is not None and (layout != "fixed" or not 1 <= first_length <= width):
            raise ValueError("first_length must be in [1, C] for a fixed partition.")
        # All integer starts from 1-C through N-1 intersect a document of N targets.
        # Each target belongs to exactly C such rows. Clip each row to the document.
        first_width = 1 if layout == "all_offsets" else (first_length or width)
        stride = 1 if layout == "all_offsets" else width
        starts, lengths = [], []
        for bos, stop in windows.doc_ranges:
            first = bos + 1
            for virtual in range(first - (width - first_width), stop, stride):
                left = max(first, virtual)
                starts.append(left)
                lengths.append(min(stop, virtual + width) - left)
        self.starts = torch.tensor(starts)
        self.lengths = torch.tensor(lengths)
        self.offsets = torch.arange(width)

    def __len__(self):
        return len(self.starts)

    def target_locations(self, indices):
        indices = torch.as_tensor(indices, dtype=torch.long)
        locations = self.starts[indices, None] + self.offsets
        return locations.masked_fill(self.offsets >= self.lengths[indices, None], -1)

    def shifted(self, locations):
        tokens = self.windows.tokens
        x = tokens[(locations - 1).clamp(min=0)].masked_fill(locations < 0, PAD)
        y = tokens[locations.clamp(min=0)].masked_fill(locations < 0, IGNORE)
        return x, y

    def batch(self, indices):
        return self.shifted(self.target_locations(indices))

    def __getitem__(self, index):
        x, y = self.batch([index])
        return x[0], y[0]
