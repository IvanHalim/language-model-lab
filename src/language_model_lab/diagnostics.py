"""Paired context and position interventions on the same next-token targets."""

import torch
from torch.nn import functional as F

from .data import IGNORE, SequenceDataset, WindowDataset, corpus_splits, fingerprint, load_records
from .models import MiniGPT
from .tokenizers import PAD
from .training import EVALUATION_PROTOCOL, evaluate


def original_split(corpus, metadata):
    if metadata.get("evaluation_protocol", EVALUATION_PROTOCOL) != EVALUATION_PROTOCOL:
        raise ValueError("Unsupported checkpoint evaluation protocol.")
    splits, manifest = corpus_splits(corpus, metadata["split_seed"], metadata.get("group_by"))
    if manifest["corpus_sha256"] != metadata.get("corpus_sha256"):
        raise ValueError("Corpus fingerprint differs from this checkpoint's training corpus.")
    if "split_sha256" in metadata and fingerprint(manifest) != metadata["split_sha256"]:
        raise ValueError("Split fingerprint differs from this checkpoint's training split.")
    return splits, manifest


def external_evaluation(model, tokenizer, corpus, metadata):
    texts = [record["text"] for record in load_records(corpus)]
    data = WindowDataset(texts, tokenizer, model.config.context_length)
    return {
        "protocol": "external corpus, all documents, frozen checkpoint tokenizer, maximal local history",
        "training_corpus_sha256": metadata.get("corpus_sha256"),
        "training_split_sha256": metadata.get("split_sha256"),
        "tokenizer_kind": tokenizer.to_dict()["kind"],
        "tokenizer_sha256": fingerprint(tokenizer.to_dict()),
        "context_length": model.config.context_length,
        "evaluation_corpus_sha256": fingerprint(texts),
        "documents": len(texts),
        **evaluate(model, data),
    }


@torch.no_grad()
def position_diagnostic(model, data, keep, batch_size=128):
    """Score each target once per condition. Only position embeddings differ between suffix arms."""
    if not isinstance(model, MiniGPT) or data.context_length != model.config.context_length:
        raise ValueError("Use a GPT and windows matching its trained context length.")
    width = data.context_length
    if not 1 <= keep < width or batch_size < 1:
        raise ValueError("Use 1 <= keep < context_length and a positive batch_size.")
    names = ("full", "suffix_reset", "suffix_retained")
    groups = {
        k: {"targets": 0, **dict.fromkeys(names, 0.0)}
        for k in ("all", "prefix", "partial_history", "full_window")
    }
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        for start in range(0, len(data), batch_size):
            x, y = data.batch(range(start, min(start + batch_size, len(data))))
            x, y = x.to(device), y.to(device)
            length = (x != PAD).sum(1)
            positions = ((x != PAD).long().cumsum(1) - 1).clamp(min=0)
            suffix = x[:, -keep:]
            logits = (
                model(x),
                model(suffix),
                model.sequence_logits(suffix, position_ids=positions[:, -keep:])[:, -1],
            )
            losses = [F.cross_entropy(z, y, reduction="none").double() for z in logits]
            masks = (length > 0, length <= keep, (length > keep) & (length < width), length == width)
            for group, mask in zip(groups.values(), masks):
                group["targets"] += int(mask.sum())
                for name, loss in zip(names, losses):
                    group[name] += loss[mask].sum().item()
    finally:
        model.train(was_training)
    for group in groups.values():
        for name in names:
            group[name] = group[name] / group["targets"] if group["targets"] else None
    return {"context_length": width, "keep": keep, "units": "nats per target", "groups": groups}


@torch.no_grad()
def block_evaluation(model, data, first_length, batch_size=128):
    """Diagnostic only: score disjoint target blocks, restarting context at each block.

    first_length=C uses the fixed training alignment; C/2 shifts subsequent cuts.
    Shorter available histories distinguish both protocols from sliding evaluation.
    """
    if not isinstance(model, MiniGPT) or batch_size < 1:
        raise ValueError("Block evaluation requires a GPT and a positive batch size.")
    blocks = SequenceDataset(data, first_length=first_length)
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    lengths = torch.zeros(data.context_length + 1, dtype=torch.long)
    try:
        for start in range(0, len(blocks), batch_size):
            x, y = blocks.batch(range(start, min(start + batch_size, len(blocks))))
            scored = y != IGNORE
            logits = model.sequence_logits(x.to(device))
            losses = F.cross_entropy(
                logits.flatten(0, 1), y.flatten().to(device), ignore_index=IGNORE, reduction="none"
            )
            total += losses.double().sum().item()
            count += int(scored.sum())
            lengths += torch.bincount((x != PAD).cumsum(1)[scored], minlength=len(lengths))
    finally:
        model.train(was_training)
    return {
        "first_block_length": first_length,
        "targets": count,
        "nll": total / count,
        "context_length_histogram": lengths.tolist(),
    }
