"""Sampling controls affect generated text, not the raw-model evaluation loss."""

import math
import torch
from .tokenizers import BOS, EOS, PAD, UNK


def sampling_probabilities(logits, temperature=1.0, top_k=0, top_p=1.0, blocked=(PAD, UNK, BOS)):
    if logits.ndim != 1 or not torch.isfinite(logits).all():
        raise ValueError("Expected a finite one-dimensional logits tensor.")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative (0 = greedy)")
    if not isinstance(top_k, int) or top_k < 0 or not 0 < top_p <= 1:
        raise ValueError("top_k must be a nonnegative integer and top_p must be in (0, 1]")
    scores = logits.detach().double().clone()
    scores[list(blocked)] = -torch.inf
    if not torch.isfinite(scores).any():
        raise ValueError("At least one token must be allowed.")
    if temperature == 0:
        result = torch.zeros_like(scores)
        result[scores.argmax()] = 1
        return result
    scores /= temperature
    if top_k:
        k = min(top_k, int(torch.isfinite(scores).sum()))
        _, indices = torch.topk(scores, k)
        keep = torch.zeros_like(scores, dtype=torch.bool)
        keep[indices] = True
        scores[~keep] = -torch.inf
    if top_p < 1:
        sorted_scores, indices = torch.sort(scores, descending=True)
        probs = torch.softmax(sorted_scores, dim=-1)
        # Include the first token that crosses the requested cumulative mass.
        remove = probs.cumsum(0) - probs >= top_p
        scores[indices[remove]] = -torch.inf
    return torch.softmax(scores, dim=-1)


def context_tensor(ids, context_length, device="cpu"):
    ids = list(ids)[-context_length:]
    if not ids:
        ids = [BOS]
    return torch.tensor([[PAD] * (context_length - len(ids)) + ids], dtype=torch.long, device=device)


@torch.no_grad()
def next_logits(model, tokenizer, prompt):
    device = next(model.parameters()).device
    ids = [BOS] + tokenizer.encode(prompt)
    was_training = model.training
    model.eval()
    try:
        return model(context_tensor(ids, model.config.context_length, device))[0].cpu()
    finally:
        model.train(was_training)


@torch.no_grad()
def generate(model, tokenizer, prompt="", max_new_tokens=120, temperature=0.8, top_k=0, top_p=1.0, seed=42):
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative")
    device = next(model.parameters()).device
    ids = [BOS] + tokenizer.encode(prompt)
    generated = []
    generator = torch.Generator().manual_seed(seed)
    was_training = model.training
    model.eval()
    stopped = False
    try:
        for _ in range(max_new_tokens):
            logits = model(context_tensor(ids, model.config.context_length, device))[0].cpu()
            probs = sampling_probabilities(logits, temperature, top_k, top_p)
            token = torch.multinomial(probs, 1, generator=generator).item()
            if token == EOS:
                stopped = True
                break
            generated.append(token)
            ids.append(token)
    finally:
        model.train(was_training)
    # Preserve the original prompt, including any out-of-vocabulary characters.
    completion = tokenizer.decode(generated)
    return {
        "prompt": prompt,
        "completion": completion,
        "text": prompt + completion,
        "token_ids": generated,
        "stopped_on_eos": stopped,
        "unknown_prompt_tokens": tokenizer.encode(prompt).count(UNK),
    }
