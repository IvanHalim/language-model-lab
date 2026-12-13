"""Add-alpha n-gram model with explicit backoff for unseen contexts."""

from collections import Counter, defaultdict
import math
import numpy as np
from .tokenizers import BOS, EOS, PAD


class NGramLM:
    def __init__(self, vocab_size, order=3, alpha=0.1):
        if vocab_size < 5 or order < 1 or alpha <= 0 or not math.isfinite(alpha):
            raise ValueError("Require vocab_size >= 5, order >= 1, finite alpha > 0.")
        self.vocab_size, self.order, self.alpha = vocab_size, order, alpha
        self.counts = [defaultdict(Counter) for _ in range(order)]

    def fit(self, documents):
        self.counts = [defaultdict(Counter) for _ in range(self.order)]
        for document in documents:
            seq = [BOS] + list(document) + [EOS]
            for position in range(1, len(seq)):
                for length in range(min(self.order - 1, position) + 1):
                    context = tuple(seq[position - length : position]) if length else ()
                    self.counts[length][context][seq[position]] += 1
        if not self.counts[0]:
            raise ValueError("Training documents cannot be empty.")
        return self

    def probabilities(self, context):
        if not self.counts[0]:
            raise ValueError("Fit the model before predicting.")
        context = [i for i in context if i != PAD]
        for length in range(min(self.order - 1, len(context)), -1, -1):
            key = tuple(context[-length:]) if length else ()
            counts = self.counts[length].get(key)
            if counts:
                values = np.full(self.vocab_size, self.alpha, dtype=np.float64)
                for token, count in counts.items():
                    values[token] += count
                return values / values.sum()
        raise RuntimeError("Missing unigram counts")

    def evaluate(self, texts, tokenizer):
        total, count = 0.0, 0
        unknowns = byte_count = character_count = 0
        for text in texts:
            byte_count += len(text.encode("utf-8"))
            character_count += len(text)
            encoded = tokenizer.encode(text)
            unknowns += encoded.count(tokenizer.unk_id)
            seq = [BOS] + encoded + [EOS]
            for pos in range(1, len(seq)):
                total -= math.log(self.probabilities(seq[max(0, pos - self.order + 1) : pos])[seq[pos]])
                count += 1
        if not count:
            raise ValueError("Evaluation documents cannot be empty.")
        return metric_summary(total, count, byte_count, unknowns, character_count)


def metric_summary(total_nll, token_count, byte_count, unknown_count=0, character_count=None):
    mean = total_nll / token_count
    return {
        "nll": mean,
        "perplexity": math.exp(mean),
        "total_nll": total_nll,
        "token_count": token_count,
        "byte_count": byte_count,
        "unknown_count": unknown_count,
        "character_count": character_count,
        "unknown_character_rate": unknown_count / character_count if character_count else None,
        "bits_per_byte": total_nll / (math.log(2) * byte_count) if byte_count and not unknown_count else None,
    }
