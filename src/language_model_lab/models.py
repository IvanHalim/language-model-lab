"""Inspectable fixed-context neural predictor and decoder-only Transformer."""

from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from .tokenizers import PAD


@dataclass
class ModelConfig:
    kind: str = "gpt"
    vocab_size: int = 64
    context_length: int = 32
    embedding_dim: int = 48
    hidden_dim: int = 128
    num_heads: int = 4
    num_layers: int = 2
    dropout: float = 0.0

    def __post_init__(self):
        if self.kind not in {"mlp", "gpt"}:
            raise ValueError("kind must be mlp or gpt")
        for name in [
            "vocab_size",
            "context_length",
            "embedding_dim",
            "hidden_dim",
            "num_heads",
            "num_layers",
        ]:
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.vocab_size < 5:
            raise ValueError("Vocabulary must include at least one ordinary token.")
        if self.kind == "gpt" and self.embedding_dim % self.num_heads:
            raise ValueError("embedding_dim must be divisible by num_heads")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")


class NeuralPredictor(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.embedding_dim, padding_idx=PAD)
        self.network = nn.Sequential(
            nn.Linear(config.context_length * config.embedding_dim, config.hidden_dim),
            nn.Tanh(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.vocab_size),
        )

    def forward(self, ids):
        if ids.ndim != 2 or ids.shape[1] != self.config.context_length:
            raise ValueError("MLP needs a [batch, context_length] tensor.")
        return self.network(self.embedding(ids).flatten(1))


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_heads = config.num_heads
        self.qkv = nn.Linear(config.embedding_dim, 3 * config.embedding_dim)
        self.projection = nn.Linear(config.embedding_dim, config.embedding_dim)
        self.dropout = nn.Dropout(config.dropout)
        self.register_buffer(
            "causal",
            torch.tril(torch.ones(config.context_length, config.context_length, dtype=torch.bool)),
            persistent=False,
        )

    def forward(self, x, valid):
        batch, length, channels = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = [
            a.view(batch, length, self.num_heads, channels // self.num_heads).transpose(1, 2)
            for a in (q, k, v)
        ]
        scores = q @ k.transpose(-2, -1) / math.sqrt(channels // self.num_heads)
        allowed = self.causal[:length, :length][None, None] & valid[:, None, None, :]
        # PAD queries are never used for loss. Finite minimum avoids NaNs on their all-masked rows.
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
        weights = F.softmax(scores, dim=-1)
        weights = weights.masked_fill(~allowed, 0.0)
        attended = self.dropout(weights) @ v
        attended = attended.transpose(1, 2).contiguous().view(batch, length, channels)
        return self.projection(attended), weights


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.embedding_dim)
        self.norm2 = nn.LayerNorm(config.embedding_dim)
        self.attention = CausalSelfAttention(config)
        self.feedforward = nn.Sequential(
            nn.Linear(config.embedding_dim, 4 * config.embedding_dim),
            nn.GELU(),
            nn.Linear(4 * config.embedding_dim, config.embedding_dim),
            nn.Dropout(config.dropout),
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, valid):
        update, weights = self.attention(self.norm1(x), valid)
        x = x + self.dropout(update)
        return x + self.feedforward(self.norm2(x)), weights


class MiniGPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.embedding_dim, padding_idx=PAD)
        self.position_embedding = nn.Embedding(config.context_length, config.embedding_dim)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.num_layers)])
        self.norm = nn.LayerNorm(config.embedding_dim)
        self.head = nn.Linear(config.embedding_dim, config.vocab_size, bias=False)

    def sequence_logits(self, ids, return_attention=False, *, position_ids=None):
        """Ordinary positions restart at zero after cropping. Overrides are for paired diagnostics."""
        if ids.ndim != 2 or not 1 <= ids.shape[1] <= self.config.context_length:
            raise ValueError("GPT expects [batch, length] with 1 <= length <= context_length.")
        valid = ids != PAD
        if not valid.any(dim=1).all():
            raise ValueError("Each context needs at least one non-padding token (use BOS).")
        positions = (valid.long().cumsum(dim=1) - 1).clamp(min=0)
        if position_ids is not None:
            if position_ids.shape != ids.shape or position_ids.dtype != torch.long:
                raise ValueError("position_ids must be a long tensor matching ids.")
            if (position_ids < 0).any() or (position_ids >= self.config.context_length).any():
                raise ValueError("position_ids outside learned embedding table.")
            positions = position_ids
        x = self.dropout(self.token_embedding(ids) + self.position_embedding(positions))
        attention = []
        for block in self.blocks:
            x, weights = block(x, valid)
            if return_attention:
                attention.append(weights)
        logits = self.head(self.norm(x))
        return (logits, attention) if return_attention else logits

    def forward(self, ids):
        # WindowDataset left-pads, so the last position always represents real context.
        if (ids[:, -1] == PAD).any():
            raise ValueError("Use left padding: the last context token must be non-padding.")
        return self.sequence_logits(ids)[:, -1, :]


def build_model(config):
    return MiniGPT(config) if config.kind == "gpt" else NeuralPredictor(config)
