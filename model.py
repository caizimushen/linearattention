"""A decoder-only language model with two interchangeable attention operators."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from linear_attention import causal_linear_attention


METHODS = ("softmax", "linear")


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    context: int = 128
    width: int = 128
    heads: int = 4
    layers: int = 3
    chunk_size: int = 32

    def __post_init__(self) -> None:
        if min(self.vocab_size, self.context, self.width, self.heads, self.layers, self.chunk_size) < 1:
            raise ValueError("model dimensions must be positive")
        if self.width % self.heads != 0:
            raise ValueError("model width must be divisible by the number of heads")


class DecoderBlock(nn.Module):
    def __init__(self, config: ModelConfig, method: str) -> None:
        super().__init__()
        self.heads = config.heads
        self.chunk_size = config.chunk_size
        self.method = method
        self.attention_norm = nn.LayerNorm(config.width)
        self.qkv = nn.Linear(config.width, 3 * config.width)
        self.projection = nn.Linear(config.width, config.width)
        self.feedforward_norm = nn.LayerNorm(config.width)
        self.feedforward = nn.Sequential(
            nn.Linear(config.width, 4 * config.width),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * config.width, config.width),
        )

    def forward(self, x: Tensor) -> Tensor:
        batch, tokens, width = x.shape
        qkv = self.qkv(self.attention_norm(x)).reshape(batch, tokens, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if self.method == "linear":
            attended = causal_linear_attention(q, k, v, self.chunk_size)
        else:
            attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.projection(attended.transpose(1, 2).reshape(batch, tokens, width))
        return x + self.feedforward(self.feedforward_norm(x))


class CharacterTransformer(nn.Module):
    def __init__(self, config: ModelConfig, method: str) -> None:
        super().__init__()
        if method not in METHODS:
            raise ValueError(f"unknown attention method: {method}")
        self.token_embedding = nn.Embedding(config.vocab_size, config.width)
        self.position_embedding = nn.Embedding(config.context, config.width)
        self.blocks = nn.Sequential(*(DecoderBlock(config, method) for _ in range(config.layers)))
        self.output_norm = nn.LayerNorm(config.width)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, (nn.Embedding, nn.Linear)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear):
            nn.init.zeros_(module.bias)

    def forward(self, tokens: Tensor) -> Tensor:
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.token_embedding(tokens) + self.position_embedding(positions)
        return F.linear(self.output_norm(self.blocks(x)), self.token_embedding.weight)
