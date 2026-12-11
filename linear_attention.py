"""Causal attention with phi(x) = ELU(x) + 1, as in Katharopoulos et al."""

from typing import NamedTuple, Optional, Tuple

import torch
from torch import Tensor
from torch.nn import functional as F


EPSILON = 1e-6


class LinearState(NamedTuple):
    """Prefix sums of key-value outer products and key features."""

    kv: Tensor
    key_sum: Tensor


def _working_tensor(x: Tensor) -> Tensor:
    if x.dtype in (torch.float16, torch.bfloat16):
        return x.float()
    return x


def _features(x: Tensor) -> Tensor:
    return F.elu(_working_tensor(x)) + 1.0


def causal_reference_attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """Evaluate the causal kernel directly with a quadratic score matrix."""
    scores = (_features(q) @ _features(k).transpose(-2, -1)).tril()
    output = (scores @ _working_tensor(v)) / (scores.sum(dim=-1, keepdim=True) + EPSILON)
    return output.to(v.dtype)


def _chunk_prefix_sums(x: Tensor) -> Tensor:
    """Sum chunks strictly before the current chunk along dimension 2."""
    return torch.cat((torch.zeros_like(x[:, :, :1]), x[:, :, :-1].cumsum(dim=2)), dim=2)


def causal_linear_attention(q: Tensor, k: Tensor, v: Tensor, chunk_size: int = 32) -> Tensor:
    """Evaluate the same kernel using parallel chunks and inter-chunk prefix sums.

    Inputs are [batch, heads, tokens, channels]. Query and key channel counts
    match. The value channel count can differ. Chunk size is independent of T.
    """
    batch, heads, tokens, _ = q.shape
    if not tokens or chunk_size < 1:
        raise ValueError("tokens and chunk_size must be positive")
    chunk_size = min(chunk_size, tokens)
    padding = (-tokens) % chunk_size

    def chunks(x: Tensor) -> Tensor:
        # Pad after mapping the features so the extra keys contribute zero.
        if padding:
            x = F.pad(x, (0, 0, 0, padding))
        return x.reshape(batch, heads, -1, chunk_size, x.shape[-1])

    q_chunks, k_chunks, v_chunks = chunks(_features(q)), chunks(_features(k)), chunks(_working_tensor(v))
    keys_transposed = k_chunks.transpose(-2, -1)

    local_scores = (q_chunks @ keys_transposed).tril()
    previous_kv = _chunk_prefix_sums(keys_transposed @ v_chunks)
    previous_keys = _chunk_prefix_sums(k_chunks.sum(dim=-2))

    numerator = local_scores @ v_chunks + q_chunks @ previous_kv
    denominator = local_scores.sum(dim=-1) + (q_chunks @ previous_keys.unsqueeze(-1)).squeeze(-1)
    output = numerator / (denominator.unsqueeze(-1) + EPSILON)
    return output.reshape(batch, heads, tokens + padding, v.shape[-1])[:, :, :tokens].to(v.dtype)


def state_from_prefix(k: Tensor, v: Tensor) -> LinearState:
    """Summarize [batch, heads, prefix tokens, channels] for future decoding."""
    keys = _features(k)
    return LinearState(keys.transpose(-2, -1) @ _working_tensor(v), keys.sum(dim=-2))


def linear_attention_step(
    q: Tensor, k: Tensor, v: Tensor, state: Optional[LinearState] = None
) -> Tuple[Tensor, LinearState]:
    """Process one token per batch and head, including its key and value."""
    query, key = _features(q), _features(k)
    kv = key.unsqueeze(-1) * _working_tensor(v).unsqueeze(-2)
    if state is not None:
        kv = state.kv + kv
        key = state.key_sum + key

    numerator = (query.unsqueeze(-2) @ kv).squeeze(-2)
    denominator = (query * key).sum(dim=-1, keepdim=True)
    output = numerator / (denominator + EPSILON)
    return output.to(v.dtype), LinearState(kv, key)
