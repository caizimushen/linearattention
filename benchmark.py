"""Measure causal attention prefill and cached single-token decoding."""

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Callable

import torch
from torch import Tensor
from torch.nn import functional as F

from linear_attention import (
    causal_linear_attention,
    causal_reference_attention,
    linear_attention_step,
    state_from_prefix,
)
from runtime import environment_metadata, select_device, synchronize, write_json


@dataclass(frozen=True)
class BenchmarkConfig:
    prefill_lengths: tuple[int, ...] = (128, 256, 512, 1024, 2048, 4096)
    decode_lengths: tuple[int, ...] = (128, 512, 2048, 8192, 32768, 131072)
    heads: int = 4
    head_width: int = 32
    chunk_size: int = 32
    warmup: int = 6
    rounds: int = 7
    prefill_calls: int = 10
    decode_calls: int = 50
    seed: int = 123

    def __post_init__(self) -> None:
        counts = (self.heads, self.head_width, self.chunk_size, self.rounds, self.prefill_calls, self.decode_calls)
        if min(counts) < 1 or self.warmup < 0:
            raise ValueError("dimensions and repeat counts must be positive; warmup may be zero")
        for lengths in (self.prefill_lengths, self.decode_lengths):
            if not lengths or min(lengths) < 1 or len(lengths) != len(set(lengths)):
                raise ValueError("sequence lengths must be distinct positive integers")
        if self.seed < 0 or self.seed > 2**32 - 1:
            raise ValueError("seed must be an unsigned 32-bit integer")


def _max_errors(device: torch.device, rng: torch.Generator, chunk_size: int) -> dict:
    q = torch.randn(2, 3, 97, 16, generator=rng, device=device)
    k = torch.randn(q.shape, generator=rng, device=device)
    v = torch.randn(2, 3, 97, 24, generator=rng, device=device)
    reference = causal_reference_attention(q, k, v)
    parallel = causal_linear_attention(q, k, v, chunk_size)
    outputs = []
    state = None
    for query, key, value in zip(q.unbind(2), k.unbind(2), v.unbind(2)):
        output, state = linear_attention_step(query, key, value, state)
        outputs.append(output)
    recurrent = torch.stack(outputs, dim=2)
    return {
        "qk_shape": list(q.shape),
        "v_shape": list(v.shape),
        "parallel_max_abs_error": (parallel - reference).abs().max().item(),
        "recurrent_max_abs_error": (recurrent - reference).abs().max().item(),
    }


def _measure(operation: Callable, config: BenchmarkConfig, calls: int, device: torch.device) -> dict:
    for _ in range(config.warmup):
        operation()
    synchronize(device)
    samples = []
    for _ in range(config.rounds):
        start = perf_counter()
        for _ in range(calls):
            operation()
        synchronize(device)
        samples.append(1000 * (perf_counter() - start) / calls)
    return {"median_ms": median(samples), "samples_ms": samples}


def _prefill_peak(operation: Callable, device: torch.device) -> int | None:
    if device.type != "cuda":
        return None
    allocated = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    operation()
    synchronize(device)
    return torch.cuda.max_memory_allocated(device) - allocated


def _state_bytes(*tensors: Tensor) -> int:
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


def cached_softmax_step(q: Tensor, key: Tensor, value: Tensor, keys: Tensor, values: Tensor) -> Tensor:
    """Write the current token into reserved K/V slots, then attend to the prefix."""
    keys[:, :, -1].copy_(key)
    values[:, :, -1].copy_(value)
    return F.scaled_dot_product_attention(q, keys, values)


@torch.inference_mode()
def run_benchmark(config: BenchmarkConfig, device: torch.device) -> dict:
    rng = torch.Generator(device=device).manual_seed(config.seed)
    prefill = []
    decode = []
    equivalence = _max_errors(device, rng, config.chunk_size)
    for tokens in config.prefill_lengths:
        shape = (1, config.heads, tokens, config.head_width)
        q, k, v = (torch.randn(shape, generator=rng, device=device) for _ in range(3))
        methods = {
            "reference": lambda: causal_reference_attention(q, k, v),
            "linear": lambda: causal_linear_attention(q, k, v, config.chunk_size),
            "softmax": lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True),
        }
        for name, operation in methods.items():
            prefill.append({
                "tokens": tokens,
                "method": name,
                **_measure(operation, config, config.prefill_calls, device),
                "peak_extra_bytes": _prefill_peak(operation, device),
            })

    for tokens in config.decode_lengths:
        shape = (1, config.heads, tokens, config.head_width)
        k, v = (torch.randn(shape, generator=rng, device=device) for _ in range(2))
        q = torch.randn(1, config.heads, 1, config.head_width, generator=rng, device=device)
        last_key, last_value = k[:, :, -1].clone(), v[:, :, -1].clone()
        state = state_from_prefix(k[:, :, :-1], v[:, :, :-1])
        methods = (
            ("linear", lambda: linear_attention_step(q.squeeze(-2), last_key, last_value, state), _state_bytes(*state)),
            ("softmax", lambda: cached_softmax_step(q, last_key, last_value, k, v), _state_bytes(k, v)),
        )
        for name, operation, state_bytes in methods:
            decode.append({
                "tokens": tokens,
                "method": name,
                **_measure(operation, config, config.decode_calls, device),
                "state_bytes": state_bytes,
            })

    return {
        "environment": environment_metadata(device),
        "config": {"batch_size": 1, "dtype": "float32", **asdict(config)},
        "equivalence": equivalence,
        "prefill": prefill,
        "decode": decode,
    }


def main() -> None:
    defaults = BenchmarkConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, default=Path("runs/benchmark.json"))
    parser.add_argument("--prefill-lengths", type=int, nargs="+", default=defaults.prefill_lengths)
    parser.add_argument("--decode-lengths", type=int, nargs="+", default=defaults.decode_lengths)
    parser.add_argument("--heads", type=int, default=defaults.heads)
    parser.add_argument("--head-width", type=int, default=defaults.head_width)
    parser.add_argument("--chunk-size", type=int, default=defaults.chunk_size)
    parser.add_argument("--warmup", type=int, default=defaults.warmup)
    parser.add_argument("--rounds", type=int, default=defaults.rounds)
    parser.add_argument("--prefill-calls", type=int, default=defaults.prefill_calls)
    parser.add_argument("--decode-calls", type=int, default=defaults.decode_calls)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    args = parser.parse_args()
    try:
        device = select_device(args.device)
        config = BenchmarkConfig(
            tuple(args.prefill_lengths), tuple(args.decode_lengths), args.heads, args.head_width,
            args.chunk_size, args.warmup, args.rounds, args.prefill_calls, args.decode_calls, args.seed,
        )
    except ValueError as error:
        parser.error(str(error))

    torch.set_float32_matmul_precision("highest")
    print(f"Benchmarking prefill and decoding on {device}", flush=True)
    report = run_benchmark(config, device)
    write_json(args.output, report)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
