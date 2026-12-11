"""Train matched character models and evaluate on chronological holdouts."""

import argparse
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from corpus import SOURCE_SHA256, SOURCE_URL, Corpus, load_corpus
from model import METHODS, CharacterTransformer, ModelConfig
from runtime import environment_metadata, select_device, synchronize, write_json


@dataclass(frozen=True)
class TrainingConfig:
    steps: int = 1500
    batch_size: int = 32
    eval_every: int = 250
    learning_rate: float = 0.001

    def __post_init__(self) -> None:
        if min(self.steps, self.batch_size, self.eval_every) < 1:
            raise ValueError("steps, batch_size and eval_every must be positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")

    @property
    def warmup_steps(self) -> int:
        return min(100, max(1, self.steps // 10))

    def rate_at(self, step: int) -> float:
        if step <= self.warmup_steps:
            return self.learning_rate * step / self.warmup_steps
        fraction = (step - self.warmup_steps) / (self.steps - self.warmup_steps)
        return self.learning_rate * (0.1 + 0.45 * (1 + math.cos(math.pi * fraction)))


@torch.inference_mode()
def evaluate(model: nn.Module, data: Tensor, context: int, batch_size: int) -> dict:
    """Score disjoint windows so each reported target appears exactly once."""
    model.eval()
    target_count = ((data.numel() - 1) // context) * context
    if target_count <= 0:
        raise ValueError("evaluation split must contain more characters than context length")
    inputs = data[:target_count].reshape(-1, context)
    targets = data[1:target_count + 1].reshape(-1, context)
    loss_sum = torch.zeros((), device=data.device)
    correct = torch.zeros((), device=data.device, dtype=torch.long)
    for x, y in zip(inputs.split(batch_size), targets.split(batch_size)):
        logits = model(x)
        loss_sum += F.cross_entropy(logits.flatten(0, 1), y.reshape(-1), reduction="sum")
        correct += (logits.argmax(dim=-1) == y).sum()

    nats = loss_sum.item() / target_count
    return {
        "targets": target_count,
        "cross_entropy_nats": nats,
        "bits_per_character": nats / math.log(2),
        "accuracy": correct.item() / target_count,
    }


def train_one(
    corpus: Corpus, model_config: ModelConfig, config: TrainingConfig,
    method: str, seed: int, device: torch.device, *, verbose: bool = False,
) -> dict:
    torch.manual_seed(seed)
    windows_rng = torch.Generator(device=device).manual_seed(seed + 10_000)
    model = CharacterTransformer(model_config, method).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, betas=(0.9, 0.95),
        weight_decay=0.1, fused=device.type == "cuda",
    )
    context = model_config.context
    training = corpus.train.to(device)
    validation = corpus.validation.to(device)
    if training.numel() <= context:
        raise ValueError("training split must contain more characters than context length")
    offsets = torch.arange(context + 1, device=device)
    initial = evaluate(model, validation, context, config.batch_size)
    history = [{"step": 0, "elapsed_training_seconds": 0.0, **initial}]
    if verbose:
        print(f"{method:7} seed={seed:2} step=    0 val_bpc={initial['bits_per_character']:.4f}", flush=True)

    model.train()
    elapsed_training = 0.0
    synchronize(device)
    last_evaluation = perf_counter()
    for step in range(1, config.steps + 1):
        starts = torch.randint(
            training.numel() - context, (config.batch_size,), generator=windows_rng, device=device,
        )
        batch = training[starts[:, None] + offsets]
        optimizer.param_groups[0]["lr"] = config.rate_at(step)
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step % config.eval_every == 0 or step == config.steps:
            synchronize(device)
            elapsed_training += perf_counter() - last_evaluation
            metrics = evaluate(model, validation, context, config.batch_size)
            history.append({"step": step, "elapsed_training_seconds": elapsed_training, **metrics})
            if verbose:
                print(
                    f"{method:7} seed={seed:2} step={step:5} val_bpc={metrics['bits_per_character']:.4f} "
                    f"training_seconds={elapsed_training:.1f}", flush=True,
                )
            model.train()
            last_evaluation = perf_counter()

    test = evaluate(model, corpus.test.to(device), context, config.batch_size)
    return {
        "method": method,
        "seed": seed,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "training_tokens": config.steps * config.batch_size * context,
        "training_seconds": elapsed_training,
        "history": history,
        "test": test,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--data", type=Path, default=Path("data/tinyshakespeare.txt"))
    parser.add_argument("--output", type=Path, default=Path("runs/training.json"))
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=list(METHODS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 47])
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    args = parser.parse_args()

    try:
        device = select_device(args.device)
        config = TrainingConfig(args.steps, args.batch_size, args.eval_every, args.learning_rate)
        corpus = load_corpus(args.data)
        model = ModelConfig(corpus.vocab_size, args.context, args.width, args.heads, args.layers, args.chunk_size)
        if min(corpus.train.numel(), corpus.validation.numel(), corpus.test.numel()) <= model.context:
            raise ValueError("context must be shorter than every corpus split")
        if len(set(args.seeds)) != len(args.seeds) or len(set(args.methods)) != len(args.methods):
            raise ValueError("seeds and methods must be unique")
        if any(seed < 0 or seed > 2**32 - 1 for seed in args.seeds):
            raise ValueError("seeds must be unsigned 32-bit integers")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    report = {
        "environment": environment_metadata(device),
        "dataset": {
            "source": SOURCE_URL,
            "sha256": SOURCE_SHA256,
            "split_characters": {
                "train": corpus.train.numel(), "validation": corpus.validation.numel(), "test": corpus.test.numel(),
            },
            "unknown_counts": corpus.unknown_counts,
        },
        "model": asdict(model),
        "training": {**asdict(config), "warmup_steps": config.warmup_steps},
        "methods": args.methods,
        "seeds": args.seeds,
        "runs": [],
    }
    print(f"Device: {device}; corpus: {report['dataset']['split_characters']}", flush=True)
    write_json(args.output, report)
    for seed in args.seeds:
        for method in args.methods:
            run = train_one(corpus, model, config, method, seed, device, verbose=True)
            report["runs"].append(run)
            write_json(args.output, report)
            print(f"{method:7} seed={seed:2} test_bpc={run['test']['bits_per_character']:.4f}", flush=True)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
