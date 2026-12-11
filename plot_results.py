"""Draw the report figures directly from the saved experiment JSON files."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


LABELS = {"softmax": "Softmax SDPA", "linear": "ELU linear", "reference": "Explicit ELU kernel"}
COLORS = {"softmax": "#38547b", "linear": "#00796b", "reference": "#b65b28"}
MARKERS = {"softmax": "o", "linear": "s", "reference": "^"}


def plot_training(report: dict, destination: Path) -> None:
    expected = {(seed, method) for seed in report["seeds"] for method in report["methods"]}
    runs = {(run["seed"], run["method"]): run for run in report["runs"]}
    if set(runs) != expected or len(runs) != len(report["runs"]):
        raise ValueError("training report must contain one completed run per method and seed")

    figure, (curve, paired) = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained")
    for method in report["methods"]:
        method_runs = [runs[seed, method] for seed in report["seeds"]]
        steps = [row["step"] for row in method_runs[0]["history"]]
        by_step = zip(*(run["history"] for run in method_runs), strict=True)
        averages, deviations = [], []
        for step, records in zip(steps, by_step, strict=True):
            if any(row["step"] != step for row in records):
                raise ValueError("validation steps must match across seeds")
            values = [row["bits_per_character"] for row in records]
            averages.append(mean(values))
            deviations.append(stdev(values) if len(values) > 1 else 0.0)
        curve.plot(steps, averages, color=COLORS[method], marker=MARKERS[method], label=LABELS[method])
        curve.fill_between(
            steps,
            [average - deviation for average, deviation in zip(averages, deviations)],
            [average + deviation for average, deviation in zip(averages, deviations)],
            color=COLORS[method], alpha=0.18, linewidth=0,
        )

    method_positions = range(len(report["methods"]))
    for seed in report["seeds"]:
        values = [runs[seed, method]["test"]["bits_per_character"] for method in report["methods"]]
        paired.plot(method_positions, values, color="#82909e", alpha=0.75, marker="o", markersize=4)
    for index, method in enumerate(report["methods"]):
        values = [runs[seed, method]["test"]["bits_per_character"] for seed in report["seeds"]]
        paired.scatter(index, mean(values), color=COLORS[method], marker="D", s=55, zorder=4)

    curve.set(title="Validation learning curve", xlabel="Optimizer updates", ylabel="Bits per character")
    curve.legend(frameon=False)
    paired.set(title="Held-out test results", ylabel="Bits per character", xlim=(-0.3, len(report["methods"]) - 0.7))
    paired.set_xticks(method_positions, [LABELS[method] for method in report["methods"]])
    for axis in (curve, paired):
        axis.grid(axis="y", alpha=0.22)
    figure.savefig(destination, dpi=180, facecolor="white")
    plt.close(figure)


def plot_benchmark(report: dict, destination: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    panels = (
        ("prefill", "median_ms", "Causal forward latency", "Time (ms)", 1),
        ("prefill", "peak_extra_bytes", "Causal forward peak allocation", "Extra allocation (MiB)", 2**20),
        ("decode", "median_ms", "Cached single-token latency", "Time (ms)", 1),
        ("decode", "state_bytes", "Cached state size", "Stored state (KiB)", 2**10),
    )
    for axis, (phase, metric, title, ylabel, divisor) in zip(axes.flat, panels):
        rows = report[phase]
        for method in ("reference", "softmax", "linear"):
            series = sorted((row["tokens"], row[metric] / divisor) for row in rows
                            if row["method"] == method and row[metric] is not None and row[metric] > 0)
            if series:
                x, y = zip(*series)
                axis.plot(x, y, color=COLORS[method], marker=MARKERS[method], label=LABELS[method])
        axis.set(title=title, xlabel="Context length (tokens)", ylabel=ylabel, xscale="log", yscale="log")
        ticks = sorted({row["tokens"] for row in rows})
        axis.set_xticks(ticks, [f"{tick // 1024}k" if tick >= 1024 and tick % 1024 == 0 else str(tick) for tick in ticks])
        axis.minorticks_off()
        axis.grid(alpha=0.22)
        if axis.lines:
            axis.legend(frameon=False, fontsize=8)
        else:
            axis.text(0.5, 0.5, "CUDA measurement only", transform=axis.transAxes, ha="center", va="center")

    figure.savefig(destination, dpi=180, facecolor="white")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, default=Path("runs/training.json"))
    parser.add_argument("--benchmark", type=Path, default=Path("runs/benchmark.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/figures"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_training(json.loads(args.training.read_text(encoding="utf-8")), args.output_dir / "training.png")
    plot_benchmark(json.loads(args.benchmark.read_text(encoding="utf-8")), args.output_dir / "scaling.png")
    print(f"Wrote training.png and scaling.png to {args.output_dir}")


if __name__ == "__main__":
    main()
