"""Run one controlled IID versus non-IID comparison using the Flower CLI."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import tomllib

import matplotlib
import numpy as np

from federated_mnist.task import NUM_CLASSES, validate_config

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parent
PARTITIONS = ("iid", "dirichlet")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def plot_results(output: Path, alpha: float) -> None:
    labels = ("IID", f"Non-IID (Dirichlet α={alpha:g})")
    colors = ("#0072B2", "#D55E00")
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for partition, label, color in zip(PARTITIONS, labels, colors, strict=True):
        rows = read_csv(output / partition / "round_metrics.csv")
        rounds = [int(row["round"]) for row in rows]
        accuracy = [100 * float(row["accuracy"]) for row in rows]
        ax.plot(rounds, accuracy, marker="o", color=color, label=label)
    ax.set(
        title="Global model accuracy on MNIST",
        xlabel="FedAvg round",
        ylabel="Test accuracy (%)",
        ylim=(0, 105),
    )
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")
    fig.savefig(output / "accuracy_by_round.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 6), sharey=True, layout="constrained"
    )
    for ax, partition, label in zip(axes, PARTITIONS, labels, strict=True):
        rows = read_csv(output / partition / "class_distribution.csv")
        totals = np.array([int(row["num_examples"]) for row in rows])
        counts = np.array([[int(row[str(d)]) for d in range(NUM_CLASSES)] for row in rows])
        percentages = counts / totals[:, None] * 100
        heatmap = ax.imshow(percentages, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for (client, digit), percentage in np.ndenumerate(percentages):
            ax.text(
                digit, client, f"{percentage:.0f}",
                ha="center", va="center", fontsize=8,
                color="white" if percentage >= 55 else "black",
            )
        ax.set_title(label)
        ax.set_xlabel("Digit")
        ax.set_xticks(range(NUM_CLASSES))
        ax.set_yticks(range(len(rows)), [f"Client {row['client']}" for row in rows])
    fig.suptitle("Class shares within each client’s training data (%)")
    fig.colorbar(heatmap, ax=axes, label="Share of client examples (%)", shrink=0.8)
    fig.savefig(output / "class_distribution.png", dpi=170)
    plt.close(fig)


def run_flower(flower: str, run_config_path: Path, config: dict) -> None:
    run_config_path.write_text(
        "\n".join(f"{key} = {json.dumps(value, ensure_ascii=False)}"
                  for key, value in config.items()) + "\n",
        encoding="utf-8",
    )
    subprocess.run(
        [
            flower, "run", ".", "local", "--stream",
            "--federation-config",
            f"num-supernodes={config['num-clients']} "
            "client-resources-num-cpus=2 client-resources-num-gpus=0.0",
            "--run-config", str(run_config_path),
        ],
        cwd=ROOT,
        check=True,
    )


def main() -> None:
    defaults = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    config = defaults["tool"]["flwr"]["app"]["config"]
    parser = argparse.ArgumentParser(description=__doc__)
    tunable_keys = (
        "num-server-rounds", "local-epochs", "learning-rate", "num-clients",
        "fraction-train", "batch-size", "seed", "dirichlet-alpha",
    )
    for key in tunable_keys:
        parser.add_argument(f"--{key}", type=type(config[key]), default=config[key])
    parser.add_argument(
        "--output-dir", type=Path,
        help="New output directory. Default: a unique subdirectory under results/.",
    )
    parser.add_argument(
        "--in-process", action="store_true",
        help="Run the same Flower Apps sequentially without the Ray transport.",
    )
    args = parser.parse_args()
    config.update({key: getattr(args, key.replace("-", "_")) for key in tunable_keys})
    try:
        validate_config(config)
    except ValueError as exc:
        parser.error(str(exc))

    flower = shutil.which("flwr")
    if not args.in_process and flower is None:
        parser.error("Activate the virtual environment and install the project first.")

    if args.output_dir:
        output = args.output_dir.resolve()
        output.mkdir(parents=True, exist_ok=False)
    else:
        base = ROOT / "results"
        base.mkdir(exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix="comparison-", dir=base))
    print(f"Comparison output: {output}", flush=True)

    with tempfile.TemporaryDirectory(prefix="mnist-flower-") as config_dir:
        run_config_path = Path(config_dir) / "run.toml"
        for partition in PARTITIONS:
            overrides = {
                **config, "partition": partition, "output-dir": str(output / partition),
            }
            if args.in_process:
                from federated_mnist.local_grid import run_local

                run_local(overrides)
            else:
                run_flower(flower, run_config_path, overrides)
            if not (output / partition / "metadata.json").is_file():
                raise RuntimeError(f"Flower did not complete the {partition} run. Check its logs.")
    plot_results(output, config["dirichlet-alpha"])
    print(f"Finished: {output}")


if __name__ == "__main__":
    main()
