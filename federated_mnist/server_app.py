"""Flower FedAvg orchestration and central evaluation on the official MNIST test set."""

import csv
import json
import random
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from .task import DigitMLP, NUM_CLASSES, load_mnist, test_model, train_partitions, validate_config

app = ServerApp()


def find_clients(grid: Grid, num_clients: int) -> dict[int, int]:
    """Map logical partition IDs to the current run's Flower node IDs."""
    deadline = time.monotonic() + 60
    node_ids = list(grid.get_node_ids())
    while len(node_ids) < num_clients and time.monotonic() < deadline:
        time.sleep(0.2)
        node_ids = list(grid.get_node_ids())
    if len(node_ids) != num_clients:
        raise RuntimeError(f"Expected {num_clients} simulation nodes, found {len(node_ids)}")

    replies = grid.send_and_receive([
        Message(content=RecordDict(), dst_node_id=node_id, message_type="query.partition")
        for node_id in node_ids
    ], timeout=120)
    nodes = {}
    for reply in replies:
        if reply.has_error():
            raise RuntimeError(f"Client discovery failed: {reply.error.reason}")
        partition_id = reply.content["metrics"]["partition-id"]
        nodes[partition_id] = reply.metadata.src_node_id
    if set(nodes) != set(range(num_clients)):
        raise RuntimeError(f"Expected all logical partitions, received {sorted(nodes)}")
    return nodes


class SeededFedAvg(FedAvg):
    """Use Flower's aggregation with deterministic selection and reply order."""

    def __init__(self, nodes: dict[int, int], fraction_train: float, seed: int):
        super().__init__(
            fraction_train=fraction_train,
            fraction_evaluate=0.0,
            min_available_nodes=len(nodes),
            min_train_nodes=1,
        )
        self.nodes = nodes
        self.partitions_by_node = {node: partition for partition, node in nodes.items()}
        self.rng = random.Random(seed)
        self.participants = {}

    def configure_train(self, server_round, arrays, config, grid):
        sample_size = max(1, int(len(self.nodes) * self.fraction_train))
        selected = sorted(self.rng.sample(sorted(self.nodes), sample_size))
        self.participants[server_round] = selected
        config["server-round"] = server_round
        payload = RecordDict({self.arrayrecord_key: arrays, self.configrecord_key: config})
        return [
            Message(content=payload, dst_node_id=self.nodes[partition], message_type="train")
            for partition in selected
        ]

    def aggregate_train(self, server_round, replies):
        replies = list(replies)
        for reply in replies:
            if reply.has_error():
                raise RuntimeError(f"Training round {server_round} failed: {reply.error.reason}")
        received = sorted(self.partitions_by_node[reply.metadata.src_node_id] for reply in replies)
        if received != self.participants[server_round]:
            raise RuntimeError(f"Incomplete client replies in training round {server_round}")
        replies.sort(key=lambda reply: self.partitions_by_node[reply.metadata.src_node_id])
        return super().aggregate_train(server_round, replies)


@app.main()
def main(grid: Grid, context: Context) -> None:
    config = context.run_config
    validate_config(config)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(config["seed"])

    initial_arrays = ArrayRecord(DigitMLP().state_dict())
    partitions = train_partitions(
        config["num-clients"], config["partition"], config["dirichlet-alpha"], config["seed"]
    )
    _, train_labels = load_mnist(True)
    _, test_labels = load_mnist(False)
    nodes = find_clients(grid, config["num-clients"])
    strategy = SeededFedAvg(nodes, config["fraction-train"], config["seed"])
    evaluator = DigitMLP()

    def evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord:
        evaluator.load_state_dict(arrays.to_torch_state_dict())
        loss, accuracy = test_model(evaluator, config["batch-size"])
        return MetricRecord({"loss": loss, "accuracy": accuracy})

    result = strategy.start(
        grid=grid,
        initial_arrays=initial_arrays,
        train_config=ConfigRecord({
            "lr": config["learning-rate"],
            "local-epochs": config["local-epochs"],
        }),
        num_rounds=config["num-server-rounds"],
        evaluate_fn=evaluate,
    )

    output = (
        Path(config["output-dir"]) if config["output-dir"]
        else Path.home() / "federated-mnist-results" / str(context.run_id)
    )
    output.mkdir(parents=True, exist_ok=True)
    with (output / "class_distribution.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["client", "num_examples", *range(NUM_CLASSES)])
        for client_id, indices in enumerate(partitions):
            counts = np.bincount(train_labels.numpy()[indices], minlength=NUM_CLASSES)
            writer.writerow([client_id, len(indices), *counts.tolist()])

    with (output / "round_metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "round", "accuracy", "test_loss", "train_loss", "train_examples", "participants"
        ])
        for step in range(config["num-server-rounds"] + 1):
            metrics = result.evaluate_metrics_serverapp[step]
            selected = strategy.participants.get(step, [])
            train_loss = result.train_metrics_clientapp[step]["train_loss"] if step else ""
            writer.writerow([
                step, metrics["accuracy"], metrics["loss"], train_loss,
                sum(len(partitions[client]) for client in selected),
                " ".join(map(str, selected)),
            ])

    metadata = {
        "config": {key: value for key, value in config.items() if key != "output-dir"},
        "train_examples": len(train_labels),
        "test_examples": len(test_labels),
        "grid": type(grid).__name__,
        "versions": {name: version(name) for name in ("flwr", "torch", "torchvision", "numpy")},
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {config['partition']} results to {output.resolve()}", flush=True)
