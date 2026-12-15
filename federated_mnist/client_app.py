"""Flower handlers running on each simulated MNIST client."""

import numpy as np
import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from .task import DigitMLP, local_train, train_partitions

app = ClientApp()


@app.query("partition")
def identify_partition(msg: Message, context: Context) -> Message:
    """Report logical partition IDs so sampling is independent of Flower node IDs."""
    metrics = MetricRecord({"partition-id": context.node_config["partition-id"]})
    return Message(content=RecordDict({"metrics": metrics}), reply_to=msg)


@app.train()
def train(msg: Message, context: Context) -> Message:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run = context.run_config
    config = msg.content["config"]
    partition_id = context.node_config["partition-id"]
    num_clients = context.node_config["num-partitions"]
    if num_clients != run["num-clients"]:
        raise ValueError("The simulation node count must match num-clients")

    model = DigitMLP()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    indices = train_partitions(
        num_clients, run["partition"], run["dirichlet-alpha"], run["seed"]
    )[partition_id]
    shuffle_seed = int(
        np.random.SeedSequence(
            [run["seed"], config["server-round"], partition_id]
        ).generate_state(1, dtype=np.uint64)[0]
    )
    train_loss = local_train(
        model, indices, run["batch-size"], config["local-epochs"], config["lr"],
        shuffle_seed,
    )
    content = RecordDict({
        "arrays": ArrayRecord(model.state_dict()),
        "metrics": MetricRecord({"train_loss": train_loss, "num-examples": len(indices)}),
    })
    return Message(content=content, reply_to=msg)
