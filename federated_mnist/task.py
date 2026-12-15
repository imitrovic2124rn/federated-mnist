"""Model, deterministic MNIST partitions and CPU training/evaluation."""

from collections.abc import Mapping
from functools import lru_cache
from math import isfinite
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import MNIST

NUM_CLASSES = 10
DATA_DIR = Path.home() / ".cache" / "federated-mnist"


class DigitMLP(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, NUM_CLASSES),
        )


def validate_config(config: Mapping) -> None:
    for key in ("num-server-rounds", "local-epochs", "batch-size"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if type(config["num-clients"]) is not int or not 5 <= config["num-clients"] <= 10:
        raise ValueError("num-clients must be an integer between 5 and 10")
    if type(config["seed"]) is not int or not 0 <= config["seed"] < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    for key in ("learning-rate", "fraction-train", "dirichlet-alpha"):
        value = config[key]
        if type(value) not in (int, float) or not isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be a finite positive number")
    if config["fraction-train"] > 1:
        raise ValueError("fraction-train must be at most 1")
    if config["partition"] not in ("iid", "dirichlet"):
        raise ValueError("partition must be iid or dirichlet")


@lru_cache(maxsize=2)
def load_mnist(train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with FileLock(str(DATA_DIR / "download.lock"), timeout=300):
        dataset = MNIST(root=DATA_DIR, train=train, download=True)
    return dataset.data, dataset.targets


@lru_cache(maxsize=8)
def train_partitions(
    num_clients: int, partition: str, alpha: float, seed: int
) -> tuple[np.ndarray, ...]:
    """Assign each official training index to exactly one client."""
    _, labels = load_mnist(True)
    rng = np.random.default_rng(seed)

    if partition == "iid":
        return tuple(np.array_split(rng.permutation(len(labels)), num_clients))

    buckets = [[] for _ in range(num_clients)]
    for digit in range(NUM_CLASSES):
        indices = rng.permutation(np.flatnonzero(labels.numpy() == digit))
        proportions = rng.dirichlet(np.full(num_clients, alpha))
        counts = rng.multinomial(len(indices), proportions)
        splits = np.split(indices, np.cumsum(counts)[:-1])
        for bucket, split in zip(buckets, splits, strict=True):
            bucket.extend(split.tolist())

    # Very small alpha can produce empty clients. Move one example per empty client.
    for bucket in buckets:
        if len(bucket) == 0:
            donor = max(buckets, key=len)
            bucket.append(donor.pop(int(rng.integers(len(donor)))))

    return tuple(rng.permutation(bucket) for bucket in buckets)


def local_train(
    model: nn.Module,
    indices: np.ndarray,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    shuffle_seed: int,
) -> float:
    images, labels = load_mnist(True)
    client_indices = torch.from_numpy(indices)
    generator = torch.Generator().manual_seed(shuffle_seed)
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    model.train()
    loss_sum = 0.0

    for _ in range(epochs):
        order = torch.randperm(len(client_indices), generator=generator)
        for batch in client_indices[order].split(batch_size):
            optimizer.zero_grad()
            logits = model(images[batch].float().div_(255))
            loss = F.cross_entropy(logits, labels[batch])
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(batch)

    return loss_sum / (epochs * len(client_indices))


@torch.inference_mode()
def test_model(model: nn.Module, batch_size: int) -> tuple[float, float]:
    images, labels = load_mnist(False)
    model.eval()
    loss_sum, correct = 0.0, 0
    for image_batch, label_batch in zip(
        images.split(batch_size), labels.split(batch_size), strict=True
    ):
        logits = model(image_batch.float().div_(255))
        loss_sum += F.cross_entropy(logits, label_batch, reduction="sum").item()
        correct += (logits.argmax(dim=1) == label_batch).sum().item()
    return loss_sum / len(labels), correct / len(labels)
