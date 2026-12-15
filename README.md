# Federated MNIST with Flower

This project compares federated digit classification on IID and non-IID partitions of MNIST. A multilayer perceptron (MLP) is trained with Flower's message-based FedAvg strategy. Both runs use the same initial model, client participation schedule, training hyperparameters, and official MNIST test set.

## Installation

Use Python 3.12 on Linux or Ubuntu under WSL2 on Windows. The first run requires internet access to download MNIST and any dependencies needed by the local Flower runtime. The Ray configuration assigns two CPU cores per worker. The dataset is cached in `~/.cache/federated-mnist`.

Run the following commands from the extracted project directory.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
```

## Running the experiment

```bash
python run_experiment.py
```

The runner submits two Flower jobs to the local SuperLink and writes their metrics and comparison plots to a new directory under `results/`. Flower uses Ray workers in this mode.

For a sequential run in one Python process, use the following command. This mode runs the same Flower applications and FedAvg strategy through a local `Grid` that dispatches messages directly to each simulated client.

```bash
python run_experiment.py --in-process
```

The reference results were generated in sequential mode because Ray could not establish its local connection in the execution environment. The following command reproduces the reference configuration in a new directory.

```bash
python run_experiment.py --in-process --output-dir results/reproduction
```

This shorter run uses five clients and two rounds.

```bash
python run_experiment.py --in-process --num-clients 5 --num-server-rounds 2 --local-epochs 1
```

### Configuration

Both runs use the defaults defined in `pyproject.toml`. The runner applies command-line overrides to both partitions.

| Argument | Default | Description |
| --- | ---: | --- |
| `--num-clients` | 8 | Number of simulated clients and training partitions, from 5 to 10 |
| `--num-server-rounds` | 10 | Number of FedAvg rounds after the initial evaluation |
| `--local-epochs` | 2 | Passes through each participating client's training partition per round |
| `--learning-rate` | 0.1 | Learning rate for local stochastic gradient descent (SGD) |
| `--fraction-train` | 0.75 | Fraction of clients selected without replacement each round |
| `--batch-size` | 128 | Batch size for local training and central evaluation |
| `--dirichlet-alpha` | 0.3 | Concentration parameter for the non-IID partition. Smaller values typically increase class imbalance across clients. |
| `--seed` | 42 | Seed for model initialization, dataset partitioning, client sampling, and local batch shuffling |
| `--output-dir` | New directory under `results/` | Path to a new directory for both runs and their plots |

The number of participating clients per round is `max(1, floor(num_clients × fraction_train))`.

The following command runs the non-IID partition directly through the Flower CLI.

```bash
flwr run . local --stream --federation-config "num-supernodes=8" --run-config 'partition="dirichlet"'
```

Set `num-supernodes` and `num-clients` to the same value for a direct run. The CLI run writes CSV and JSON files to `~/federated-mnist-results/<run-id>/` by default. The experiment runner generates the comparison plots.

## Experimental design

The official MNIST training split contains **60,000 examples**. Both partitioning methods assign each training example to exactly one client.

- **IID.** A seeded random permutation of the training indices is split into approximately equal-sized partitions. Each client receives a broadly representative sample of the original class distribution.
- **Non-IID.** For each digit, client allocation probabilities are drawn independently from a symmetric Dirichlet distribution. The corresponding examples are allocated using a multinomial draw. This produces differences in class proportions and client dataset sizes.

The server evaluates the global model on all **10,000 examples** in the official MNIST test split. It records accuracy and mean cross-entropy at round 0, before training, and after each aggregation round.

## Training and aggregation

1. **Server dispatch.** `server_app.py` initializes a 784 → 128 → 10 MLP with a ReLU hidden layer. It maps Flower node IDs to logical partition IDs, selects clients, and sends a `Message` containing the global weights in an `ArrayRecord` and the training settings in a `ConfigRecord`.
2. **Client training.** `client_app.py` loads the global weights, runs local SGD on the assigned training partition, and returns the updated weights in an `ArrayRecord`. A `MetricRecord` carries the mean training loss and `num-examples`, the size of the client's training partition counted once per round.
3. **FedAvg.** Flower computes an example-weighted mean of the participating clients' model parameters and training losses. For a participating client with $n_k$ examples, its aggregation weight is $n_k / \sum_j n_j$, where the sum covers the clients selected for that round.
4. **Central evaluation.** The server evaluates the aggregated model on the shared test split and records the round metrics.

`task.py` defines the model, dataset loading and partitioning, local training loop, and evaluation routine. Sampling uses logical client IDs so both partition schemes select the same IDs round by round. Local shuffling derives its seed from the experiment seed, round number, and partition ID. The server sorts replies by logical client ID before aggregation.

## Reference results

The reference runs use eight clients, six participants per round, ten global rounds, two local epochs, a learning rate of 0.1, a batch size of 128, and seed 42.

| Round | IID test accuracy | Non-IID test accuracy (α = 0.3) |
| ---: | ---: | ---: |
| 0 | 10.21% | 10.21% |
| 1 | 87.12% | 58.65% |
| 5 | 91.91% | 88.54% |
| 10 | 93.46% | 89.23% |

Each IID client has 7,500 training examples. Non-IID client sizes range from 4,514 to 11,876 examples, and digits 2 and 3 account for approximately 97% of client 5's partition. Under this configuration, the global model trained on non-IID data improved more slowly in the early rounds and finished **4.23 percentage points** below the IID run. The comparison combines differences in class proportions and client dataset sizes and reports one seed.

[Global accuracy by round](results/reference/accuracy_by_round.png) · [Class distribution by client](results/reference/class_distribution.png)

### Output files

The comparison directory contains both plots and one subdirectory per partition scheme. The bundled reference outputs are under `results/reference/`.

| File | Contents |
| --- | --- |
| `accuracy_by_round.png` | Global test accuracy for the two runs, starting at round 0 |
| `class_distribution.png` | Per-client class proportions for both partition schemes |
| `round_metrics.csv` | Round, global test accuracy and loss, aggregated training loss, participating training examples, and client IDs |
| `class_distribution.csv` | Number of training examples per digit for each client |
| `metadata.json` | Run configuration, dataset split sizes, Grid implementation, and dependency versions |

Use the recorded dependency versions when reproducing the experiment on another machine.

## References

- [Flower PyTorch quickstart, version 1.34](https://flower.ai/docs/framework/1.34/en/tutorial-quickstart-pytorch.html)
- [Flower Simulation Runtime, version 1.34](https://flower.ai/docs/framework/1.34/en/how-to-run-simulations.html)
