"""Sequential transport for running the same Flower Apps in one Python process."""

from collections.abc import Iterable
from uuid import uuid4

from flwr.app import Context, Message, RecordDict
from flwr.serverapp import Grid
from flwr.supercore.run import Run

from .client_app import app as client_app
from .server_app import app as server_app


class LocalGrid(Grid):
    """Dispatch Flower messages to one isolated Context per logical client."""

    def __init__(self, config: dict, run: Run):
        self.set_run(run)
        self.replies = {}
        self.contexts = {
            node: Context(
                run_id=run.run_id, node_id=node,
                node_config={"partition-id": partition, "num-partitions": config["num-clients"]},
                state=RecordDict(), run_config=config.copy(),
            )
            for partition, node in enumerate(range(1, config["num-clients"] + 1))
        }

    def set_run(self, run: Run) -> None:
        self._run = run

    @property
    def run(self) -> Run:
        return self._run

    def create_message(self, content, message_type, dst_node_id, group_id, ttl=None):
        return Message(content, dst_node_id, message_type, group_id=group_id, ttl=ttl)

    def get_node_ids(self) -> Iterable[int]:
        return self.contexts.keys()

    def push_messages(self, messages: Iterable[Message]) -> Iterable[str]:
        ids = []
        for message in messages:
            message_id = str(uuid4())
            context = self.contexts[message.metadata.dst_node_id]
            self.replies[message_id] = client_app(message, context)
            ids.append(message_id)
        return ids

    def pull_messages(self, message_ids: Iterable[str]) -> Iterable[Message]:
        return [self.replies.pop(message_id) for message_id in message_ids]

    def send_and_receive(self, messages, *, timeout=None):
        return self.pull_messages(self.push_messages(messages))


def run_local(config: dict) -> None:
    run = Run.create_empty(run_id=1)
    context = Context(
        run_id=run.run_id, node_id=0, node_config={},
        state=RecordDict(), run_config=config.copy(),
    )
    server_app(LocalGrid(config, run), context)
