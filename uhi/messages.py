"""Message bus: the ONLY way agents talk to each other.

Every message is logged, so the dashboard can show agent communication.
"""
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class Message:
    sender: str
    receiver: str
    kind: str          # "task" | "result" | "warning" | "error"
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%H:%M:%S.%f")[:-3])


class MessageBus:
    def __init__(self):
        self.log: list[Message] = []

    def send(self, sender: str, receiver: str, kind: str, content: str) -> None:
        self.log.append(Message(sender, receiver, kind, content))

    def to_records(self) -> list[dict]:
        return [m.__dict__.copy() for m in self.log]
