from dataclasses import dataclass
from typing import Literal

READ_ONLY_TOOLS = frozenset({"help", "status", "sources", "earthquake"})


@dataclass(frozen=True, slots=True)
class HostEvent:
    account: int
    actor: int
    group: int | None
    addressed: bool
    text: str

    @property
    def private_scope(self) -> tuple[int, int]:
        return self.account, self.actor


@dataclass(frozen=True, slots=True)
class Decision:
    kind: Literal["reply", "tool"]
    value: str
