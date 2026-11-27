from ..core.models import HostEvent
from ..runtime import ActiveLearningRuntime


class GmnHostAdapter:
    """Adapt an already normalized host event without owning a WebSocket."""

    def __init__(self, runtime: ActiveLearningRuntime):
        self.runtime = runtime

    async def on_incoming_event(self, event, text, addressed):
        kind = event.get("message_type")
        if kind not in {"group", "private"} or not event.get("self_id") or not event.get("user_id"):
            return None
        group = int(event["group_id"]) if kind == "group" else None
        return await self.runtime.handle_incoming_event(
            HostEvent(int(event["self_id"]), int(event["user_id"]), group, addressed, text)
        )

    async def heartbeat(self):
        return await self.runtime.run_heartbeat_once()
