import asyncio

from ..core.models import HostEvent
from ..runtime import ActiveLearningRuntime


class GmnHostAdapter:
    """Adapt an already normalized host event without owning a WebSocket."""

    def __init__(self, runtime: ActiveLearningRuntime):
        self.runtime = runtime

    @staticmethod
    def event(event, text, addressed):
        kind = event.get("message_type")
        if kind not in {"group", "private"} or not event.get("self_id") or not event.get("user_id"):
            return None
        group = int(event["group_id"]) if kind == "group" else None
        return HostEvent(int(event["self_id"]), int(event["user_id"]), group, addressed, text)

    async def on_incoming_event(self, event, text, addressed, *, learn=False):
        request = self.event(event, text, addressed)
        if request:
            return await self.runtime.handle_incoming_event(request, learn=learn)

    async def prepare(self, event, text, recent, *, passive, learn, addressed):
        request = self.event(event, text, addressed)
        if request:
            return await self.runtime.social.prepare(request, recent, passive=passive, learn=learn)

    def note_room(self, event, text):
        request = self.event(event, text, False)
        if request:
            self.runtime.social.note_room(request)

    def observe(self, event, text, answer, addressed, learn):
        request = self.event(event, text, addressed)
        if request:
            return self.runtime.social.observe(request, answer, learn=learn)
        return False

    def scrub_reply(self, event, reply_text, *, plan=None):
        request = self.event(event, "", True)
        if request and hasattr(self.runtime.social, "scrub_reply"):
            return self.runtime.social.scrub_reply(request, reply_text, plan=plan)
        return reply_text

    def note_bot_reply(self, event, reply_text):
        request = self.event(event, "", True)
        if request and hasattr(self.runtime.social, "note_bot_reply"):
            self.runtime.social.note_bot_reply(request, reply_text)

    async def consume(self, event, plan):
        request = self.event(event, "", True)
        if request:
            await self.runtime.social.consume(request, plan)

    async def forget(self, event):
        request = self.event(event, "", True)
        if request:
            await self.runtime.social.forget(request)

    async def refresh_review(self):
        await self.runtime.social.tick()

    async def set_learning(self, event, enabled):
        request = self.event(event, "", True)
        if request:
            await self.runtime.set_learning(request, enabled)

    async def set_outreach(self, event, enabled):
        request = self.event(event, "", True)
        if request:
            await self.runtime.set_outreach(request, enabled)

    async def import_legacy_care(self, records):
        await asyncio.to_thread(self.runtime.social.memory.import_legacy_care, records, self.runtime.clock())

    async def outreach(self, account, allowed, deliver):
        await self.runtime.run_outreach_once(account, allowed, deliver)

    async def heartbeat(self):
        return await self.runtime.run_heartbeat_once()
