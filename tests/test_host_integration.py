import asyncio
import json

from gmn_autonomy import ActiveLearningRuntime, HostEvent
from gmn_autonomy.adapters.gmn_host_adapter import GmnHostAdapter
from gmn_autonomy.infra.llm_router import LLMRouter


def test_scoped_memory_persists_and_heartbeat_expires(tmp_path):
    async def case():
        now = 2_000_000_000
        seen = []

        async def model(instruction, payload):
            seen.append(json.loads(payload))
            return "The telescope is ready."

        path = tmp_path / "state.sqlite3"
        runtime = await ActiveLearningRuntime.open(path, model, clock=lambda: now)
        adapter = GmnHostAdapter(runtime)
        event = {"post_type": "message", "message_type": "private", "user_id": 2, "self_id": 1}
        decision = await adapter.on_incoming_event(event, "autonomy remember: telescope test", True)
        assert decision.value == "Saved for 30 days."
        runtime = await ActiveLearningRuntime.open(path, model, clock=lambda: now)
        adapter = GmnHostAdapter(runtime)
        assert (await adapter.on_incoming_event(event, "autonomy chat: remember the test?", True)).kind == "reply"
        assert seen[-1]["memories"] == ["telescope test"]
        for other in ({**event, "user_id": 3}, {**event, "self_id": 5}):
            await adapter.on_incoming_event(other, "autonomy chat: remember the test?", True)
            assert seen[-1]["memories"] == []
        now += 30 * 86400
        assert await adapter.heartbeat() == 1
        await adapter.on_incoming_event(event, "autonomy chat: remember the test?", True)
        assert seen[-1]["memories"] == []

    asyncio.run(case())


def test_host_reserved_commands_are_exact_and_cannot_escalate(tmp_path):
    async def case():
        async def model(*args):
            raise AssertionError("Tool lookup must be deterministic")

        runtime = await ActiveLearningRuntime.open(tmp_path / "state.sqlite3", model)
        adapter = GmnHostAdapter(runtime)
        event = {"message_type": "group", "group_id": 3, "user_id": 2, "self_id": 1}
        assert await adapter.on_incoming_event(event, "autonomy forgetful", True) is None
        assert await adapter.on_incoming_event(event, "autonomy run status", False) is None
        assert (await adapter.on_incoming_event(event, "autonomy run status", True)).kind == "tool"
        assert (await adapter.on_incoming_event(event, "autonomy run reminder", True)).kind == "reply"
        assert (await adapter.on_incoming_event(event, "autonomy remember: test", True)).value.startswith("Use private")
        assert (await adapter.on_incoming_event(event, "normal message", True)) is None

    asyncio.run(case())


def test_circuit_opens_then_recovers():
    async def case():
        now, attempts = 1, 0

        async def offline(*args):
            nonlocal attempts
            attempts += 1
            if attempts <= 2:
                raise RuntimeError("Unavailable")
            return "Back"

        router = LLMRouter(offline, clock=lambda: now)
        assert await router.complete("test", "{}") is None
        assert await router.complete("test", "{}") is None
        assert await router.complete("test", "{}") is None
        assert attempts == 2
        now += 61
        assert await router.complete("test", "{}") == "Back"

    asyncio.run(case())


def test_memory_forget_is_explicit_and_model_failure_declines(tmp_path):
    async def case():
        async def offline(*args):
            return None

        runtime = await ActiveLearningRuntime.open(tmp_path / "state.sqlite3", offline)
        await runtime.handle_incoming_event(HostEvent(1, 2, None, True, "autonomy remember: telescope test"))
        assert await runtime.handle_incoming_event(HostEvent(1, 2, None, True, "autonomy chat: test")) is None
        assert (await runtime.handle_incoming_event(HostEvent(1, 2, None, True, "autonomy forget"))).kind == "reply"
        assert runtime.storage.recall((1, 2), runtime.clock()) == []

    asyncio.run(case())

def test_group_chat_never_reads_private_memory(tmp_path):
    async def case():
        seen = []

        async def model(instruction, payload):
            seen.append(json.loads(payload))
            return "Group answer"

        engine = await ActiveLearningRuntime.open(tmp_path / "state.sqlite3", model)
        await engine.handle_incoming_event(HostEvent(1, 2, None, True, "autonomy remember: telescope test"))
        result = await engine.handle_incoming_event(HostEvent(1, 2, 3, True, "autonomy chat: What is a telescope?"))
        assert result.value == "Group answer"
        assert seen == [{"message": "What is a telescope?", "memories": []}]
        for command in ("autonomy recall", "autonomy forget"):
            assert (await engine.handle_incoming_event(HostEvent(1, 2, 3, True, command))).value.startswith("Use private")
        assert (await engine.handle_incoming_event(HostEvent(1, 2, None, True, "autonomy recall"))).value == "telescope test"
        assert "autonomy chat" in (await engine.handle_incoming_event(HostEvent(1, 2, 3, True, "autonomy"))).value
        assert await engine.handle_incoming_event(HostEvent(1, 2, 3, False, "autonomy chat: Hello")) is None

    asyncio.run(case())
