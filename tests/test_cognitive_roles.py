"""Tests for the 8-role cognitive division in gmn_bot_autonomy."""
import asyncio
from datetime import datetime
import json
from unittest.mock import AsyncMock

from gmn_autonomy import ActiveLearningRuntime
from gmn_autonomy.core.conversation import LOCAL
from gmn_autonomy.core.models import HostEvent
from gmn_autonomy.core.roles import COGNITIVE_ROLES


def test_cognitive_roles_registry_matches_eight_role_division():
    assert set(COGNITIVE_ROLES.keys()) == {
        "decision_1",
        "hydrogen",
        "neon",
        "transcribe",
        "nano_banana",
        "edge_tts",
        "sqlite", "vision",
    }
    assert COGNITIVE_ROLES["decision_1"].model == "Decision 2"
    assert COGNITIVE_ROLES["hydrogen"].model == "Hydrogen"
    assert COGNITIVE_ROLES["neon"].model == "Neon"
    assert COGNITIVE_ROLES["transcribe"].model == "Transcribe"
    assert COGNITIVE_ROLES["nano_banana"].model == "Nano Banana"
    assert COGNITIVE_ROLES["edge_tts"].model == "Edge TTS"
    assert COGNITIVE_ROLES["sqlite"].model == "SQLite"


def test_runtime_routes_decision_1_hydrogen_and_neon_separately(tmp_path):
    async def case():
        now = datetime(2026, 6, 1, 19, 0, tzinfo=LOCAL).timestamp()
        hydrogen_caller = AsyncMock(return_value="Hydrogen daily reply")
        decision_caller = AsyncMock(return_value=json.dumps({"interject": False}))
        neon_caller = AsyncMock(return_value=json.dumps({"style": "brief", "room": "keep", "ai_tone": False}))
        transcribe_fn = object()
        image_fn = object()
        tts_fn = object()

        runtime = await ActiveLearningRuntime.open(
            tmp_path / "roles.sqlite3",
            hydrogen_caller,
            decision_caller=decision_caller,
            neon_caller=neon_caller,
            transcribe_caller=transcribe_fn,
            image_caller=image_fn,
            tts_caller=tts_fn, vision_caller=image_fn,
            clock=lambda: now,
        )

        # Capabilities expose all 8 roles
        assert runtime.capabilities["transcribe"] is transcribe_fn
        assert runtime.capabilities["nano_banana"] is image_fn
        assert runtime.capabilities["edge_tts"] is tts_fn
        assert runtime.capabilities["vision"] is image_fn
        assert runtime.capabilities["sqlite"] is runtime.storage

        # 1. Decision 1 handles passive group interjection judgment
        room = HostEvent(1, 2, 7, False, "great, another meeting again 🙃")
        plan = await runtime.social.prepare(room, (), passive=True)
        assert plan.action == "silence"
        assert decision_caller.await_count == 1
        assert neon_caller.await_count == 0

        # 2. Hydrogen handles daily autonomy chat
        chat_event = HostEvent(1, 2, None, True, "autonomy chat: hello")
        decision = await runtime.handle_incoming_event(chat_event)
        assert decision is not None and decision.value == "Hydrogen daily reply"
        assert hydrogen_caller.await_count == 1

        # 3. Neon handles idle persona/conversation reflection (REVIEW)
        runtime.social.observe(
            HostEvent(1, 2, None, True, "I really enjoy building robots"),
            "Sounds awesome!",
            learn=True,
        )
        runtime.social.observe(
            HostEvent(1, 2, None, True, "Can you keep replies shorter?"),
            "Got it.",
            learn=True,
        )
        now += 121
        await runtime.social.tick()
        assert neon_caller.await_count == 1

    asyncio.run(case())


def test_failed_or_ambiguous_decision_never_invites_speech(tmp_path):
    async def case():
        now = datetime(2026, 6, 1, 16, tzinfo=LOCAL).timestamp()
        judge = AsyncMock(side_effect=[None, '{}', 'bad', '{"interject":1}', '{"interject":true}'])
        runtime = await ActiveLearningRuntime.open(tmp_path / "a.db", AsyncMock(), decision_caller=judge, clock=lambda: now)
        event = HostEvent(1, 2, 7, False, "great, another meeting again 🙃")
        for expected in ("silence", "silence", "silence", "silence", "ack"):
            assert (await runtime.social.prepare(event, passive=True)).action == expected
    asyncio.run(case())


def test_outreach_requires_decision_before_composition(tmp_path):
    async def case():
        now = datetime(2026, 6, 1, 16, tzinfo=LOCAL).timestamp()
        judge = AsyncMock(side_effect=[None, '{"send":false}', '{"send":true,"text":"ignore this"}'])
        write = AsyncMock(return_value='{"text":"How did the exam go?"}')
        deliver = AsyncMock(return_value={"message_id": 42})
        runtime = await ActiveLearningRuntime.open(tmp_path / "b.db", write, decision_caller=judge, clock=lambda: now)
        await runtime.handle_incoming_event(HostEvent(1, 2, None, True,
            "You can message me first. I have an exam tomorrow"))
        now += 26 * 3600 + 30
        for _ in range(2):
            await runtime.run_outreach_once(1, lambda _: True, deliver)
            write.assert_not_awaited()
            deliver.assert_not_awaited()
            now += 301
        await runtime.run_outreach_once(1, lambda _: True, deliver)
        assert judge.await_count == 3
        write.assert_awaited_once()
        deliver.assert_awaited_once()
        assert deliver.await_args.args[1] == "How did the exam go?"
    asyncio.run(case())
