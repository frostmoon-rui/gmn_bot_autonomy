import asyncio
import json
from unittest.mock import AsyncMock

from gmn_autonomy import ActiveLearningRuntime, HostEvent
from gmn_autonomy.social import scope


def test_idle_boundary_preserves_private_update_and_new_turn(tmp_path):
    async def case():
        now = 1800000000
        text = "I recently started studying astronomy"
        model = AsyncMock(return_value=json.dumps({"episode": text}))
        social = (await ActiveLearningRuntime.open(tmp_path / "data.db", model, clock=lambda: now)).social
        event = HostEvent(1, 2, None, True, text)
        social.observe(event, "Nice!", learn=True)
        now += 121
        social.observe(HostEvent(1, 2, None, True, "My birthday is May 1"), "OK", learn=True)
        await social.tick()
        assert model.await_count == 1
        assert json.loads(model.await_args.args[1])["turns"] == [[text, "Nice!"]]
        rows = social.memory.recall(scope(event), now)
        assert rows[0][0:2] == ("private_only", text) and rows[0][-1] is not None
        assert not social.memory.recall((1, "group", 8), now)
        now += 121
        await social.tick()
        assert any(row[1] == "My birthday is May 1" and row[-1] is None
                   for row in social.memory.recall(scope(event), now))
    asyncio.run(case())


def test_forget_clears_ready_and_live_batches(tmp_path):
    async def case():
        now = 1800000000
        model = AsyncMock(return_value="{}")
        social = (await ActiveLearningRuntime.open(tmp_path / "data.db", model, clock=lambda: now)).social
        event = HostEvent(1, 2, None, True, "I just bought a telescope")
        for _ in range(2):
            social.observe(event, "Nice!", learn=True)
            now += 121
        await social.forget(event, disable=True)
        await social.tick()
        assert not social.sessions and not social.ready and not model.called
    asyncio.run(case())


def test_idle_feedback_reaches_review_without_mixing_topics(tmp_path):
    async def case():
        now = 1800000000
        model = AsyncMock(return_value="{}")
        social = (await ActiveLearningRuntime.open(tmp_path / "data.db", model, clock=lambda: now)).social
        social.observe(HostEvent(1, 2, 8, True, "Could you add captions?"), "I cannot read this", learn=True)
        now += 122
        social.observe(HostEvent(1, 2, 8, True, "Hello"), "Hi", learn=True)
        await social.tick()
        assert "captions" in model.await_args.args[1] and "Hello" not in model.await_args.args[1]
    asyncio.run(case())
