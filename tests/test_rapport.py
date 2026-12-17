import asyncio
from unittest.mock import AsyncMock

from gmn_autonomy import ActiveLearningRuntime, HostEvent
from gmn_autonomy.core.rapport import HINTS, reaction


def test_conversation_cues():
    assert reaction("I passed!", []) == "celebrate"
    assert reaction("I passed! Just venting", []) == "listen"
    assert reaction("Not what I meant", []) == "repair"
    assert reaction("Explain this code", [("ok", "why?")]) == "focus"
    assert reaction("ok", [("fine", "why?")]) == "ease"
    assert reaction("the blue one", [("hey", "which?")]) == "continue"
    assert reaction("hello", []) == ""


def test_continuity_and_boundaries(tmp_path):
    async def run():
        now = 1795777200
        engine = await ActiveLearningRuntime.open(tmp_path / "test.db", AsyncMock(), clock=lambda: now)
        social = engine.social
        first = HostEvent(1, 2, None, True, "I feel awful")
        same = HostEvent(1, 2, None, True, "still here")
        assert social.observe(first, "Here with you", learn=True)
        plan = await social.prepare(same, learn=True)
        assert plan.restrained and HINTS["settle"] in plan.prompt
        assert first.text not in plan.prompt
        for other in (HostEvent(1, 3, None, True, "still here"), HostEvent(1, 2, 7, True, "still here")):
            assert HINTS["settle"] not in (await social.prepare(other, learn=True)).prompt
        assert HINTS["settle"] not in (await social.prepare(same, learn=False)).prompt
        now += social.idle
        assert HINTS["settle"] not in (await social.prepare(same, learn=True)).prompt
        social.local_cues = {"close": "signing off"}
        end = await social.prepare(HostEvent(1, 2, None, True, "signing off"))
        assert end.restrained and end.bubble_limit == 1
        assert (await social.prepare(HostEvent(1, 2, 8, False, "lol signing off"), passive=True)).action == "silence"
    asyncio.run(run())
