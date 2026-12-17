import asyncio
from datetime import datetime
import json
import sqlite3
from unittest.mock import AsyncMock

from gmn_autonomy import ActiveLearningRuntime, HostEvent
from gmn_autonomy.core.conversation import LOCAL, phase, render
from gmn_autonomy.infra.social_storage import DAY
from gmn_autonomy.social import scope


def instant(hour):
    return datetime(2026, 11, 27, hour, tzinfo=LOCAL).timestamp()


def test_natural_bubbles_preserve_meaning_and_rich_output():
    wording = "您好！\n## 随便聊聊\n1. **今天的天色看着不错**。\n2. " + "那会儿云低得像要碰到山头了一样。"*3 + "\n下次可以再看看。"
    regular = render(wording)
    late = render(wording, phase_name="sleepy")
    assert 2 <= len(regular.parts) <= 4
    assert all(0.8 <= value <= 2.5 for value in regular.delays)
    assert late.initial > regular.initial
    assert all(b >= a for a, b in zip(regular.delays, late.delays))
    assert "您好" not in "".join(regular.parts)
    assert "##" not in "".join(regular.parts)
    assert "1." not in "".join(regular.parts)
    assert "下次可以再看看" in "".join(regular.parts)
    assert len(render(wording, group=True).parts) <= 2
    assert len(render(wording, passive=True).parts) == 1
    assert render("reference https://example.org") is None
    assert render("[CQ:image,file=example]") is None


def test_scene_and_budget_are_room_scoped_and_do_not_block_direct_replies(tmp_path):
    async def case():
        now = instant(19)
        engine = await ActiveLearningRuntime.open(tmp_path / "autonomy.sqlite3", AsyncMock(return_value='{"interject":true}'), clock=lambda: now)
        room = HostEvent(1, 2, 7, False, "great, another meeting again 🙃")
        other = HostEvent(1, 2, 8, False, room.text)
        assert phase(instant(3)) == "do_not_disturb"
        assert phase(instant(12)) == "normal"
        assert phase(instant(19)) == "active"
        assert phase(instant(23)) == "sleepy"
        assert (await engine.social.prepare(room, ("shut up",), passive=True)).action == "silence"
        assert (await engine.social.prepare(room, ("urgent help",), passive=True)).action == "silence"
        plan = await engine.social.prepare(room, (), passive=True)
        assert plan.action == "ack"
        await engine.social.consume(room, plan)
        assert (await engine.social.prepare(room, (), passive=True)).action == "ack"
        engine.social.decision_router.complete = AsyncMock(return_value='{"interject": false}')
        assert (await engine.social.prepare(room, (), passive=True)).action == "silence"
        engine.social.decision_router.complete = AsyncMock(return_value='{"interject": true}')
        engine.social.passive_decider = AsyncMock(return_value=False)
        denied = await engine.social.prepare(room, (), passive=True)
        assert denied.action == "silence"
        engine.social.passive_decider.assert_not_awaited()
        assert (await engine.social.prepare(room, ("unrelated",), passive=True, learn=True)).action == "silence"
        assert "unrelated" not in engine.social.passive_decider.call_args.args[0]
        engine.social.decision_router.complete.assert_not_awaited()
        engine.social.passive_decider.return_value = True
        assert (await engine.social.prepare(room, (), passive=True, learn=True)).action == "ack"
        engine.social.passive_decider = None
        for _ in range(31):
            await engine.social.consume(room, plan)
        assert (await engine.social.prepare(room, (), passive=True)).action == "silence"
        assert (await engine.social.prepare(other, (), passive=True)).action == "ack"
        direct = await engine.social.prepare(room)
        assert direct.action == "reply"
        now = instant(3)
        assert (await engine.social.prepare(other, (), passive=True)).action == "silence"

    asyncio.run(case())


def test_idle_review_writes_private_episode_and_adjusts_later_prompt(tmp_path):
    async def case():
        now = instant(19)
        model = AsyncMock(return_value=json.dumps({"style": "brief", "room": "keep", "ai_tone": True,
            "episode": "I am excited about my telescope", "topic": "telescope",
            "emotion": "positive", "importance": 2}))
        path = tmp_path / "autonomy.sqlite3"
        engine = await ActiveLearningRuntime.open(path, AsyncMock(), review_caller=model, clock=lambda: now)
        first = HostEvent(1, 2, None, True, "Can we talk about astronomy?")
        second = HostEvent(1, 2, None, True, "Thanks, I am excited about my telescope")
        engine.social.observe(first, "Sure, what have you been looking at?", learn=True)
        engine.social.observe(second, "That sounds like a good evening", learn=True)
        await engine.social.tick()
        model.assert_not_awaited()
        now += 121
        await engine.social.tick()
        model.assert_awaited_once()
        payload = json.loads(model.await_args.args[1])
        assert len(payload["turns"]) == 2
        assert engine.social.storage.read(scope(first))["warmth"] == 1
        recalled = await engine.social.prepare(HostEvent(1, 2, None, True, "remember my telescope?"), learn=True)
        assert recalled.transient and "excited" in recalled.prompt and "brief" in recalled.prompt
        for event in (HostEvent(1, 2, 7, True, "remember my telescope?"),
                      HostEvent(1, 3, None, True, "remember my telescope?"),
                      HostEvent(8, 2, None, True, "remember my telescope?")):
            info = await engine.social.prepare(event, learn=True)
            assert "excited about my telescope" not in info.prompt
            assert not info.transient
        now += 22 * DAY
        assert await engine.run_heartbeat_once() == 1
        assert not (await engine.social.prepare(first, learn=True)).transient

    asyncio.run(case())


def test_group_review_ignores_private_episode_content_and_separates_speakers(tmp_path):
    async def case():
        now = instant(17)
        model = AsyncMock(return_value='{"style":"brief","room":"warm","episode":"I had a picnic","topic":"picnic","emotion":"positive","importance":3}')
        engine = await ActiveLearningRuntime.open(tmp_path / "x.sqlite3", model, clock=lambda: now)
        a = HostEvent(1, 2, 7, True, "Who is here?")
        b = HostEvent(1, 3, 7, True, "I had a picnic")
        engine.social.observe(a, "Hey", learn=True)
        engine.social.observe(b, "Sounds nice", learn=True)
        now += 121
        await engine.social.tick()
        model.assert_not_awaited()
        engine.social.observe(a, "Anybody else here?", learn=True)
        engine.social.observe(HostEvent(1, 2, 7, True, "Too wordy. I had a picnic"), "Fair", learn=True)
        now += 121
        await engine.social.tick()
        model.assert_awaited_once()
        assert engine.social.storage.read(scope(a))["room"] == "quiet"
        assert engine.social.memory.recall((1, "private", 2), now) == []

    asyncio.run(case())


def test_revocation_cancels_inflight_review_and_private_learning_is_opt_in(tmp_path):
    async def case():
        now = instant(17)
        started, finish = asyncio.Event(), asyncio.Event()

        async def review(*args):
            started.set()
            await finish.wait()
            return '{"style":"brief","ai_tone":true,"episode":"I had a picnic","topic":"picnic","emotion":"neutral","importance":1}'

        engine = await ActiveLearningRuntime.open(tmp_path / "x.sqlite3", review, clock=lambda: now)
        a = HostEvent(1, 2, None, True, "Hello")
        b = HostEvent(1, 2, None, True, "I had a picnic")
        engine.social.observe(a, "Hi", learn=False)
        engine.social.observe(b, "Nice", learn=False)
        assert not engine.social.sessions
        engine.social.observe(a, "Hi", learn=True)
        engine.social.observe(b, "Nice", learn=True)
        now += 121
        processing = asyncio.create_task(engine.social.tick())
        await asyncio.wait_for(started.wait(), 1)
        forgetting = asyncio.create_task(engine.social.forget(a))
        await asyncio.sleep(0)
        finish.set()
        await asyncio.gather(processing, forgetting)
        assert engine.social.memory.recall(scope(a), now) == []

    asyncio.run(case())


def test_existing_sqlite_memory_schema_is_preserved(tmp_path):
    async def case():
        path = tmp_path / "old.sqlite3"
        with sqlite3.connect(path) as conn:
            conn.execute("CREATE TABLE memories(id INTEGER PRIMARY KEY,bot INTEGER,actor INTEGER,text TEXT,expires REAL,UNIQUE(bot,actor,text))")
            conn.execute("INSERT INTO memories VALUES(1,1,2,'old memory',?)", (instant(17)+DAY,))
        conn.close()
        engine = await ActiveLearningRuntime.open(path, AsyncMock(), clock=lambda: instant(17))
        assert (await engine.handle_incoming_event(HostEvent(1, 2, None, True, "autonomy recall"))).value == "old memory"
        with sqlite3.connect(path) as conn:
            assert conn.execute("PRAGMA user_version").fetchone() == (3,)
        conn.close()

    asyncio.run(case())

def test_direct_feedback_applies_now_and_survives_model_unavailability(tmp_path):
    async def case():
        now = instant(19)
        unavailable = AsyncMock(return_value=None)
        engine = await ActiveLearningRuntime.open(tmp_path / "state.sqlite3", unavailable, clock=lambda: now)
        a = HostEvent(1, 2, None, True, "Can we talk about the night sky?")
        b = HostEvent(1, 2, None, True, "刚才有点长，我更喜欢短一点。我刚买了望远镜。")
        plan = await engine.social.prepare(b, learn=True)
        assert plan.bubble_limit == 1
        assert "just asked for shorter replies" in plan.prompt
        cleaned = render("在【所在地区】附近可以看星星。你还想听另一个建议吗？", bubble_limit=plan.bubble_limit)
        assert cleaned.parts == ("在你附近可以看星星",)
        engine.social.observe(a, "Sure", learn=True)
        engine.social.observe(b, "Enjoy exploring the sky[SPLIT][CQ:image,file=sticker]", learn=True)
        now += 121
        await engine.social.tick()
        unavailable.assert_awaited_once()
        assert engine.social.storage.read(scope(b))["style"] == "brief"
        assert (await engine.social.prepare(a, learn=True)).bubble_limit == 1

    asyncio.run(case())


def test_private_memory_request_in_group_uses_deterministic_boundary(tmp_path):
    async def case():
        model = AsyncMock(return_value="Incorrect access claim")
        engine = await ActiveLearningRuntime.open(tmp_path / "state.sqlite3", model)
        question = "你记得我在私聊刚存的测试词是什么吗？"
        event = HostEvent(1, 2, 3, True, question)
        assert (await engine.social.prepare(event)).action == "privacy"
        command = HostEvent(1, 2, 3, True, "autonomy chat: " + question)
        result = await engine.handle_incoming_event(command)
        assert result.value.startswith("Private memories stay")
        model.assert_not_awaited()

    asyncio.run(case())
