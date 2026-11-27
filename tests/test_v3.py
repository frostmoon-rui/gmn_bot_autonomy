import asyncio
from datetime import datetime, timedelta
import json
import sqlite3
from unittest.mock import AsyncMock

import pytest
from unittest.mock import patch

from gmn_autonomy import ActiveLearningRuntime, HostEvent
from gmn_autonomy.social import scope
from gmn_autonomy.v3 import stable_fact
from gmn_autonomy.core.conversation import LOCAL
from gmn_autonomy.infra.memory_v3 import DAY
from gmn_autonomy.social import scope

BASE = datetime(2026, 11, 27, 16, tzinfo=LOCAL).timestamp()


def request(text, *, actor=2, group=None, addressed=True):
    return HostEvent(1, actor, group, addressed, text)


def test_addressed_natural_tools_and_default_memory(tmp_path):
    async def case():
        now = BASE
        review = AsyncMock(return_value=None)
        runtime = await ActiveLearningRuntime.open(tmp_path / "test.sqlite3", review, clock=lambda: now)
        assert (await runtime.handle_incoming_event(request("刚才是不是地震了？"))).value == "earthquake"
        assert (await runtime.handle_incoming_event(request("你现在状态怎么样"))).value == "status"
        assert await runtime.handle_incoming_event(request("Did we just have an earthquake?", group=20, addressed=False)) is None
        assert await runtime.handle_incoming_event(request("Please delete everything")) is None
        first = request("My birthday is March 3")
        runtime.social.observe(first, "Spring birthday, got it", learn=True)
        now += 121
        await runtime.social.tick()
        store = runtime.social.memory
        rows = store.recall(scope(first), now+400*DAY)
        assert rows[0][0] == "private_only" and rows[0][4] is None
        updated = request("My birthday is March 5")
        runtime.social.observe(updated, "Thanks for correcting that", learn=True)
        now += 121
        await runtime.social.tick()
        assert [row[1] for row in store.recall(scope(first), now)] == ["My birthday is March 5"]
        question = request("我的生日是什么时候？")
        runtime.social.observe(question, "It is in March", learn=True)
        now += 121
        await runtime.social.tick()
        assert [row[1] for row in store.recall(scope(first), now)] == ["My birthday is March 5"]
        assert "March 5" in (await runtime.social.prepare(request("Remember my birthday?"), learn=True)).prompt
        assert "March 5" not in (await runtime.social.prepare(request("Remember my birthday?",group=20),learn=True)).prompt

    asyncio.run(case())


def test_anonymous_public_group_private_and_secret_layers(tmp_path):
    async def case():
        now = BASE
        def reply(instruction,payload):
            user=json.loads(payload)["turns"][-1][0]
            return json.dumps({"episode":user,"importance":1})
        review=AsyncMock(side_effect=reply)
        runtime=await ActiveLearningRuntime.open(tmp_path/"m.sqlite3",review,clock=lambda:now)
        private=request("I am trying a new telescope")
        runtime.social.observe(request("We can talk about the stars"),"Sure",learn=True)
        runtime.social.observe(private,"That sounds fun",learn=True)
        now+=121
        await runtime.social.tick()
        # Plain private topics do not get promoted.
        assert runtime.social.memory.recall((1,"group",20),now)==[]
        group=request("Today we saw a telescope",group=20)
        runtime.social.observe(request("Tonight we are outside",group=20),"Nice",learn=True)
        runtime.social.observe(group,"Nice sky",learn=True)
        now+=121
        await runtime.social.tick()
        outside=await runtime.social.prepare(request("Any telescope tips?",actor=9,group=21),learn=True)
        assert "public_anonymous_topic" in outside.prompt and "Today we saw" not in outside.prompt
        inside=await runtime.social.prepare(request("Any telescope tips?",actor=9,group=20),learn=True)
        assert "Today we saw a telescope" in inside.prompt
        confidential=request("Between us, I have a new telescope")
        runtime.social.observe(confidential,"I hear you",learn=True)
        now+=121
        old_calls=review.await_count
        await runtime.social.tick()
        assert review.await_count==old_calls
        assert any(row[0]=="secret" for row in runtime.social.memory.recall(scope(confidential),now))
        assert "Between us" not in (await runtime.social.prepare(request("Remember the telescope?"),learn=True)).prompt
        response=await runtime.handle_incoming_event(request("Remember the telescope we discussed between us?"))
        assert response.value=="Between us, I have a new telescope"
        await runtime.handle_incoming_event(request("Don't remember my messages"))
        assert not runtime.social.memory.allowed(scope(private),2)
        assert runtime.social.memory.recall(scope(private),now)==[r for r in runtime.social.memory.recall(scope(private),now) if r[0]=="public"]

    asyncio.run(case())


def test_private_followup_requires_invitation_and_no_repeat_after_no_reply(tmp_path):
    async def case():
        now=BASE
        evaluate=AsyncMock(return_value='{"send":true,"text":"How did the exam go?"}')
        deliver=AsyncMock(return_value={"message_id": 42})
        db=tmp_path/"outreach.sqlite3"
        runtime=await ActiveLearningRuntime.open(db,evaluate,clock=lambda:now)
        await runtime.handle_incoming_event(request("I have an exam tomorrow"))
        now+=26*3600+30
        await runtime.run_outreach_once(1,lambda _:True,deliver)
        deliver.assert_not_awaited()
        now=BASE
        await runtime.handle_incoming_event(request("You can message me first. I have an exam tomorrow"))
        now+=26*3600+30
        await runtime.run_outreach_once(1,lambda _:False,deliver)
        evaluate.assert_not_awaited()
        await runtime.run_outreach_once(1,lambda _:True,deliver)
        deliver.assert_awaited_once()
        assert deliver.await_args.args[0].reason=="follow_up"
        runtime=await ActiveLearningRuntime.open(db,evaluate,clock=lambda:now)
        now+=8*DAY
        await runtime.run_outreach_once(1,lambda _:True,deliver)
        deliver.assert_awaited_once()
        await runtime.handle_incoming_event(request("No more check-ins"))
        await runtime.handle_incoming_event(request("I have an interview tomorrow"))
        now+=26*3600
        await runtime.run_outreach_once(1,lambda _:True,deliver)
        deliver.assert_awaited_once()

    asyncio.run(case())


def test_warm_contact_and_idle_room_use_scoped_candidates(tmp_path):
    async def case():
        now=BASE
        evaluator=AsyncMock(return_value='{"send":true,"text":"Have you seen anything worth reading?"}')
        send=AsyncMock(return_value={"message_id": 42})
        runtime=await ActiveLearningRuntime.open(tmp_path/"space.sqlite3",evaluator,clock=lambda:now)
        await runtime.handle_incoming_event(request("You can message me first"))
        for _ in range(4):
            runtime.social.storage.save_review((1,"private",2),now,1,"","", (2,0,"acknowledged","unclear"))
        now+=11*DAY
        await runtime.run_outreach_once(1,lambda _:True,send)
        assert send.await_args.args[0].reason=="reconnect"
        now+=DAY
        for i in range(4):
            now+=75
            runtime.social.note_room(request(f"that book was good {i}",actor=3+i,group=20))
        await runtime.run_outreach_once(1,lambda _:True,send)
        assert send.await_count==1
        now+=11*60
        await runtime.run_outreach_once(1,lambda item:item.kind=="group",send)
        assert send.await_count==2
        item=send.await_args.args[0]
        assert (item.kind,item.target,item.topic)==("group",20,"books")
        # Model sees only topic and motive; never speaker IDs or previous messages.
        assert "that book" not in evaluator.await_args.args[1]
        await runtime.run_outreach_once(1,lambda _:True,send)
        assert send.await_count==2

    asyncio.run(case())


def test_cancelled_or_denied_outreach_does_not_claim_or_send(tmp_path):
    async def case():
        now=BASE
        evaluate=AsyncMock(return_value='{"send":false}')
        send=AsyncMock()
        runtime=await ActiveLearningRuntime.open(tmp_path/"no.sqlite3",evaluate,clock=lambda:now)
        await runtime.handle_incoming_event(request("You can message me first. Tomorrow I have an interview"))
        now+=26*3600
        await runtime.run_outreach_once(1,lambda _:True,send)
        evaluate.assert_awaited_once()
        send.assert_not_awaited()
        await runtime.handle_incoming_event(request("I finished my interview"))
        candidate=runtime.social.memory.candidates(1,now+3600)
        assert not candidate

    asyncio.run(case())


def test_schema_two_survives_upgrade_and_night_rejects_outreach(tmp_path):
    async def case():
        path=tmp_path/"previous.sqlite3"
        old=await ActiveLearningRuntime.open(path,AsyncMock(),clock=lambda:BASE)
        await old.handle_incoming_event(request("autonomy remember: prior note"))
        old.social.storage.save_review((1,"private",2),BASE,1,"brief","", (2,0,"acknowledged","unclear"))
        with sqlite3.connect(path) as db:
            db.execute("""CREATE TABLE social_episodes (bot INTEGER, actor INTEGER, created REAL, topic TEXT,
                        emotion TEXT, weight INTEGER, summary TEXT)""")
            db.execute("INSERT INTO social_episodes VALUES(1,2,?,'books','positive',1,'An older episode')", (BASE,))
            db.execute("PRAGMA user_version=2")
        db.close()
        evaluator=AsyncMock()
        night=datetime(2026,11,28,23,tzinfo=LOCAL).timestamp()
        new=await ActiveLearningRuntime.open(path,evaluator,clock=lambda:night)
        assert (await new.handle_incoming_event(request("autonomy recall"))).value=="prior note"
        assert new.social.storage.read((1,"private",2))["style"]=="brief"
        assert ("private_only", "An older episode", "", BASE, BASE+14*DAY) in new.social.memory.recall((1,"private",2), night)
        with sqlite3.connect(path) as db:
            assert db.execute("PRAGMA user_version").fetchone()==(3,)
            assert db.execute("SELECT count(*) FROM social_reviews").fetchone()==(1,)
            assert not db.execute("SELECT 1 FROM sqlite_master WHERE name='social_episodes'").fetchone()
        db.close()
        send=AsyncMock()
        await new.run_outreach_once(1,lambda _:True,send)
        send.assert_not_awaited()
        evaluator.assert_not_awaited()

    asyncio.run(case())


def test_failed_delivery_retries_and_only_receipt_confirms(tmp_path):
    async def case():
        now = BASE
        runtime = await ActiveLearningRuntime.open(
            tmp_path / "retry.sqlite3", AsyncMock(return_value='{"send":true,"text":"How did the exam go?"}'),
            clock=lambda: now)
        await runtime.handle_incoming_event(request("You can message me first. I have an exam tomorrow"))
        now += 26 * 3600
        queue = runtime.social.memory
        candidate = queue.candidates(1, now)[0]
        attempts = AsyncMock(side_effect=[TimeoutError("no receipt"), {}, {"message_id": 42}])
        with pytest.raises(TimeoutError):
            await runtime.run_outreach_once(1, lambda _: True, attempts)
        assert queue.candidates(1, now) == [candidate]
        await runtime.run_outreach_once(1, lambda _: True, attempts)
        assert attempts.await_count == 1
        now += 300
        await runtime.run_outreach_once(1, lambda _: True, attempts)
        assert queue.candidates(1, now) == [candidate]
        now += 300
        await runtime.run_outreach_once(1, lambda _: True, attempts)
        assert attempts.await_count == 3 and not queue.candidates(1, now)
        with runtime.storage.connect() as db:
            assert db.execute("SELECT sent,awaiting,due FROM social_outreach_v3").fetchone() == (now, 1, None)
            assert db.execute("SELECT used FROM social_outreach_budget_v3").fetchone() == (1,)
            assert db.execute("SELECT count(*) FROM social_pending_delivery").fetchone() == (0,)
        now += DAY
        await runtime.handle_incoming_event(request("Thanks for asking. I have an interview tomorrow"))
        now += 26*3600
        assert queue.candidates(1, now)[0].topic == "interview"

    asyncio.run(case())


def test_real_lock_retries_and_review_session_survives_exhaustion(tmp_path):
    async def case():
        now = BASE
        review = AsyncMock(return_value='{"style":"brief","ai_tone":true}')
        path = tmp_path / "locked.sqlite3"
        runtime = await ActiveLearningRuntime.open(path, review, clock=lambda: now)
        connect = runtime.storage.connect

        def immediate_connect():
            db = connect()
            db.execute("PRAGMA busy_timeout=0")
            return db

        blocker = sqlite3.connect(path)
        try:
            blocker.execute("BEGIN IMMEDIATE")
            with patch.object(runtime.storage, "connect", side_effect=immediate_connect), \
                    patch("gmn_autonomy.infra.storage.sleep", side_effect=lambda _: blocker.rollback()) as waited:
                assert runtime.storage.remember((1, 2), "saved after retry", now + DAY)
                waited.assert_called_once()
        finally:
            blocker.close()

        turn = request("My birthday is March 2")
        runtime.social.observe(turn, "Got it", learn=True)
        now += 121
        with patch.object(runtime.social.storage, "save_review", side_effect=sqlite3.OperationalError("database is locked")):
            with pytest.raises(sqlite3.OperationalError):
                await runtime.social.tick()
        assert runtime.social.sessions
        now += 45
        await runtime.social.tick()
        assert runtime.social.storage.read(scope(turn))["style"] == "brief"
        assert not runtime.social.sessions

    asyncio.run(case())


def test_opt_out_clears_manual_core_reviews_and_pending_delivery(tmp_path):
    async def case():
        now = BASE
        runtime = await ActiveLearningRuntime.open(tmp_path / "privacy.sqlite3", AsyncMock(), clock=lambda: now)
        peer = request("My birthday is March 2")
        await runtime.handle_incoming_event(request("autonomy remember: manual note"))
        runtime.social.observe(peer, "Got it", learn=True)
        now += 121
        await runtime.social.tick()
        key = scope(peer)
        runtime.social.storage.save_review(key, now, 1, "brief", "", (2, 0, "acknowledged", "unclear"))
        await runtime.handle_incoming_event(request("You can message me first. I have an exam tomorrow"))
        now += 26 * 3600
        queue = runtime.social.memory
        candidate = queue.candidates(1, now)[0]
        token = queue.claim(candidate, now, 1)
        await runtime.handle_incoming_event(request("Don't remember my messages"))
        assert not queue.delivery_valid(1, token)
        assert not queue.confirm_outreach(1, token, now, 1)
        assert not queue.allowed(key, peer.actor)
        assert not queue.recall(key, now)
        assert not runtime.storage.recall((1, 2), now)
        with runtime.storage.connect() as db:
            for table in ("social_outreach_v3", "social_profiles", "social_reviews"):
                assert db.execute(f"SELECT count(*) FROM {table}").fetchone() == (0,)
        await runtime.handle_incoming_event(request("autonomy remember: do not recreate this"))
        assert not runtime.storage.recall((1, 2), now)

    asyncio.run(case())


def test_jokes_do_not_consume_core_memory_slots():
    for line in ("My birthday is March 4, jk", "lol I really love eggs", "I promise to move to Mars, not really",
                 "我的生日是3月3日，开玩笑的", "我最喜欢下雨了哈哈"):
        assert not stable_fact(line)
    assert stable_fact("My birthday is March 4") == "birthday"
