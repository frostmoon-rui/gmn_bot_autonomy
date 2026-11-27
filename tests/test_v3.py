import asyncio
from datetime import datetime, timedelta
import json
import sqlite3
from unittest.mock import AsyncMock

from gmn_autonomy import ActiveLearningRuntime, HostEvent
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
        deliver=AsyncMock()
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
        send=AsyncMock()
        runtime=await ActiveLearningRuntime.open(tmp_path/"space.sqlite3",evaluator,clock=lambda:now)
        await runtime.handle_incoming_event(request("You can message me first"))
        for _ in range(4):
            runtime.social.storage.save_review((1,"private",2),now,1,"","","", (2,0,"acknowledged","unclear"))
        now+=11*DAY
        await runtime.run_outreach_once(1,lambda _:True,send)
        assert send.await_args.args[0].reason=="reconnect"
        now+=DAY
        for i in range(5):
            now+=5
            runtime.social.note_room(request(f"lol that book was good {i}",actor=3+i,group=20))
        await runtime.run_outreach_once(1,lambda _:True,send)
        assert send.await_count==1
        now+=13*60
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
        old.social.storage.save_review((1,"private",2),BASE,1,"brief","","", (2,0,"acknowledged","unclear"))
        with sqlite3.connect(path) as db:
            db.execute("PRAGMA user_version=2")
        db.close()
        evaluator=AsyncMock()
        night=datetime(2026,11,28,23,tzinfo=LOCAL).timestamp()
        new=await ActiveLearningRuntime.open(path,evaluator,clock=lambda:night)
        assert (await new.handle_incoming_event(request("autonomy recall"))).value=="prior note"
        assert new.social.storage.read((1,"private",2))["style"]=="brief"
        with sqlite3.connect(path) as db:
            assert db.execute("PRAGMA user_version").fetchone()==(3,)
            assert db.execute("SELECT count(*) FROM social_reviews").fetchone()==(1,)
        db.close()
        send=AsyncMock()
        await new.run_outreach_once(1,lambda _:True,send)
        send.assert_not_awaited()
        evaluator.assert_not_awaited()

    asyncio.run(case())
