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
        failure = ConnectionError("not connected")
        failure.delivery_failed_before_send = True
        attempts = AsyncMock(side_effect=[failure, {"status": "failed"}, {"message_id": 42}])
        with pytest.raises(ConnectionError):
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
    assert stable_fact("I promise to visit my brother on Sunday") == "commitment"
    assert stable_fact("I really love my sister's cooking") == "preference"
    assert stable_fact("我承诺带我的朋友去看展") == "commitment"
    assert stable_fact("My brother and I went hiking") == "relation"


def test_earlier_turn_stable_fact_survives_final_turn_episode(tmp_path):
    async def case():
        now = BASE
        review = AsyncMock(return_value=json.dumps({
            "style": "keep",
            "room": "keep",
            "ai_tone": False,
            "episode": "I am excited about my telescope",
            "topic": "astronomy",
            "emotion": "positive",
            "importance": 2,
        }))
        runtime = await ActiveLearningRuntime.open(tmp_path / "facts.sqlite3", review, clock=lambda: now)
        first = request("My birthday is March 3")
        second = request("Thanks, I am excited about my telescope")
        runtime.social.observe(first, "Spring birthday, got it", learn=True)
        runtime.social.observe(second, "Clear skies tonight", learn=True)
        now += 121
        await runtime.social.tick()
        review.assert_awaited_once()
        rows = runtime.social.memory.recall(scope(first), now)
        texts = {text: (tier, expires) for tier, text, _, _, expires in rows}
        assert texts["My birthday is March 3"] == ("private_only", None)
        assert texts["I am excited about my telescope"] == ("private_only", now - 121 + 21 * DAY)
        assert runtime.social.memory.recall(scope(first), now + 30 * DAY) == [
            ("private_only", "My birthday is March 3", "", now - 121, None)
        ]

    asyncio.run(case())

def test_group_review_keeps_earlier_confidential_turn_out_of_memory(tmp_path):
    async def case():
        now = BASE
        earlier = "Between us, today we saw a telescope"
        review = AsyncMock(return_value=json.dumps({"episode": earlier, "importance": 3}))
        runtime = await ActiveLearningRuntime.open(tmp_path / "group.sqlite3", review, clock=lambda: now)
        first = request(earlier, group=20)
        last = request("Today we saw a telescope", group=20)
        runtime.social.observe(first, "Understood", learn=True)
        runtime.social.observe(last, "Nice sky", learn=True)
        now += 121
        await runtime.social.tick()
        review.assert_not_awaited()
        assert runtime.social.memory.recall(scope(first), now) == []

    asyncio.run(case())

def test_earlier_episode_does_not_replace_a_later_stable_fact(tmp_path):
    async def case():
        now = BASE
        episode = "I am excited about my telescope"
        fact = "My birthday is March 3"
        review = AsyncMock(return_value=json.dumps({"episode": episode, "importance": 2}))
        runtime = await ActiveLearningRuntime.open(tmp_path / "earlier.sqlite3", review, clock=lambda: now)
        first = request(episode)
        runtime.social.observe(first, "Clear skies tonight", learn=True)
        runtime.social.observe(request(fact), "A spring birthday", learn=True)
        now += 121
        await runtime.social.tick()
        review.assert_awaited_once()
        memories = {text: (tier, expires) for tier, text, _, _, expires in runtime.social.memory.recall(scope(first), now)}
        assert memories == {"I am excited about my telescope": ("private_only", BASE + 21 * DAY),
                            "My birthday is March 3": ("private_only", None)}

    asyncio.run(case())


def test_matching_excerpt_cannot_replace_the_stable_fact(tmp_path):
    async def case():
        now = BASE
        excerpt = "I am excited about my telescope"
        statement = f"{excerpt}. My birthday is March 3"
        review = AsyncMock(return_value=json.dumps({"episode": excerpt}))
        runtime = await ActiveLearningRuntime.open(tmp_path / "same-turn.sqlite3", review, clock=lambda: now)
        event = request(statement)
        runtime.social.observe(event, "A spring birthday", learn=True)
        now += 121
        await runtime.social.tick()
        review.assert_awaited_once()
        assert [(tier, text, expires) for tier, text, _, _, expires in
                runtime.social.memory.recall(scope(event), BASE + 30 * DAY)] == [("private_only", "My birthday is March 3", None)]

    asyncio.run(case())


def test_group_review_keeps_the_excerpt_on_its_source_turn(tmp_path):
    async def case():
        now = BASE
        earlier = "Today we saw a telescope"
        review = AsyncMock(return_value=json.dumps({"episode": earlier}))
        runtime = await ActiveLearningRuntime.open(tmp_path / "group-excerpt.sqlite3", review, clock=lambda: now)
        first = request(earlier, group=20)
        runtime.social.observe(first, "Nice sky", learn=True)
        runtime.social.observe(request("Today we saw another telescope", group=20), "Nice again", learn=True)
        now += 121
        await runtime.social.tick()
        review.assert_awaited_once()
        rows = runtime.social.memory.recall(scope(first), BASE + 121)
        assert [(tier, text) for tier, text, _, _, _ in rows if tier != "public"] == [("group_only", earlier)]

    asyncio.run(case())


@pytest.mark.parametrize(("fact", "expected"), [
    ("My birthday is June 17", "My birthday is June 17"),
    ("I promise to bring the spare cable", "I promise to bring the spare cable"),
    ("我的生日是6月17日", "我的生日是6月17日"),
    ("我承诺带备用电线", "我承诺带备用电线"),
    ("I promise to visit my brother on Sunday", "I promise to visit my brother on Sunday"),
])
def test_long_private_turn_extracts_fact_before_the_review_limit(tmp_path, fact, expected):
    async def case():
        now = BASE
        review = AsyncMock(return_value=json.dumps({"episode": "I enjoyed the walk"}))
        runtime = await ActiveLearningRuntime.open(tmp_path / "long.sqlite3", review, clock=lambda: now)
        earlier = request("I enjoyed the walk")
        runtime.social.observe(earlier, "Glad to hear", learn=True)
        text = "I walked past the old park. " * 20 + fact + "。 I will see you later."
        runtime.social.observe(request(text), "Understood", learn=True)
        now += 121
        await runtime.social.tick()
        review.assert_awaited_once()
        assert [(tier, text) for tier, text, _, _, expires in
                runtime.social.memory.recall(scope(earlier), now + 30 * DAY) if expires is None] == [
                    ("private_only", expected)
                ]

    asyncio.run(case())


def test_long_confidential_private_turn_saves_secret_fact_without_review(tmp_path):
    async def case():
        now = BASE
        review = AsyncMock(return_value="{}")
        runtime = await ActiveLearningRuntime.open(tmp_path / "secret-long.sqlite3", review, clock=lambda: now)
        within = "Between us, My birthday is March 3. " + "I walked past the old park. " * 10
        after = "Between us, " + "I walked past the old park. " * 10 + "I promise to bring the spare cable."
        first = request(within)
        assert runtime.social.observe(first, "Understood", learn=True)
        now += 121
        await runtime.social.tick()
        assert runtime.social.observe(request(after), "Got it", learn=True)
        now += 121
        await runtime.social.tick()
        review.assert_not_awaited()
        rows = runtime.social.memory.recall(scope(first), now + 30 * DAY)
        assert {(tier, text, expires) for tier, text, _, _, expires in rows} == {
            ("secret", "My birthday is March 3", None),
            ("secret", "I promise to bring the spare cable", None),
        }

    asyncio.run(case())


def test_incomplete_statement_before_full_fact_still_extracts_fact(tmp_path):
    async def case():
        now = BASE
        review = AsyncMock(return_value="{}")
        runtime = await ActiveLearningRuntime.open(tmp_path / "multi-fact.sqlite3", review, clock=lambda: now)
        short = request("My birthday is coming up! My birthday is March 3.")
        long_text = "My birthday is coming up! " + "I walked past the old park. " * 10 + "My birthday is March 3."
        assert runtime.social.observe(short, "Got it", learn=True)
        now += 121
        await runtime.social.tick()
        assert [row[:2] for row in runtime.social.memory.recall(scope(short), now + 30 * DAY)] == [
            ("private_only", "My birthday is March 3")
        ]
        assert runtime.social.observe(request(long_text), "Got it", learn=True)
        now += 121
        await runtime.social.tick()
        assert [row[:2] for row in runtime.social.memory.recall(scope(short), now + 30 * DAY)] == [
            ("private_only", "My birthday is March 3")
        ]

    asyncio.run(case())


def test_confidential_session_preserves_earlier_fact_and_avoids_midword_cut(tmp_path):
    async def case():
        now = BASE
        review = AsyncMock(return_value="{}")
        runtime = await ActiveLearningRuntime.open(tmp_path / "mixed-secret.sqlite3", review, clock=lambda: now)
        earlier = request("My birthday is March 3")
        long_secret = ("Between us, I walked all the way up the dark hill behind the station tonight "
                       "carrying the heavy tripod and the new eyepiece.")
        assert runtime.social.observe(earlier, "Spring birthday", learn=True)
        assert runtime.social.observe(request(long_secret), "Understood", learn=True)
        now += 121
        await runtime.social.tick()
        review.assert_not_awaited()
        rows = runtime.social.memory.recall(scope(earlier), now)
        secrets = [text for tier, text, _, _, expires in rows if tier == "secret"]
        assert len(secrets) == 1
        assert secrets[0].endswith("the new") and secrets[0] in long_secret
        assert [text for tier, text, _, _, expires in rows
                if tier == "private_only" and expires is None] == ["My birthday is March 3"]

    asyncio.run(case())


def test_long_confidential_joke_or_question_is_not_promoted_to_secret_fact(tmp_path):
    async def case():
        now = BASE
        review = AsyncMock(return_value="{}")
        runtime = await ActiveLearningRuntime.open(tmp_path / "late-joke.sqlite3", review, clock=lambda: now)
        padding = "I walked past the old park. " * 10
        for suffix in ("jk", "?"):
            text = "Between us, My birthday is March 3. " + padding + suffix
            assert not runtime.social.observe(request(text), "Understood", learn=True)
        now += 121
        await runtime.social.tick()
        review.assert_not_awaited()
        assert runtime.social.memory.recall(scope(request("hi")), now) == []

    asyncio.run(case())


def test_late_private_flag_preserves_secret_fact_and_episode(tmp_path):
    async def case():
        now = BASE
        review = AsyncMock(return_value="{}")
        runtime = await ActiveLearningRuntime.open(tmp_path / "late-flag.sqlite3", review, clock=lambda: now)
        padding = "The old park was quiet. " * 11
        fact_turn = request("My birthday is March 3. " + padding + "Between us.")
        episode_turn = request(padding + "Between us, I have a new telescope.")
        group_turn = request(padding + "Between us, today we saw a telescope.", group=20)
        assert runtime.social.observe(fact_turn, "Got it", learn=True)
        assert runtime.social.observe(episode_turn, "Nice", learn=True)
        assert runtime.social.observe(group_turn, "Understood", learn=True)
        now += 121
        await runtime.social.tick()
        now += 121
        await runtime.social.tick()
        review.assert_not_awaited()
        rows = runtime.social.memory.recall(scope(fact_turn), now)
        assert {(tier, text, expires) for tier, text, _, _, expires in rows} == {
            ("secret", "My birthday is March 3", None),
            ("secret", "Between us, I have a new telescope.", now - 242 + 7 * DAY),
        }
        assert runtime.social.memory.recall(scope(group_turn), now) == []

    asyncio.run(case())


def test_confidential_episode_handles_late_own_and_unbroken_text():
    from gmn_autonomy.social import _confidential_episode

    late_own = "Between us, " + "x" * 105 + " I walked home tonight"
    assert _confidential_episode(late_own) == "I walked home tonight"
    unbroken = "Between us, I" + "x" * 130
    assert _confidential_episode(unbroken) == ""


def test_forget_and_social_prune_retry_on_write_lock(tmp_path):
    async def case():
        now = BASE
        path = tmp_path / "lock-forget.sqlite3"
        runtime = await ActiveLearningRuntime.open(path, AsyncMock(), clock=lambda: now)
        await runtime.handle_incoming_event(request("autonomy remember: keep note"))
        connect = runtime.storage.connect

        def immediate_connect():
            db = connect()
            db.execute("PRAGMA busy_timeout=0")
            return db

        for op in (
            lambda: runtime.social.memory.forget((1, "private", 2), 2),
            lambda: runtime.social.storage.prune(now),
        ):
            blocker = sqlite3.connect(path)
            try:
                blocker.execute("BEGIN IMMEDIATE")
                with patch.object(runtime.storage, "connect", side_effect=immediate_connect), \
                        patch("gmn_autonomy.infra.storage.sleep", side_effect=lambda _: blocker.rollback()) as waited:
                    op()
                    waited.assert_called_once()
            finally:
                blocker.close()
        assert runtime.storage.recall((1, 2), now) == []

    asyncio.run(case())


def test_outreach_evaluates_and_sends_without_time_window(tmp_path):
    async def case():
        now = BASE
        evaluate = AsyncMock(return_value='{"send":true,"text":"How did the exam go?"}')
        send = AsyncMock(return_value={"message_id": 7})
        runtime = await ActiveLearningRuntime.open(tmp_path / "any_hour.db", evaluate, clock=lambda: now)
        await runtime.handle_incoming_event(request("You can message me first. I have an exam tomorrow"))
        # Overnight hour (no 9:00-21:00 restriction allowed)
        now += 29 * 3600
        assert runtime.social.memory.candidates(1, now)
        await runtime.run_outreach_once(1, lambda _: True, send)
        evaluate.assert_awaited_once()
        send.assert_awaited_once()
    asyncio.run(case())


def test_drop_topic_preserves_consent_for_a_future_invitation(tmp_path):
    async def case():
        now = BASE
        runtime = await ActiveLearningRuntime.open(tmp_path / "drop.db", AsyncMock(), clock=lambda: now)
        await runtime.handle_incoming_event(request("You can message me first. I have an exam tomorrow"))
        store = runtime.social.memory
        now += 26 * 3600
        candidate = store.candidates(1, now)[0]
        token = store.claim(candidate, now, 1)
        assert token
        await runtime.handle_incoming_event(request("Stop asking!"))
        assert not store.delivery_valid(1, token)
        assert not store.candidates(1, now + 3600)
        await runtime.handle_incoming_event(request("I have an interview tomorrow"))
        assert store.candidates(1, now + DAY)
    asyncio.run(case())

@pytest.mark.parametrize("receipt", [
    {"status": "async", "retcode": 1, "message_id": 9}, {"status": "ok", "retcode": 0},
    {"retcode": 0, "message_id": "0"}, {}, TimeoutError(),
])
def test_ambiguous_outreach_consumed_without_success(tmp_path, receipt):
    async def case():
        now = BASE
        runtime = await ActiveLearningRuntime.open(
            tmp_path / "unknown.db", AsyncMock(return_value='{"send":true,"text":"How did the exam go?"}'),
            clock=lambda: now)
        await runtime.handle_incoming_event(request("You can message me first. I have an exam tomorrow"))
        now += 26 * 3600
        deliver = AsyncMock(side_effect=[receipt])
        try:
            await runtime.run_outreach_once(1, lambda _: True, deliver)
        except TimeoutError:
            assert isinstance(receipt, TimeoutError)
        now += 601
        await runtime.run_outreach_once(1, lambda _: True, deliver)
        assert deliver.await_count == 1
        with runtime.storage.connect() as db:
            assert db.execute("SELECT event FROM social_outreach_outcomes").fetchall() == [("unknown",)]
            assert db.execute("SELECT due,awaiting FROM social_outreach_v3").fetchone() == (None, 1)
    asyncio.run(case())
