import asyncio
import json
import sqlite3
from unittest.mock import AsyncMock

import pytest

from gmn_autonomy import ActiveLearningRuntime
from gmn_autonomy.social import parse_review, plain
from gmn_autonomy.v3 import grounded_quote, retain


def test_review_shape_and_enum_normalization():
    fence = chr(96) * 3
    payload = json.dumps({"review": {"ai_tone": "\u662f", "mood_shift": "\u7f13\u89e3"}})
    assert parse_review(fence + "json\n" + payload + "\n" + fence) == (
        {"ai_tone": True, "mood_shift": "eased"}, "")
    assert parse_review("{}")[1] == "missing_fields"
    assert parse_review("[]")[1] == "non_object_json"
    assert parse_review('{"episode":')[1] == "invalid_json"


def test_exact_span_before_clipping():
    assert grounded_quote("Today  we saw cats!", "Today we saw cats\uff01") == "Today  we saw cats!"
    assert not grounded_quote("A" * 180, "A" * 180 + " invented")
    assert not grounded_quote("cannot", "can not")


@pytest.mark.parametrize("source,quote", [
    ("Today we played  games!", "Today we played games!"),
    ("\u4eca\u5929\u5927\u5bb6\u89c0\u661f\u3002", "\u4eca\u5929\u5927\u5bb6\u89c0\u661f."),
])
def test_group_review_metrics_and_scope(tmp_path, source, quote):
    async def case():
        db = tmp_path / "review.db"
        engine = await ActiveLearningRuntime.open(db, AsyncMock())
        scope = (1, "group", 2)
        turns = [(x, "reply") for x in ("I am worried", "again", source, "another", "I am glad")]
        await engine.social._apply(scope, 3, 1000, turns, json.dumps({"episode": quote, "mood_shift": "EASED"}))
        with sqlite3.connect(db) as conn:
            assert conn.execute("pragma user_version").fetchone() == (3,)
            assert conn.execute("select engagement,mood_shift from social_reviews").fetchone() == ("continued", "eased")
            assert conn.execute("select text from social_memories_v3 where tier='group_only'").fetchall() == [(source,)]
            assert conn.execute("select detail from autonomy_telemetry_daily where metric='review_degraded'").fetchone() == ("partial_fields",)
        assert all(row[1] != source for row in engine.social.memory.recall((1, "group", 4), 1001))
    asyncio.run(case())


def test_private_group_and_opt_out(tmp_path):
    async def case():
        engine = await ActiveLearningRuntime.open(tmp_path / "private.db", AsyncMock())
        store = engine.social.memory
        group, private = (1, "group", 2), (1, "private", 3)

        async def save(key, text):
            return await retain(store, key, 3, [(text, "")], 1000, {"episode": text}, plain)

        for text in ("Today we played games, keep it private", "Today we played games @someone",
                     "Today we played games, password", "a telescope", "today we saw nothing"):
            assert await save(group, text)
        assert not store.recall(group, 1001)
        text = "I saw a telescope"
        await save(private, text)
        assert any(row[:2] == ("private_only", text) for row in store.recall(private, 1001))
        assert not store.recall(group, 1001)
        store.set_learning(group, 3, False)
        await save(group, "Today we saw cats")
        assert not store.recall(group, 1001)
    asyncio.run(case())


def test_untrusted_review_cannot_invent_feedback_or_events(tmp_path):
    async def case():
        db = tmp_path / "evidence.db"
        engine = await ActiveLearningRuntime.open(db, AsyncMock())
        group = (1, "group", 2)
        turns = [("Today we saw cats", "ok"), ("Today we played games", "nice")]
        payload = {"engagement": "acknowledged", "mood_shift": "eased",
                   "episode": "Today we played games for money"}
        await engine.social._apply(group, 3, 1000, turns, json.dumps(payload))
        with sqlite3.connect(db) as conn:
            assert conn.execute("select engagement,mood_shift from social_reviews").fetchone() == ("continued", "unclear")
            assert not conn.execute("select 1 from social_memories_v3 where tier!='public'").fetchall()
            assert conn.execute("select detail from autonomy_telemetry_daily where metric='memory_filtered'").fetchone() == ("ungrounded",)
    asyncio.run(case())
