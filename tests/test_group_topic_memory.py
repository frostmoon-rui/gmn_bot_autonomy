"""Offline coverage for anonymous topic admission and review diagnostics."""
import asyncio
from contextlib import closing
import sqlite3
from unittest.mock import AsyncMock

import pytest

from gmn_autonomy import ActiveLearningRuntime
from gmn_autonomy.infra.memory_v3 import TOPICS
from gmn_autonomy.infra.telemetry import _clean_detail, record_metric
from gmn_autonomy.social import plain
from gmn_autonomy.v3 import WORD, retain, topic_of


GROUP = (1, "group", 2)
PRIVATE = (1, "private", 3)


@pytest.mark.parametrize("topic,en,zh", [
    ("tech", "We tried programming", "\u4e00\u8d77\u7f16\u7a0b"),
    ("travel", "We went hiking", "\u4e00\u8d77\u65c5\u884c"),
    ("food", "We had lunch", "\u521a\u521a\u5403\u996d"),
    ("movies", "We watched a film", "\u6628\u665a\u770b\u7535\u5f71"),
    ("study", "We studied together", "\u4e00\u8d77\u590d\u4e60"),
    ("photography", "We took photos", "\u4e00\u8d77\u62cd\u7167"),
])
def test_shared_topics(tmp_path, topic, en, zh):
    async def case():
        assert set(WORD) == TOPICS
        runtime = await ActiveLearningRuntime.open(tmp_path / "topics.db", AsyncMock())
        store = runtime.social.memory
        for text in (en, zh):
            assert topic_of(text) == topic
            assert await retain(store, GROUP, 3, [(text, "")], 1000, {"episode": text}, plain) is None
            rows = store.recall(GROUP, 1001)
            assert any(r[:2] == ("group_only", text) and r[4] for r in rows)
            other = store.recall((1, "group", 4), 1001)
            assert [r[:2] for r in other] == [("public", topic)]
    asyncio.run(case())


def test_no_private_or_restricted_text_shared(tmp_path):
    async def case():
        runtime = await ActiveLearningRuntime.open(tmp_path / "privacy.db", AsyncMock())
        store = runtime.social.memory
        for suffix in (" @someone", " phone", " email", " address", " password", " birthday",
                       " passport", " secret", " https://example.org", " don't tell anyone",
                       " I caught a cold", "\u4fdd\u5bc6", "\u8eab\u4efd\u8bc1"):
            text = "We watched a film" + suffix
            assert await retain(store, GROUP, 3, [(text, "")], 1000, {"episode": text}, plain)
        assert not store.recall(GROUP, 1001)
        for text in ('My coworker said: "My birthday is April 1"', '\u4ed6\u8bf4\u6211\u751f\u65e5'):
            assert await retain(store, PRIVATE, 3, [(text, "")], 1000, {"episode": text}, plain) == "ownership"
        assert not store.recall(PRIVATE, 1001)
        text = "I watched a film"
        await retain(store, PRIVATE, 3, [(text, "")], 1000, {"episode": text}, plain)
        assert not store.recall(GROUP, 1001)
        assert await retain(store, GROUP, 3, [(text, "")], 1000, {}, plain) == "group_context"
        store.set_learning(GROUP, 3, False)
        assert await retain(store, GROUP, 3, [("We watched a film", "")], 1000, {}, plain) == "disabled"
        assert not store.recall(GROUP, 1001)
    asyncio.run(case())


def test_single_anonymous_reason_per_review(tmp_path):
    async def case():
        path = tmp_path / "review.db"
        runtime = await ActiveLearningRuntime.open(path, AsyncMock())
        turns = [("Just chatting", "okay")] * 5
        await runtime.social._apply(PRIVATE, 3, 1000, turns, '{"episode":""}')
        await runtime.social._apply(PRIVATE, 3, 1001, [("I went hiking", "okay"), *turns],
                                    '{"episode":"I went hiking"}')
        with closing(sqlite3.connect(path)) as db:
            assert db.execute("PRAGMA user_version").fetchone() == (3,)
            query = "SELECT detail,count FROM autonomy_telemetry_daily WHERE metric='memory_filtered'"
            assert db.execute(query).fetchall() == [("no_episode", 1)]
            record_metric(db, 1, 1001, "memory_filtered", detail="untrusted_label")
            assert ("unknown", 1) in db.execute(query).fetchall()
            assert _clean_detail("\u79c1\u5bc6" + "a" * 70) == "a" * 48
    asyncio.run(case())
