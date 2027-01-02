import asyncio
from unittest.mock import AsyncMock
from contextlib import closing
from types import SimpleNamespace

import pytest

from gmn_autonomy import ActiveLearningRuntime, HostEvent
from gmn_autonomy.infra.memory_v3 import MemoryStore, TOPICS
from gmn_autonomy.infra.social_storage import SocialStore
from gmn_autonomy.infra.storage import EpisodeStore
from gmn_autonomy.v3 import scoped_hints, topic_of


@pytest.fixture
def store(tmp_path):
    episodes = EpisodeStore(tmp_path / "memory.sqlite3")
    SocialStore(episodes)
    return MemoryStore(episodes)


def test_expiry_capacity_and_pruning(store):
    scope = (1, "private", 2)

    def save(key, expires=None, now=100):
        return store.remember(scope, 2, "private_only", key, key, "music", now, expires)

    for n in range(31):
        assert save(str(n)) is None
    save("old", 110)
    store.mark_mentioned(scope, ["old"], 105)
    assert len(store.recall(scope, 110)) == len(store.recall_rich(scope, 110)) == 31
    assert save("last", now=110) is None
    assert save("extra", now=110) == "capacity"
    assert save("last", now=111) is None
    with closing(store.episodes.connect()) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 3
        assert db.execute("SELECT count(*) FROM social_memories_v3").fetchone()[0] == 32
    save("old", 130, 115)
    assert store.recall_rich(scope, 116)[0]["last_mentioned"] == 0
    assert store.prune(130) == 1
    assert len(store.recall(scope, 131)) == 32


def test_expired_recent_entries_do_not_evict_live_episode(store):
    scope = (1, "group", 3)
    for n in range(24):
        store.remember(scope, 2, "group_only", str(n), str(n), "music", n, 100 if n else 200)
    store.mark_mentioned(scope, ["23"], 99)
    store.remember(scope, 2, "group_only", "fresh", "fresh", "music", 100, 200)
    assert {r[1] for r in store.recall(scope, 100)} == {"0", "fresh"}


@pytest.mark.parametrize("topic", sorted(TOPICS))
def test_topic_scope_and_cooldown(store, topic):
    assert len(TOPICS) == 14 and topic_of(topic) == topic
    group, private = (1, "group", 3), (1, "private", 2)
    for scope, tier in [(group, "group_only"), (private, "private_only"), (private, "secret")]:
        store.remember(scope, 2, tier, tier, tier, topic, 10, 200)
    store.remember(group, 2, "public", topic, topic, topic, 10, 200)
    public = {"public_anonymous_topic": topic}

    def hints(scope, now=20):
        event = SimpleNamespace(text=topic, group=scope[2] if scope[1] == "group" else None)
        rows = store.recall_rich(scope, now)
        return scoped_hints(rows, event, now=now, cooldown_seconds=10)

    assert hints((1, "group", 4)) == hints((1, "private", 5)) == [public]
    assert hints((2, "group", 3)) == []
    for scope, tier in [(group, "group_only"), (private, "private_only")]:
        assert sorted(item.get("detail", "") for item in hints(scope)) == ["", tier]
        store.mark_mentioned(scope, [tier], 20)
        assert hints(scope, 29) == [public]
    store.mark_mentioned((1, "public", 0), [topic], 20)
    for scope in (group, private):
        assert not hints(scope, 29)
        assert len(hints(scope, 30)) == 2
        assert not hints(scope, 200)


def test_public_only_prompt_marks_topic_without_repeating_it(tmp_path):
    async def case():
        runtime = await ActiveLearningRuntime.open(
            tmp_path / "topic.sqlite3", AsyncMock(), clock=lambda: 50000)
        coach = runtime.social
        coach.memory.remember((1, "group", 3), 2, "public", "food", "food", "food", 49000, 60000)
        event = HostEvent(1, 2, 4, True, "Any food ideas?")
        first = await coach.prepare(event, learn=True)
        second = await coach.prepare(event, learn=True)
        assert "public_anonymous_topic" in first.prompt
        assert "public_anonymous_topic" not in second.prompt
        assert coach.memory.recall_rich((1, "group", 4), 50000)[0]["mention_count"] == 1

    asyncio.run(case())
