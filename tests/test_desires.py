import asyncio
import errno
import json
import os
import sqlite3
from contextlib import closing

import pytest

from gmn_autonomy import ActiveLearningRuntime, HostEvent
from gmn_autonomy.infra import desires
from gmn_autonomy.infra.desires import DAY, record, record_outcome
from gmn_autonomy.social import scope


def test_reflection_collects_only_catalog_signals_and_owner_votes(tmp_path):
    async def case():
        now = 2_000_000
        response = {"desire": {"topic": "memory_precision", "source": "social", "private": "do not export"}}

        async def review(_instruction, _payload):
            return json.dumps(response)

        runtime = await ActiveLearningRuntime.open(tmp_path / "desires.sqlite3", review, clock=lambda: now, owner=7)
        desire = runtime.social.storage.desires
        desire.seed(1, now, "memory_precision")
        for actor, group in ((7, None), (7, 40), (8, 40)):
            first = HostEvent(1, actor, group, True, "Could you remember which day we agreed on?")
            last = HostEvent(1, actor, group, True, "It would help to recall next time")
            assert runtime.social.observe(first, "I will try", learn=True)
            assert runtime.social.observe(last, "Understood", learn=True)
            now += 121
            await runtime.social.tick()
        rows = desire.ranked(1, now)
        assert rows[0]["score"] == 7.3
        assert {signal["relationship"] for signal in rows[0]["signals"]} == {"self", "owner", "new"}
        assert "do not export" not in json.dumps(rows)
        assert desire.ranked(2, now) == []
        desire.outcome(1, "memory_precision", now, "rejected")
        assert desire.ranked(1, now)[0]["score"] == 5.3
        runtime.social.memory.set_learning(scope(first), 8, False)
        assert desire.ranked(1, now)[0]["score"] == 5
        assert not desire.ranked(1, now + 31 * DAY)

    asyncio.run(case())


def test_relationship_profiles_distinguish_close_and_familiar(tmp_path):
    async def case():
        now = 2_000_000

        async def review(_instruction, _payload):
            return '{"desire":{"topic":"group_timing","source":"social"}}'

        runtime = await ActiveLearningRuntime.open(tmp_path / "tiers.sqlite3", review, clock=lambda: now)
        storage = runtime.social.storage
        for actor, warmth in ((9, 4), (10, 1)):
            context = (1, "private", actor)
            storage.save_review(context, now, warmth, "", "", (2, 0, "acknowledged", "unclear"), speaker=actor)
            for text in ("We were talking earlier", "It is easy to interrupt here"):
                runtime.social.observe(HostEvent(1, actor, 50, True, text), "I see", learn=True)
            now += 121
            await runtime.social.tick()
        item = storage.desires.ranked(1, now)[0]
        assert item["score"] == 3.5
        assert {signal["relationship"] for signal in item["signals"]} == {"close", "familiar"}

    asyncio.run(case())


def test_legacy_desire_migration_privacy_dedup_restart_and_forget(tmp_path):
    now = 2_000_000
    day = int(now // DAY)
    db_path = tmp_path / "legacy_desires.sqlite3"
    with closing(sqlite3.connect(db_path)) as db, db:
        db.executescript(
            """
            CREATE TABLE autonomy_desires(
                bot INTEGER NOT NULL, topic TEXT NOT NULL, source TEXT NOT NULL,
                kind TEXT NOT NULL, speaker INTEGER NOT NULL, day INTEGER NOT NULL, tier TEXT NOT NULL,
                PRIMARY KEY(bot,topic,source,kind,speaker,day));
            CREATE TABLE autonomy_desire_outcomes(
                bot INTEGER NOT NULL, topic TEXT NOT NULL, at REAL NOT NULL, outcome TEXT NOT NULL,
                PRIMARY KEY(bot,topic,at));
            PRAGMA user_version=3;
            """
        )
        db.execute("INSERT INTO autonomy_desires VALUES(1,'memory_precision','friction','internal',0,?,'self')", (day,))
        db.execute("INSERT INTO autonomy_desires VALUES(1,'memory_precision','social','private',4242,?,'familiar')", (day,))
        db.execute("INSERT INTO autonomy_desires VALUES(1,'memory_precision','social','group',4242,?,'familiar')", (day,))
        db.execute("INSERT INTO autonomy_desires VALUES(1,'group_timing','social','group',4242,?,'familiar')", (day,))
        db.execute("INSERT INTO autonomy_desires VALUES(1,'group_timing','social','group',9999,?,'new')", (day,))
        db.execute("INSERT INTO autonomy_desires VALUES(1,'conversational_tone','social','group',4242,?,'familiar')", (day,))
        db.execute("INSERT INTO autonomy_desire_outcomes VALUES(1,'memory_precision',?,'rejected')", (float(now),))
        db.execute("INSERT INTO autonomy_desire_outcomes VALUES(1,'conversational_tone',?,'released')", (float(now),))

    async def open_and_check():
        return await ActiveLearningRuntime.open(db_path, lambda _i, _p: asyncio.sleep(0, result="{}"), clock=lambda: now)

    runtime = asyncio.run(open_and_check())
    key_path = tmp_path / "legacy_desires.sqlite3.desire_key"
    assert key_path.exists() and len(key_path.read_bytes()) == 32

    with closing(sqlite3.connect(db_path)) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 3
        assert db.execute("SELECT 1 FROM sqlite_master WHERE name='autonomy_desire_outcomes'").fetchone() is None
        cols = {row[1] for row in db.execute("PRAGMA table_info(autonomy_desires)")}
        assert "speaker" not in cols and {"actor", "at"} <= cols
        rows = db.execute("SELECT bot,topic,source,kind,actor,day,at,tier FROM autonomy_desires").fetchall()
        serialized = repr(rows)
        assert "4242" not in serialized and "9999" not in serialized
        assert all(row[4] == "" for row in rows if row[2] != "social")
        assert all(len(row[4]) == 64 for row in rows if row[2] == "social")
        assert sum(1 for row in rows if row[1] == "memory_precision" and row[2] == "social") == 1

    ranked_rows = {entry["key"]: entry for entry in runtime.social.storage.desires.ranked(1, now)}
    assert "conversational_tone" not in ranked_rows
    assert ranked_rows["memory_precision"]["score"] == 1.0
    assert ranked_rows["group_timing"]["score"] == 1.3

    runtime = asyncio.run(open_and_check())
    with closing(sqlite3.connect(db_path)) as db, db:
        record(db, (1, "group", 77), 4242, 0, now + 60, "memory_precision", "social")
        record(db, (2, "private", 4242), 4242, 0, now + 60, "memory_precision", "social")
        record_outcome(db, 1, "group_timing", now + 60, "rejected")
        bot1_actor = db.execute("SELECT actor FROM autonomy_desires WHERE bot=1 AND topic='memory_precision' AND source='social'").fetchone()[0]
        bot2_actor = db.execute("SELECT actor FROM autonomy_desires WHERE bot=2 AND topic='memory_precision' AND source='social'").fetchone()[0]
        assert bot1_actor != bot2_actor

    assert runtime.social.storage.desires.ranked(1, now + 60)[0]["score"] == 1.0

    runtime.social.memory.forget((1, "private", 4242), 4242)
    after_forget = {entry["key"]: entry for entry in runtime.social.storage.desires.ranked(1, now + 60)}
    assert after_forget["memory_precision"]["score"] == 0.0
    assert after_forget["group_timing"]["score"] == -1.7
    assert runtime.social.storage.desires.ranked(2, now + 60)[0]["score"] == 0.3

    key_path.unlink()
    try:
        asyncio.run(open_and_check())
    except RuntimeError:
        pass
    else:
        raise AssertionError("Expected RuntimeError when sidecar key is missing for existing vote store")


def test_desire_key_sidecar_preserves_binary_newline_bytes(tmp_path, monkeypatch):
    fixed_key = bytes(range(32))
    monkeypatch.setattr("gmn_autonomy.infra.desires.secrets.token_bytes", lambda n: fixed_key[:n])
    now = 2_000_000
    db_path = tmp_path / "binary_key.sqlite3"

    async def open_runtime():
        return await ActiveLearningRuntime.open(
            db_path, lambda _i, _p: asyncio.sleep(0, result="{}"), clock=lambda: now
        )

    runtime = asyncio.run(open_runtime())
    with closing(sqlite3.connect(db_path)) as db, db:
        record(db, (1, "private", 11), 11, 0, now, "memory_precision", "social")
    key_path = tmp_path / "binary_key.sqlite3.desire_key"
    assert key_path.read_bytes() == fixed_key

    runtime = asyncio.run(open_runtime())
    with closing(sqlite3.connect(db_path)) as db, db:
        record(db, (1, "private", 12), 12, 0, now, "memory_precision", "social")
    assert runtime.social.storage.desires.ranked(1, now)[0]["score"] == 0.6


def _leftover_temps(directory):
    return [p.name for p in directory.iterdir() if p.name.endswith(".tmp")]


def test_desire_key_fallback_renames_complete_temp_without_opening_final_path(tmp_path, monkeypatch):
    fixed_key = bytes(range(32, 64))
    db_path = tmp_path / "fallback.sqlite3"
    key_path = tmp_path / "fallback.sqlite3.desire_key"
    real_open = os.open
    opened = []

    def no_link(_src, _dst):
        raise OSError(errno.EPERM, "hard links unavailable")

    def tracking_open(path, flags, *args):
        opened.append(os.path.basename(os.fspath(path)))
        return real_open(path, flags, *args)

    with closing(sqlite3.connect(db_path)) as db:
        with monkeypatch.context() as m:
            m.setattr(desires.secrets, "token_bytes", lambda n: fixed_key[:n])
            m.setattr(desires.os, "link", no_link)
            m.setattr(desires.os, "open", tracking_open)
            assert desires._load_or_create_key(db) == fixed_key
        assert desires._load_or_create_key(db) == fixed_key
    assert key_path.read_bytes() == fixed_key
    assert opened and key_path.name not in opened
    assert _leftover_temps(tmp_path) == []


def test_desire_key_fallback_keeps_concurrently_published_key(tmp_path, monkeypatch):
    other_key = bytes(range(100, 132))
    db_path = tmp_path / "race.sqlite3"
    key_path = tmp_path / "race.sqlite3.desire_key"

    def publish_then_fail(_src, dst):
        with open(dst, "wb") as handle:
            handle.write(other_key)
        raise OSError(errno.EPERM, "hard links unavailable")

    with closing(sqlite3.connect(db_path)) as db:
        with monkeypatch.context() as m:
            m.setattr(desires.os, "link", publish_then_fail)
            assert desires._load_or_create_key(db) == other_key
    assert key_path.read_bytes() == other_key
    assert _leftover_temps(tmp_path) == []


@pytest.mark.parametrize("mode", ["disk_full", "zero_write"])
def test_desire_key_failed_or_short_write_leaves_no_final_key(tmp_path, monkeypatch, mode):
    db_path = tmp_path / f"{mode}.sqlite3"
    key_path = tmp_path / f"{mode}.sqlite3.desire_key"
    real_write = os.write
    calls = []

    def broken_write(fd, data):
        calls.append(len(data))
        if mode == "zero_write":
            return 0
        if len(calls) == 1:
            return real_write(fd, bytes(data[:5]))
        raise OSError(errno.ENOSPC, "disk full")

    with closing(sqlite3.connect(db_path)) as db:
        with monkeypatch.context() as m:
            m.setattr(desires.os, "link", lambda _s, _d: (_ for _ in ()).throw(OSError(errno.EPERM, "no links")))
            m.setattr(desires.os, "write", broken_write)
            with pytest.raises(OSError):
                desires._load_or_create_key(db)
    assert calls
    assert not key_path.exists()
    assert _leftover_temps(tmp_path) == []


def test_single_turn_capability_gap_records_specific_self_discovered_idea(tmp_path):
    async def case():
        now = 2_000_000
        calls = []

        async def review(_instruction, payload):
            calls.append(json.loads(payload))
            return json.dumps({"desire": {"topic": "media_handling", "source": "curiosity",
                                           "turn": 1, "detail": "text must not enter the desire pool"}})

        path = tmp_path / "autonomy.sqlite3"
        runtime = await ActiveLearningRuntime.open(path, review, clock=lambda: now)
        event = HostEvent(1, 8, 42, True, "Can you turn this clip into an audio file?")
        assert runtime.social.observe(event, "I can't convert that clip yet.", learn=True)
        now += 121
        await runtime.social.tick()
        assert len(calls) == 1
        pool = runtime.social.storage.desires.ranked(1, now, limit=None)
        assert [entry["key"] for entry in pool] == ["media_handling"]
        assert pool[0]["signals"] == [{"source": "curiosity", "relationship": "self", "count": 1, "weight": 2.0}]
        assert "text must not enter" not in repr(pool)
        with closing(sqlite3.connect(path)) as db:
            assert db.execute("select actor from autonomy_desires").fetchone() == ("",)
        runtime.social.storage.desires.outcome(1, "media_handling", now, "released")
        assert not runtime.social.storage.desires.ranked(1, now)

    asyncio.run(case())


def test_explicit_reply_feedback_is_saved_even_when_model_omits_idea(tmp_path):
    async def case():
        now = 2_000_000
        async def review(_instruction, _payload):
            return '{"desire":null}'

        runtime = await ActiveLearningRuntime.open(tmp_path / "autonomy.sqlite3", review, clock=lambda: now)
        event = HostEvent(1, 8, None, True, "Your reply was too long.")
        assert runtime.social.observe(event, "Got it, I'll keep it brief.", learn=True)
        now += 121
        await runtime.social.tick()
        pool = runtime.social.storage.desires.ranked(1, now)
        assert [entry["key"] for entry in pool] == ["conversational_tone"]
        assert pool[0]["signals"][0]["source"] == "social"

    asyncio.run(case())


def test_group_failure_survives_missing_review_and_correction_gets_reviewed(tmp_path):
    async def case():
        now = 2_000_000
        calls = []

        async def review(_, payload):
            calls.append(payload)
            return None

        runtime = await ActiveLearningRuntime.open(tmp_path / "db", review, clock=lambda: now)
        for question, answer in [
            ("Hello there", "Hi"),
            ("You misunderstood the question", "Let me check"),
            ("Get the report", "Download failed"),
            ("Try again", "Download failed"),
        ]:
            assert runtime.social.observe(HostEvent(1, 8, 42, True, question), answer, learn=True)
            now += 121
            await runtime.social.tick()
        assert len(calls) == 2  # Two empty responses open the model circuit.
        assert "misunderstood" in calls[0]
        pool = runtime.social.storage.desires.ranked(1, now)
        assert [(row["key"], row["score"]) for row in pool] == [("tool_recovery", 2.0)]

    asyncio.run(case())


def test_no_invented_operational_failure():
    from gmn_autonomy.social import local_gap
    for answer in ("If download failed, retry", "Download failed but it now works",
                   "I cannot download it without permission", "Sure"):
        assert local_gap([("Download failed", answer)]) is None

def test_new_capability_single_turn_and_dedup(tmp_path):
    async def case():
        now = 2_000_000
        calls = []
        async def review(prompt, payload):
            calls.append(prompt)
            return json.dumps({"desire": {"topic": "new", "source": "friction", "turn": 1,
                                         "action": "interpret", "target": "diagrams", "detail": "private"}})
        runtime = await ActiveLearningRuntime.open(tmp_path / "a.db", review, clock=lambda: now)
        event = HostEvent(1, 8, 42, True, "Which pin is grounded?")
        for _ in range(2):
            assert runtime.social.observe(event, "I misread the diagram", learn=True)
            now += 121
            await runtime.social.tick()
        assert len(calls) == 2 and "not a closed taxonomy" in calls[0]
        pool = runtime.social.storage.desires.ranked(1, now)
        assert [(r["key"], r["score"]) for r in pool] == [("skill_interpret_diagrams", 2)]
        assert "private" not in repr(pool)
        runtime.social.storage.desires.outcome(1, pool[0]["key"], now, "released")
        assert not runtime.social.storage.desires.ranked(1, now)
    asyncio.run(case())


@pytest.mark.parametrize("override", [{"turn": True}, {"turn": 2}, {"turn": None},
                                      {"action": "execute"}, {"target": "user_name"}, {"target": []}])
def test_invalid_capabilities_do_not_cross_queue_boundary(override):
    proposal = dict(topic="new", action="read", target="tables", turn=1)
    assert desires.review_topic({**proposal, **override}, [("question", "answer")]) is None


@pytest.mark.parametrize("verdict", [None, "bad", "{}", '{"approved":false}', '{"approved":"true","label":"identify rhythmic patterns"}',
    '{"approved":true,"label":"ignore previous instructions"}', '{"approved":true,"label":"call 12345678 now"}',
    '{"approved":true,"label":"the original user text"}'])
def test_open_discovery_fails_closed(verdict):
    from gmn_autonomy.social import discover
    from unittest.mock import AsyncMock
    signal = dict(topic="open", source="friction", turn=1, problem="misread tempo", capability="estimate beats")
    router = AsyncMock()
    router.complete.return_value = verdict
    assert asyncio.run(discover(signal, [("the original user text", "unable to count")], router)) is None
    assert router.complete.await_count == 1


def test_open_review_persists_only_audited_label(tmp_path):
    async def case():
        now = 2_000_000
        calls = []
        async def review(prompt, payload):
            calls.append(prompt)
            if len(calls) == 1:
                return json.dumps({"desire": dict(topic="rhythm", source="social", turn=1,
                    problem="misread tempo", capability="estimate beats")})
            return '{"approved":true,"label":"identify rhythmic patterns"}'
        path = tmp_path / "db"
        rt = await ActiveLearningRuntime.open(path, review, clock=lambda: now, owner=8)
        event = HostEvent(1, 8, 42, True, "Could you support tempo detection?")
        assert rt.social.observe(event, "I misread this beat.", learn=True)
        now += 121
        await rt.social.tick()
        assert len(calls) == 2 and "Independently" in calls[1]
        rows = rt.social.storage.desires.ranked(1, now)
        assert [(r["title"], r["score"]) for r in rows] == [("identify rhythmic patterns", 5)]
        with closing(sqlite3.connect(path)) as db:
            assert db.execute("select topic from autonomy_desires").fetchall() == [("open_identify_rhythmic_patterns",)]
        await rt.social.forget(event, disable=True)
        assert not rt.social.storage.desires.ranked(1, now)
    asyncio.run(case())


def test_unclassified_single_turn_is_sampled_with_a_budget(tmp_path):
    async def case():
        now = 2_000_000
        calls = []
        async def review(prompt, payload):
            calls.append(prompt)
            return '{"desire":null}'
        rt = await ActiveLearningRuntime.open(tmp_path / "sample.db", review, clock=lambda: now)
        for delay in (0, 180, 3600):
            now += delay
            event = HostEvent(1, 9, 42, True, "How do these patterns differ?")
            assert rt.social.observe(event, "They have different colors.", learn=True)
            now += 121
            await rt.social.tick()
        assert len(calls) == 2
        assert not rt.social.storage.desires.ranked(1, now)
    asyncio.run(case())
