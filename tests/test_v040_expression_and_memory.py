"""Tests covering WISH-001 (natural expression), WISH-002 (semantic memory), opt-out, and lossless DB migration."""
import asyncio
from contextlib import closing
from datetime import datetime
import json
import sqlite3
from unittest.mock import AsyncMock

from gmn_autonomy import ActiveLearningRuntime, HostEvent
from gmn_autonomy.core.conversation import LOCAL, render
from gmn_autonomy.core.expression import (
    AntiTemplateGuard,
    classify_feedback_signals,
    decide_expression,
    derive_adaptive_profile,
    is_technical_content,
)
from gmn_autonomy.core.memory_parser import parse_message_facts
from gmn_autonomy.infra.memory_v3 import DAY
from gmn_autonomy.social import scope

BASE = datetime(2026, 12, 1, 18, tzinfo=LOCAL).timestamp()


def test_long_message_tail_birthday_and_multilingual_facts_extracted_before_truncation(tmp_path):
    """Scenario 8: Facts at the very end of long messages in CN/EN/JA/RU are understood before truncation."""
    padding = "Today was pretty busy with routine errands and weather updates. " * 12  # > 750 chars
    long_cn = padding + "对了，顺便提一下我的生日是11月19日。"
    long_ja = padding + "私の誕生日は11月19日です。"
    long_ru = padding + "Мой день рождения 19 ноября."
    long_en = padding + "By the way, my birthday is November 19. And I promise to bring the calibration cable on Friday."

    for sample in (long_cn, long_ja, long_ru, long_en):
        facts = parse_message_facts(sample, kind="private")
        assert any(f.fact_key == "birthday" and f.subject_role == "self" and f.permanent for f in facts), sample

    en_facts = parse_message_facts(long_en, kind="private")
    assert any(f.memory_type == "commitment" and "calibration cable" in f.text for f in en_facts)

    async def case():
        now = BASE
        rt = await ActiveLearningRuntime.open(tmp_path / "long_tail.sqlite3", AsyncMock(return_value="{}"), clock=lambda: now)
        ev = HostEvent(1, 22, None, True, long_en)
        assert rt.social.observe(ev, "Got it, noted!", learn=True)
        now += 121
        await rt.social.tick()
        rows = rt.social.memory.recall(scope(ev), now + 60 * DAY)
        texts = [r[1] for r in rows]
        assert any("November 19" in t for t in texts)
        assert any("calibration cable" in t for t in texts)

    asyncio.run(case())


def test_commitment_cancellation_date_correction_and_third_party_attribution(tmp_path):
    """Scenario 9: Cancellations clear active commitments, corrections overwrite dates, third-party/jokes/speculation stay separate."""
    # Third-party attribution must NOT overwrite speaker's own birthday.
    other_facts = parse_message_facts("My colleague said his birthday is April 1. Tom's birthday is May 2.", kind="private")
    assert not any(f.subject_role == "self" and f.fact_key == "birthday" for f in other_facts)

    # Jokes, hypotheticals, and uncertain guesses must NOT become permanent confirmed core facts.
    assert parse_message_facts("My birthday is April 1, just kidding!", kind="private") == []
    assert parse_message_facts("Imagine if my birthday is April 1.", kind="private") == []
    uncertain = parse_message_facts("Maybe I promise to bring snacks tomorrow.", kind="private")
    assert all(f.confidence == "uncertain" and not f.permanent for f in uncertain)

    async def case():
        now = BASE
        rt = await ActiveLearningRuntime.open(tmp_path / "lifecycle.sqlite3", AsyncMock(return_value="{}"), clock=lambda: now)
        s = (1, "private", 33)
        # 1. Create a commitment
        assert rt.social.observe(HostEvent(1, 33, None, True, "I promise to go hiking on Saturday."), "Sounds great!", learn=True)
        now += 121
        await rt.social.tick()
        assert any("hiking" in r[1] for r in rt.social.memory.recall(s, now))

        # 2. Cancel the commitment without first-person pronoun
        assert rt.social.observe(HostEvent(1, 33, None, True, "The hiking plan on Saturday is cancelled."), "No worries.", learn=True)
        now += 121
        await rt.social.tick()
        assert not any("hiking" in r[1] for r in rt.social.memory.recall(s, now))

        # 3. Birthday correction replaces earlier date
        assert rt.social.observe(HostEvent(1, 33, None, True, "My birthday is June 10."), "Noted!", learn=True)
        now += 121
        await rt.social.tick()
        assert rt.social.observe(HostEvent(1, 33, None, True, "Actually correction, my birthday is June 12."), "Updated!", learn=True)
        now += 121
        await rt.social.tick()
        birthdays = [r[1] for r in rt.social.memory.recall(s, now) if "June" in r[1]]
        assert len(birthdays) == 1 and "June 12" in birthdays[0]

        # 4. Third-party report does NOT overwrite speaker's birthday
        assert rt.social.observe(HostEvent(1, 33, None, True, "My friend's birthday is August 8."), "Nice!", learn=True)
        now += 121
        await rt.social.tick()
        birthdays_after = [r[1] for r in rt.social.memory.recall(s, now) if "birthday" in r[1].lower()]
        assert all("June 12" in b for b in birthdays_after)

        # 5. Mention throttling prevents repeatedly surfacing the exact same non-requested memory within cooldown.
        assert rt.social.observe(HostEvent(1, 33, None, True, "I really love astronomy telescopes."), "Fun hobby!", learn=True)
        now += 121
        await rt.social.tick()
        first_plan = await rt.social.prepare(HostEvent(1, 33, None, True, "Let's chat about telescopes"), learn=True)
        assert first_plan.transient
        second_plan = await rt.social.prepare(HostEvent(1, 33, None, True, "Any other telescope thoughts?"), learn=True)
        # Immediately repeated mention is throttled on non-explicit-recall turns.
        assert not second_plan.transient

    asyncio.run(case())


def test_natural_expression_preserves_technical_code_commands_and_steps():
    """Scenario 10: Anti-template scrubbing cleans casual boilerplate while leaving technical output untouched."""
    guard = AntiTemplateGuard()
    scope_key = (1, "private", 5)
    guard.note_reply(scope_key, "Sounds good, meow!")
    guard.note_reply(scope_key, "Sure thing, meow!")

    # Casual boilerplate + repeated catchphrase + trailing filler question are cleaned.
    casual = "I'm so sorry, sorry! I understand how you feel. Try resting tonight, meow! Hope that helps! What do you think?"
    cleaned = guard.scrub_reply(scope_key, casual, avoid_question=True)
    assert "Hope that helps" not in cleaned
    assert "What do you think" not in cleaned
    assert not cleaned.endswith("meow!")

    # Technical output with code blocks, CLI flags, SQL, stack traces is preserved VERBATIM.
    tech_reply = (
        "Run `pytest -q --maxfail=1` to isolate the SQLite lock:\n"
        "```python\n"
        "def connect(path):\n"
        "    return sqlite3.connect(path, timeout=20)\n"
        "```\n"
        "Does HTTP 503 still appear in stderr?"
    )
    assert is_technical_content(tech_reply)
    assert guard.scrub_reply(scope_key, tech_reply, avoid_question=True) == tech_reply
    assert render(tech_reply) is None  # Left intact for host raw delivery!


def test_group_silence_when_already_answered_or_over_talking_and_silence_not_negative():
    """Scenario 11: Reduce duplicate interjections when someone already answered; silence != negative feedback."""
    dec = decide_expression(
        text="Thanks for the tip!",
        mood="banter",
        phase_name="normal",
        cue="",
        turns=(),
        recent=("How do I check SQLite journal mode?", "You can run PRAGMA journal_mode in sqlite3."),
        group=True,
        passive=True,
        profile={"warmth": 2, "style": "balanced", "room": "normal"},
        feedback_counts={},
        bot_recent_count=0,
    )
    assert dec.action == "silence"
    assert dec.factors["already_answered"] is True

    # Over-talking in a group triggers silence for passive chimes.
    over = decide_expression(
        text="Anyone playing games tonight?",
        mood="banter",
        phase_name="normal",
        cue="",
        turns=(),
        recent=("nice",),
        group=True,
        passive=True,
        profile={"warmth": 1, "style": "balanced", "room": "normal"},
        feedback_counts={},
        bot_recent_count=3,
    )
    assert over.action == "silence"
    assert over.factors["spoke_too_much"] is True

    # Silence alone must NOT be treated as negative feedback.
    sigs = classify_feedback_signals([("Good morning", "Morning!")])
    assert sigs == ("ambiguous_silence",)
    base_prof = derive_adaptive_profile({"warmth": 2, "style": "balanced", "room": "normal"}, {})
    silent_prof = derive_adaptive_profile({"warmth": 2, "style": "balanced", "room": "normal"}, {"ambiguous_silence": 20})
    assert base_prof == silent_prof


def test_opt_out_and_forget_purge_all_tables_including_proposals_and_feedback(tmp_path):
    """Scenario 21: Opt-out/forget cleans all memories, reviews, feedback, desire votes, and orphaned proposals."""
    async def case():
        now = BASE
        async def review(prompt, payload):
            if "Independently audit" in prompt:
                return json.dumps({"approved": True, "label": "extract tabular formulas accurately"})
            return json.dumps({
                "style": "brief", "ai_tone": False,
                "desire": {"topic": "open", "source": "social", "turn": 1,
                           "problem": "missed table formula", "capability": "extract tabular formulas accurately"},
            })

        db_path = tmp_path / "optout.sqlite3"
        rt = await ActiveLearningRuntime.open(db_path, review, clock=lambda: now)
        ev = HostEvent(1, 55, None, True, "My birthday is April 9. Could you support formula extraction?")
        assert rt.social.observe(ev, "I misread the formula.", learn=True)
        now += 121
        await rt.social.tick()
        assert rt.social.storage.desires.ranked(1, now)
        assert rt.social.memory.recall(scope(ev), now)

        # Opt out completely.
        await rt.set_learning(ev, False)
        assert not rt.social.memory.allowed(scope(ev), 55)
        assert rt.social.memory.recall(scope(ev), now) == []
        assert rt.social.storage.desires.ranked(1, now) == []
        with closing(sqlite3.connect(db_path)) as db:
            for tbl in ("social_memories_v3", "memories", "social_profiles", "social_reviews",
                        "social_expression_feedback", "autonomy_desires", "autonomy_desire_proposals"):
                assert db.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0] == 0, tbl

    asyncio.run(case())


def test_legacy_v3_database_lossless_upgrade_and_rollback_compatibility(tmp_path):
    """Scenario 22: Existing production v3 SQLite upgrades losslessly and preserves PRAGMA user_version=3 for rollback."""
    db_path = tmp_path / "prod_v3.sqlite3"
    now = BASE
    day = int(now // DAY)
    with closing(sqlite3.connect(db_path)) as db, db:
        db.executescript("""
            CREATE TABLE memories(id INTEGER PRIMARY KEY, bot INTEGER NOT NULL, actor INTEGER NOT NULL,
                text TEXT NOT NULL, expires REAL NOT NULL, UNIQUE(bot, actor, text));
            CREATE TABLE social_memories_v3(
                bot INTEGER NOT NULL, kind TEXT NOT NULL, owner INTEGER NOT NULL, speaker INTEGER NOT NULL,
                tier TEXT NOT NULL, fact_key TEXT NOT NULL, text TEXT NOT NULL, topic TEXT NOT NULL,
                updated REAL NOT NULL, expires REAL,
                PRIMARY KEY(bot,kind,owner,speaker,tier,fact_key));
            CREATE TABLE social_outreach_v3(
                bot INTEGER NOT NULL, kind TEXT NOT NULL, owner INTEGER NOT NULL, consent INTEGER NOT NULL DEFAULT 0,
                last_in REAL NOT NULL DEFAULT 0, due REAL, topic TEXT NOT NULL DEFAULT '',
                sent REAL NOT NULL DEFAULT 0, awaiting INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(bot,kind,owner));
            CREATE TABLE autonomy_desires(
                bot INTEGER NOT NULL, topic TEXT NOT NULL, source TEXT NOT NULL,
                kind TEXT NOT NULL, actor TEXT NOT NULL, day INTEGER NOT NULL,
                at REAL NOT NULL, tier TEXT NOT NULL,
                PRIMARY KEY(bot,topic,source,kind,actor,day,at));
            PRAGMA user_version=3;
        """)
        db.execute("INSERT INTO social_memories_v3 VALUES(1,'private',7,7,'private_only','birthday','My birthday is March 3','',?,NULL)", (now,))
        db.execute("INSERT INTO autonomy_desires VALUES(1,'conversational_tone','friction','internal','',?,?,'self')", (day, now))
        db.execute("INSERT INTO autonomy_desires VALUES(1,'memory_precision','friction','internal','',?,?,'self')", (day, now))
        db.execute("INSERT INTO autonomy_desires VALUES(1,'source_checking','friction','internal','',?,?,'self')", (day, now))
        db.execute("INSERT INTO autonomy_desires VALUES(1,'tool_recovery','friction','internal','',?,?,'self')", (day, now))

    async def case():
        rt = await ActiveLearningRuntime.open(db_path, AsyncMock(return_value=None), clock=lambda: now)
        # All 4 production wishes intact without modification!
        ranked = rt.social.storage.desires.ranked(1, now, limit=None)
        assert {r["key"] for r in ranked} == {"conversational_tone", "memory_precision", "source_checking", "tool_recovery"}
        assert all(r["score"] == 2.0 for r in ranked)
        # Legacy birthday memory readable via both old 5-tuple recall and rich recall.
        old_rows = rt.social.memory.recall((1, "private", 7), now + 100 * DAY)
        assert old_rows == [("private_only", "My birthday is March 3", "", now, None)]
        # PRAGMA user_version stays 3 so older v0.3.x rollback never raises ValueError("Unsupported autonomy storage schema").
        with closing(sqlite3.connect(db_path)) as db:
            assert db.execute("PRAGMA user_version").fetchone()[0] == 3
            # Legacy SELECTs against original columns still work identically after rollback.
            legacy_read = db.execute("SELECT tier,text,topic,updated,expires FROM social_memories_v3").fetchall()
            assert legacy_read == [("private_only", "My birthday is March 3", "", now, None)]

    asyncio.run(case())


def test_model_unavailability_gracefully_degrades_without_crash(tmp_path):
    """Scenario 24: Model unavailability falls back gracefully while preserving grounded local gap signals."""
    async def case():
        now = BASE
        broken = AsyncMock(side_effect=RuntimeError("503 service unavailable"))
        rt = await ActiveLearningRuntime.open(tmp_path / "degrade.sqlite3", broken, clock=lambda: now)
        ev = HostEvent(1, 9, 42, True, "Fetch the latest report please")
        assert rt.social.observe(ev, "Download failed due to timeout", learn=True)
        now += 121
        await rt.social.tick()
        # Local grounded operational friction still captured cleanly without crashing.
        ranked = rt.social.storage.desires.ranked(1, now, limit=None)
        assert [(r["key"], r["score"]) for r in ranked] == [("tool_recovery", 2.0)]

    asyncio.run(case())
