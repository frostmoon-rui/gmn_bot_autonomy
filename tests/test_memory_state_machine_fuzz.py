"""Deterministic traces against the real SQLite store, with no model or network."""
import asyncio
from contextlib import closing
from itertools import permutations
import random
from unittest.mock import AsyncMock

import pytest

from gmn_autonomy import ActiveLearningRuntime, HostEvent
from gmn_autonomy.infra.memory_v3 import DAY, MemoryStore
from gmn_autonomy.infra.social_storage import SocialStore
from gmn_autonomy.infra.storage import EpisodeStore
from gmn_autonomy.social import plain
from gmn_autonomy.v3 import retain, scoped_hints


PRIVATE = (1, "private", 2)


@pytest.fixture
def store(tmp_path):
    db = EpisodeStore(tmp_path / "facts.db")
    SocialStore(db)
    return MemoryStore(db)


async def save(store, text, now=100, scope=PRIVATE, actor=2, quote=None):
    evidence = {"episode": text if quote is None else quote}
    return await retain(store, scope, actor, [(text, "")], now, evidence, plain)


@pytest.mark.parametrize("lines", [
    ("\u6211\u7279\u522b\u559c\u6b22\u732b\u732b", "\u6211\u73b0\u5728\u4e0d\u518d\u559c\u6b22\u732b\u732b\u4e86", "\u6211\u7279\u522b\u559c\u6b22\u5496\u5561", "\u6211\u6539\u6210\u559c\u6b22\u8336\u4e86",
     "\u6211\u7684\u8003\u8bd5\u5728\u5468\u4e00", "\u6211\u7684\u8003\u8bd5\u6539\u5230\u5468\u4e94\u4e86", "\u6211\u660e\u5929\u6709\u9762\u8bd5", "\u9762\u8bd5\u5df2\u7ecf\u7ed3\u675f\u4e86",
     "\u6211\u660e\u5929\u53bb\u65c5\u884c", "\u65c5\u884c\u53d6\u6d88\u4e86", "\u6211\u7684\u751f\u65e5\u662f5\u67083\u65e5", "\u4e0d\u5bf9\uff0c\u6211\u751f\u65e5\u5176\u5b9e\u662f 6 \u6708 15 \u65e5"),
    ("I really love cats", "I no longer like cats", "I like coffee", "I switched to tea",
     "My exam is on Monday", "My exam was rescheduled to Friday", "I have an interview on Friday",
     "My interview has ended", "My trip is on Friday", "The trip was cancelled",
     "My birthday is May 3", "Actually my birthday is June 15"),
    ("\u79c1\u306f\u732b\u304c\u597d\u304d\u3067\u3059", "\u79c1\u306f\u3082\u3046\u732b\u304c\u597d\u304d\u3058\u3083\u306a\u3044", "\u79c1\u306f\u30b3\u30fc\u30d2\u30fc\u304c\u597d\u304d\u3067\u3059", "\u79c1\u306f\u304a\u8336\u306b\u5909\u3048\u307e\u3057\u305f",
     "\u79c1\u306e\u8a66\u9a13\u306f\u6708\u66dc\u65e5\u3067\u3059", "\u79c1\u306e\u8a66\u9a13\u306f\u91d1\u66dc\u65e5\u306b\u5909\u66f4\u3055\u308c\u307e\u3057\u305f", "\u79c1\u306e\u9762\u63a5\u306f\u91d1\u66dc\u65e5\u3067\u3059",
     "\u9762\u63a5\u306f\u7d42\u308f\u3063\u305f", "\u79c1\u306e\u65c5\u884c\u306f\u91d1\u66dc\u65e5\u3067\u3059", "\u65c5\u884c\u306f\u4e2d\u6b62\u306b\u306a\u308a\u307e\u3057\u305f",
     "\u79c1\u306e\u8a95\u751f\u65e5\u306f5\u67083\u65e5\u3067\u3059", "\u5b9f\u306f\u79c1\u306e\u8a95\u751f\u65e5\u306f6\u670815\u65e5\u3067\u3059"),
    ("\u042f \u043b\u044e\u0431\u043b\u044e \u043a\u043e\u0448\u0435\u043a", "\u042f \u0431\u043e\u043b\u044c\u0448\u0435 \u043d\u0435 \u043b\u044e\u0431\u043b\u044e \u043a\u043e\u0448\u0435\u043a", "\u042f \u043b\u044e\u0431\u043b\u044e \u043a\u043e\u0444\u0435", "\u042f \u043f\u0435\u0440\u0435\u0448\u0451\u043b \u043d\u0430 \u0447\u0430\u0439",
     "\u0423 \u043c\u0435\u043d\u044f \u044d\u043a\u0437\u0430\u043c\u0435\u043d \u0432 \u043f\u043e\u043d\u0435\u0434\u0435\u043b\u044c\u043d\u0438\u043a", "\u042d\u043a\u0437\u0430\u043c\u0435\u043d \u043f\u0435\u0440\u0435\u043d\u0435\u0441\u043b\u0438 \u043d\u0430 \u043f\u044f\u0442\u043d\u0438\u0446\u0443", "\u0423 \u043c\u0435\u043d\u044f \u0441\u043e\u0431\u0435\u0441\u0435\u0434\u043e\u0432\u0430\u043d\u0438\u0435 \u0432 \u043f\u044f\u0442\u043d\u0438\u0446\u0443",
     "\u0421\u043e\u0431\u0435\u0441\u0435\u0434\u043e\u0432\u0430\u043d\u0438\u0435 \u0437\u0430\u043a\u043e\u043d\u0447\u0438\u043b\u043e\u0441\u044c", "\u041c\u043e\u044f \u043f\u043e\u0435\u0437\u0434\u043a\u0430 \u0432 \u043f\u044f\u0442\u043d\u0438\u0446\u0443", "\u041f\u043e\u0435\u0437\u0434\u043a\u0430 \u043e\u0442\u043c\u0435\u043d\u0435\u043d\u0430",
     "\u041c\u043e\u0439 \u0434\u0435\u043d\u044c \u0440\u043e\u0436\u0434\u0435\u043d\u0438\u044f 3 \u043c\u0430\u044f", "\u041d\u0430 \u0441\u0430\u043c\u043e\u043c \u0434\u0435\u043b\u0435 \u043c\u043e\u0439 \u0434\u0435\u043d\u044c \u0440\u043e\u0436\u0434\u0435\u043d\u0438\u044f 15 \u0438\u044e\u043d\u044f"),
])
def test_four_language_lifecycles_with_full_model_echo(store, lines):
    async def run():
        for i, msg in enumerate(lines):
            assert await save(store, msg, 100 + i) is None, (i, msg)
            assert all(any(r[1] in source for source in lines[:i+1]) for r in store.recall(PRIVATE, 100 + i))
        rows = store.recall_rich(PRIVATE, 112)
        assert len(rows) == 4
        for i in (1, 3, 5, 11):
            assert any(r["text"] in lines[i] for r in rows)
        inactive = store.recall_rich(PRIVATE, 112, include_inactive=True)
        assert {r["status"] for r in inactive} >= {"corrected", "superseded", "closed", "cancelled"}
        assert {r["text"] for r in rows} == {r[1] for r in store.recall(PRIVATE, 112 + 60 * DAY)}

    asyncio.run(run())


def test_false_updates_cannot_retire_facts_or_become_model_echoes(store):
    async def run():
        for text in ("I really love coffee", "I have an exam tomorrow", "My birthday is May 3"):
            assert await save(store, text) is None
        expected = store.recall_rich(PRIVATE, 100)
        for msg in (
            "My friend says I dislike coffee", "If my exam is cancelled, I will rest",
            "Imagine my exam is over", "I no longer like coffee?", "My exam might be cancelled",
            "My exam is not cancelled", "I dislike coffee /s", "My birthday is June 15. Just kidding!",
            "I cannot agree that my exam is cancelled", "Is my exam cancelled?",
            "\u6211\u4e0d\u559c\u6b22\u5496\u5561\u4e86\uff0c\u624d\u602a", "\u6211\u4e0d\u559c\u6b22\u5496\u5561\u4e86\uff0c\u5f00\u73a9\u7b11\u7684", "\u5047\u8bbe\u6211\u7684\u8003\u8bd5\u6539\u5230\u5468\u4e94",
            "\u6211\u7684\u670b\u53cb\u8bf4\u6211\u4e0d\u559c\u6b22\u5496\u5561\u4e86", "\u5982\u679c\u6211\u7684\u8003\u8bd5\u53d6\u6d88\u4e86", "\u6211\u7684\u8003\u8bd5\u6539\u5230\u5468\u4e94\u4e86\u5417",
            "\u4ed6\u8bf4\u6211\u751f\u65e5\u5176\u5b9e\u662f6\u670815\u65e5", "\u79c1\u306e\u8a66\u9a13\u306f\u4e2d\u6b62\u3067\u3059\u304b", "\u3082\u3057\u79c1\u306e\u8a66\u9a13\u304c\u4e2d\u6b62\u306a\u3089",
            "\u5f7c\u306f\u300c\u79c1\u306f\u30b3\u30fc\u30d2\u30fc\u304c\u5acc\u3044\u300d\u3068\u8a00\u3063\u305f", "\u79c1\u306e\u8a95\u751f\u65e5\u306f6\u670815\u65e5\u3067\u3059\u3002\u5197\u8ac7",
            "\u0415\u0441\u043b\u0438 \u043c\u043e\u0439 \u044d\u043a\u0437\u0430\u043c\u0435\u043d \u043e\u0442\u043c\u0435\u043d\u0451\u043d", "\u041e\u043d\u0430 \u0441\u043a\u0430\u0437\u0430\u043b\u0430, \u0447\u0442\u043e \u044f \u043d\u0435 \u043b\u044e\u0431\u043b\u044e \u043a\u043e\u0444\u0435",
            "\u042f \u043d\u0435 \u043b\u044e\u0431\u043b\u044e \u043a\u043e\u0444\u0435, \u0448\u0443\u0447\u0443", "\u041c\u043e\u0439 \u0434\u0435\u043d\u044c \u0440\u043e\u0436\u0434\u0435\u043d\u0438\u044f 15 \u0438\u044e\u043d\u044f?",
        ):
            await save(store, msg, 150)
            assert store.recall_rich(PRIVATE, 151) == expected, msg
        assert await save(store, "I visited the park", quote="I dislike coffee") == "ungrounded"
        assert store.recall_rich(PRIVATE, 151) == expected

    asyncio.run(run())


def test_legacy_conflicts_and_exact_evidence_through_review(tmp_path):
    async def run():
        clock = [500]
        rt = await ActiveLearningRuntime.open(tmp_path / "reviews.db", AsyncMock(return_value="{}"),
                                              clock=lambda: clock[0])
        coach = rt.social
        for key in ("preference:-", "preference:oldhash", "event:echo"):
            coach.memory.remember(PRIVATE, 2, "private_only", key, "I really love coffee", "", 100, None)
        sources = ["\u6211\u73b0\u5728\u4e0d\u518d\u559c\u6b22\u5496\u5561\u4e86", "My birthday is  May  3", "I have an exam tomorrow",
                   "\u6211\u7684\u8003\u8bd5\u6539\u5230\u5468\u4e94\u4e86", "\u6211\u660e\u5929\u6709\u9762\u8bd5"]
        for source in sources:
            assert coach.observe(HostEvent(1, 2, None, True, source), "OK", learn=True)
        clock[0] += 121
        await coach.tick()
        assert {r[1] for r in coach.memory.recall(PRIVATE, 621)} == {sources[i] for i in (0, 1, 3, 4)}
        await save(coach.memory, "My exam was cancelled", 622)
        assert {r[1] for r in coach.memory.recall(PRIVATE, 623)} == {sources[i] for i in (0, 1, 4)}
        # A confidential correction must also retire the visible version.
        await save(coach.memory, "Between us, my birthday is June 15", 625)
        rows = coach.memory.recall_rich(PRIVATE, 626)
        assert [r["tier"] for r in rows if r["fact_key"] == "birthday"] == ["secret"]
        assert "birthday" not in str(scoped_hints(rows, HostEvent(1, 2, None, True, "Remember?"), now=626))

    asyncio.run(run())


def test_ranking_is_stable_bounded_and_cooldown_applies_to_explicit_recall():
    event = HostEvent(1, 2, None, True, "Remember my coffee?")
    now = 100 * DAY

    def row(text, **kw):
        return dict({"tier": "private_only", "text": text, "topic": "", "updated": now}, **kw)

    rows = [row("I like coffee", memory_type="preference"),
            row("I spilled coffee", updated=now - 40 * DAY),
            row("I tried coffee", mention_count=8), row("I brewed coffee")]
    for order in permutations(rows):
        assert [r["detail"] for r in scoped_hints(order, event, now=now)] == [
            "I like coffee", "I brewed coffee", "I spilled coffee",
        ]
    blocked = [row("coffee", **kw) for kw in (
        {"tier": "secret"}, {"tier": "group_only"}, {"owner": 8}, {"speaker": 7}, {"bot": 2},
        {"confidence": "uncertain"}, {"expires": now}, {"last_mentioned": now - 3599},
        {"status": "closed"}, {"status": "cancelled"}, {"status": "superseded"},
    )]
    assert scoped_hints(blocked, event, now=now) == []
    assert scoped_hints([row("coffee", last_mentioned=now-3600)], event, now=now)
    for query, evidence in (("coffee", "\u6211\u4e0d\u559c\u6b22\u5496\u5561\u4e86"), ("my trips", "\u041c\u043e\u044f \u043f\u043e\u0435\u0437\u0434\u043a\u0430 \u0432 \u043f\u044f\u0442\u043d\u0438\u0446\u0443"),
                            ("\u6821\u51c6\u661f\u56fe", "\u6211\u5728\u8c03\u8bd5\u661f\u56fe"), ("calibrations", "I saved a calibration")):
        assert scoped_hints([row(evidence)], HostEvent(1, 2, None, True, query), now=now) == [
            {"scope": "private_only", "detail": evidence}]
    assert scoped_hints([("private_only", "old", "", now - DAY, now)], event, now=now) == []
    assert scoped_hints([row("unsafe", tier="public", topic="games")],
                        HostEvent(1, 2, 4, True, "games"), now=now) == [{"public_anonymous_topic": "games"}]


@pytest.mark.parametrize("seed", [17, 93])
def test_seeded_memory_state_machine(store, seed):
    """Compare scoped retrieval to independent per-speaker state after every operation."""
    rng = random.Random(seed)
    private = [(1, "private", actor) for actor in (2, 3)]
    groups = [(1, "group", room) for room in (7, 8)]
    pressure = (1, "private", 4)
    scopes = private + groups + [pressure]
    active = {scope: {} for scope in private}
    permitted = {(kind, actor): True for kind in ("private", "group") for actor in (2, 3, 4)}
    evidence = set()
    history = set()
    visits = set()

    def snapshot(db):
        return db.execute("SELECT * FROM social_memories_v3 ORDER BY rowid").fetchall()

    def check(db, now, step):
        assert db.execute("PRAGMA user_version").fetchone() == (3,)
        rows = db.execute("""SELECT bot,kind,owner,speaker,tier,fact_key,text,expires,status
                             FROM social_memories_v3""").fetchall()
        counts = {}
        visible = {s: set() for s in scopes}
        secrets = set()
        found = {s: {} for s in private}
        for bot, kind, owner, speaker, tier, key, text, expires, status in rows:
            scope = (bot, kind, owner)
            if tier == "public":
                assert scope == (1, "public", 0) and speaker == 0 and text == "games"
                assert any(text in source for source in evidence)
                continue
            assert (scope, speaker, text) in history, (seed, step, key)
            assert permitted[kind, speaker]
            if expires is not None and expires <= now:
                continue
            bucket = (scope, speaker, expires is None)
            counts[bucket] = counts.get(bucket, 0) + 1
            assert counts[bucket] <= (32 if expires is None else 24)
            if status in {"closed", "cancelled", "superseded"}:
                continue
            if scope in private and key in {"birthday", "preference:coffee", "commitment:self:exam"}:
                assert key not in found[scope]
                found[scope][key] = (text, tier)
            if tier == "secret":
                secrets.add(text)
            else:
                visible[scope].add(text)
        assert found == active, (seed, step, found, active)
        if step == 63:
            assert counts[pressure, 4, True] == 32 and counts[pressure, 4, False] == 24
        for scope in scopes:
            group = scope[2] if scope[1] == "group" else None
            event = HostEvent(1, 2 if group else scope[2], group, True, "Remember games?")
            rich = store.recall_rich(scope, now)
            actual = {r["text"] for r in rich if r["tier"] not in ("public", "secret")}
            assert actual == visible[scope], (seed, step, scope)
            assert all(r["expires"] is None or r["expires"] > now for r in rich)
            assert all(r["status"] in {"active", "corrected"} for r in rich)
            hints = scoped_hints(rich, event, now=now)
            details = {h["detail"] for h in hints if "detail" in h}
            assert len(hints) <= 3 and details <= visible[scope]
            assert not details.intersection(secrets)
            assert all(not actual.intersection(other) for k, other in visible.items() if scope != k)
            if group:
                assert all(r["tier"] in {"group_only", "public"} for r in rich)
            elif scope in private:
                assert {r["fact_key"]: (r["text"], r["tier"]) for r in rich
                        if r["tier"] != "public"} == active[scope]

    async def run():
        now = DAY
        with closing(store.episodes.connect()) as db:
            for step in range(256):
                now += rng.choice((1, 2, 59, 60))
                actor = rng.choice((2, 3))
                scope = private[actor - 2]
                marker = ("orchard", "summit")[actor - 2]
                op = rng.choice(("change", "cancel", "move", "birthday", "secret", "report",
                                 "joke", "group", "toggle", "jump", "pressure", "forget"))
                if step < 64:
                    op = "pressure"
                visits.add(op)
                expected = None
                if op == "pressure":
                    scope, actor = pressure, 4
                    if (step % 2 == 0 or step in (61, 63)) and step < 64:
                        msg = f"I really like sample {step}"
                        expected = "capacity" if step >= 62 else None
                    else:
                        msg = f"I inspected the sample at step {step}"
                elif op == "jump":
                    now += rng.choice((7, 14, 70)) * DAY
                    store.prune(now)
                elif op in {"toggle", "forget"}:
                    if rng.randrange(2):
                        scope = rng.choice(groups)
                    if op == "forget":
                        store.forget(scope, actor)
                    else:
                        key = scope[1], actor
                        permitted[key] = not permitted[key]
                        store.set_learning(scope, actor, permitted[key])
                    if scope in private:
                        active[scope].clear()
                elif op == "group":
                    scope = rng.choice(groups)
                    msg = f"Today we played games in room {scope[2]} with {marker} at step {step}"
                elif op in ("joke", "report"):
                    msg = rng.choice(("My exam is cancelled, jk", "They said my exam is cancelled"))
                else:
                    days = ("Friday", "Monday", "Thursday")
                    msg, key = {
                        "birthday": (f"My birthday is May {rng.randint(1, 28)} in {marker}", "birthday"),
                        "secret": (f"Between us, my birthday is July {rng.randint(1, 28)} in {marker}", "birthday"),
                        "change": (f"I {rng.choice(('like', 'dislike'))} coffee, {marker}", "preference:coffee"),
                        "move": (f"My exam moved to {rng.choice(days)} at {marker}", "commitment:self:exam"),
                        "cancel": (f"My exam at {marker} was cancelled", "commitment:self:exam"),
                    }[op]
                    if permitted["private", actor]:
                        if op == "cancel":
                            active[scope].pop(key, None)
                        elif op == "secret":
                            active[scope][key] = (msg.split(", ")[1], "secret")
                        else:
                            active[scope][key] = (msg, "private_only")
                if op not in {"jump", "toggle", "forget"}:
                    before = snapshot(db)
                    result = await save(store, msg, now, scope, actor)
                    if not permitted[scope[1], actor] or op in {"joke", "report"}:
                        assert snapshot(db) == before
                    else:
                        assert result == expected, (seed, step, op, result)
                    evidence.add(msg)
                    for row in db.execute("SELECT text FROM social_memories_v3 WHERE updated=? AND tier<>'public'",
                                          (now,)):
                        assert row[0] in msg, (seed, step)
                        history.add((scope, actor, row[0]))
                check(db, now, step)
        assert len(visits) == 12

    asyncio.run(run())


def test_mixed_scope_rows_same_group_different_speakers_and_late_review(store):
    async def run():
        room, elsewhere = (1, "group", 7), (1, "group", 8)
        for scope, actor, text in (
            (room, 2, "Today I really like cats"),
            (room, 3, "Today I love cats"),
            (elsewhere, 2, "Today I prefer cats"),
        ):
            assert await save(store, text, 100, scope, actor) is None
        assert await save(store, "Today I dislike cats", 110, room) is None
        await save(store, "Today I like cats, jk", 115, room)
        assert await save(store, "I love cats", 120) is None
        assert await save(store, "I love cats too", 120, (1, "private", 3), 3) is None
        mixed = [r for s in (room, elsewhere, PRIVATE, (1, "private", 3))
                 for r in store.recall_rich(s, 121)]

        def details(actor, group):
            event = HostEvent(1, actor, group, True, "Remember cats?")
            return {r["detail"] for r in scoped_hints(mixed, event, now=121) if "detail" in r}

        assert details(2, 7) == {"Today I dislike cats", "Today I love cats"}
        assert details(3, 8) == {"Today I prefer cats"}
        assert details(2, None) == {"I love cats"}
        assert details(3, None) == {"I love cats too"}
        assert await save(store, "My exam was cancelled", 130) is None
        assert await save(store, "My exam is tomorrow", 125) == "ungrounded"
        assert not any("exam" in r[1] for r in store.recall(PRIVATE, 131))

    asyncio.run(run())


def test_capacity_correction_and_mention_reset(store):
    async def run():
        await save(store, "I like coffee", 10)
        for i in range(31):
            await save(store, f"I really like item {i}", 11 + i)
        assert await save(store, "I prefer music", 45) == "capacity"
        assert await save(store, "I switched to tea", 46) is None
        assert len(store.recall_rich(PRIVATE, 47)) == 32
        store.mark_mentioned(PRIVATE, ["preference:tea"], 47)
        event = HostEvent(1, 2, None, True, "tea")
        assert not scoped_hints(store.recall_rich(PRIVATE, 48), event, now=48)
        assert await save(store, "I no longer like tea", 49) is None
        assert scoped_hints(store.recall_rich(PRIVATE, 50), event, now=50) == [
            {"scope": "private_only", "detail": "I no longer like tea"}]
        assert not any("coffee" in r[1] for r in store.recall(PRIVATE, 50))

    asyncio.run(run())


def test_preexisting_opposite_facts_are_resolved_before_ranking_or_cooldown(store):
    # Emulate legacy keys with no new user turn or migration.
    for i, text in enumerate(("I really love coffee", "I dislike coffee")):
        store.remember(PRIVATE, 2, "private_only", f"old:{i}", text, "", 50 + i, None)
    rows = store.recall_rich(PRIVATE, 100)
    assert len(rows) == 2
    event = HostEvent(1, 2, None, True, "Remember coffee?")
    assert scoped_hints(reversed(rows), event, now=100) == [
        {"scope": "private_only", "detail": "I dislike coffee"}]
    store.mark_mentioned(PRIVATE, ["old:1"], 100)
    assert scoped_hints(store.recall_rich(PRIVATE, 101), event, now=101) == []
    # Never resurrect a prior visible statement through a more recent secret.
    store.remember(PRIVATE, 2, "secret", "old:2", "I prefer coffee", "", 102, None)
    assert scoped_hints(store.recall_rich(PRIVATE, 110 + DAY), event, now=110 + DAY) == []
