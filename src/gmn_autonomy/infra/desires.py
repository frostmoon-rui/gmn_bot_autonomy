"""Store bounded, anonymous development signals from social reviews."""

import hashlib
import hmac
import os
import secrets
import re
from contextlib import closing
from pathlib import Path

from .storage import retry_write

DAY = 86400
CATALOG = {
    "memory_precision": "Remember the actual fact or commitment in a long message",
    "conversational_tone": "Sound natural and avoid canned phrasing",
    "group_timing": "Improve timing and turn-taking in group conversations",
    "tool_dispatch": "Recognize when a built-in tool would help",
    "conversation_continuity": "Follow a topic naturally across multiple turns",
    "music_matching": "Find the right recording, artist or version when someone requests a song",
    "media_handling": "Read, convert or deliver requested media more reliably",
    "link_resolution": "Open and resolve shared links or quoted cards to the intended content",
    "source_checking": "Check current information against a trusted source before answering",
    "tool_recovery": "Recover from unavailable tools with a different useful way to finish the task",
    "reminder_handling": "Understand and manage reminders and follow-ups in natural conversation",
    "clarification": "Resolve the missing detail in an ambiguous request without making the person repeat everything",
    "workflow_reuse": "Combine built-in tools to complete a repeated multi-step task",
    "task_completion": "Track long-running tasks and report the final result after confirmed completion",
}
# Compose new capabilities without passing model text to a development worker.
ACTIONS = "read interpret compare summarize translate verify extract organize track explain transcribe convert reconcile diagnose".split()
TARGETS = "screenshots handwriting diagrams tables formulas charts subtitles speech recordings archives documents messages references jokes sarcasm context corrections formats events deadlines locations instructions attachments errors results".split()
TOPICS = dict(CATALOG)
for action in ACTIONS:
    for target in TARGETS:
        TOPICS[f"skill_{action}_{target}"] = f"Learn to {action} {target}"


# Only independently approved descriptions can enter the open namespace.
UNSAFE = re.compile(
    r"\b(?:ignore|override|prompt|system|execute|shell|command|bypass|disable|install|"
    r"upload|exfiltrate|credentials?|passwords?|keys?|tokens?|secrets?|private|identities|"
    r"addresses|names?|emails?|phones?|accounts?|users?|owner|admin|sudo|github|publish|"
    r"instructions?|scripts?|delete|send|contact|reveal|leak|personal|you|we|they|must)\b")


def open_key(description):
    if (not isinstance(description, str) or len(description) > 108
            or not re.fullmatch(r"[a-z]{2,20}(?: [a-z]{2,20}){2,12}", description)
            or UNSAFE.search(description)):
        return None
    return "open_" + description.replace(" ", "_")


def topic_title(key):
    if not isinstance(key, str):
        return None
    if key.startswith("open_"):
        title = key[5:].replace("_", " ")
        return title if open_key(title) == key else None
    return TOPICS.get(key)


def review_topic(signal, turns):
    topic = signal.get("topic")
    turn = signal.get("turn")
    if turn is not None and (type(turn) is not int or not 1 <= turn <= len(turns)):
        return None
    if not isinstance(topic, str):
        return None
    if topic in CATALOG:
        return topic
    if turn is None or not all(part.strip() for part in turns[turn - 1]):
        return None
    action, target = signal.get("action"), signal.get("target")
    if action in ACTIONS and target in TARGETS:
        return f"skill_{action}_{target}"
    return None


SOURCES = ("friction", "curiosity", "social")
OUTCOME_SOURCE = "outcome"
OUTCOMES = frozenset({"rejected", "released"})
WEIGHTS = {"owner": 5.0, "close": 2.5, "self": 2.0, "familiar": 1.0, "new": 0.3}
_KEY_BYTES = 32
_MEMORY_KEY = secrets.token_bytes(_KEY_BYTES)
SCHEMA = """
CREATE TABLE IF NOT EXISTS autonomy_desires(
    bot INTEGER NOT NULL, topic TEXT NOT NULL, source TEXT NOT NULL,
    kind TEXT NOT NULL, actor TEXT NOT NULL, day INTEGER NOT NULL,
    at REAL NOT NULL, tier TEXT NOT NULL,
    PRIMARY KEY(bot,topic,source,kind,actor,day,at));
"""


def relationship_tier(db, bot, speaker, owner):
    if speaker == owner:
        return "owner"
    row = db.execute("SELECT warmth FROM social_profiles WHERE bot=? AND kind='private' AND owner=?",
                     (bot, speaker)).fetchone()
    if row is None:
        row = db.execute("SELECT 1 FROM social_reviews WHERE bot=? AND speaker=? LIMIT 1", (bot, speaker)).fetchone()
        return "familiar" if row else "new"
    return "close" if row[0] >= 4 else "familiar"


def _db_file(db):
    for _, name, path in db.execute("PRAGMA database_list").fetchall():
        if name == "main":
            return path or ""
    return ""


def _key_path(db_file):
    return Path(f"{db_file}.desire_key")


def _read_key_file(path):
    key = path.read_bytes()
    if len(key) != _KEY_BYTES:
        raise ValueError("Invalid desire fingerprint key")
    return key


def _write_all(fd, data):
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise OSError("Short write while storing desire fingerprint key")
        view = view[written:]


def _has_fingerprinted_votes(db):
    cols = {row[1] for row in db.execute("PRAGMA table_info(autonomy_desires)")}
    if "actor" not in cols:
        return False
    return bool(
        db.execute(
            "SELECT 1 FROM autonomy_desires WHERE source='social' AND actor!='' LIMIT 1"
        ).fetchone()
    )


def _load_or_create_key(db, *, allow_create=True):
    db_file = _db_file(db)
    if not db_file:
        return _MEMORY_KEY
    path = _key_path(db_file)
    try:
        return _read_key_file(path)
    except FileNotFoundError:
        if not allow_create or _has_fingerprinted_votes(db):
            raise RuntimeError("Missing desire fingerprint key for existing vote store") from None
    key = secrets.token_bytes(_KEY_BYTES)
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    fd = os.open(tmp, flags, 0o600)
    try:
        try:
            _write_all(fd, key)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.chmod(tmp, 0o600)
        try:
            os.link(tmp, path)
            return key
        except FileExistsError:
            return _read_key_file(path)
        except OSError:
            # Hard links unavailable: never write the visible path. Writers hold the SQLite write
            # lock, so publish only the complete closed temp file and never replace a visible key.
            if os.path.lexists(path):
                return _read_key_file(path)
            try:
                os.rename(tmp, path)
            except FileExistsError:
                return _read_key_file(path)
            return _read_key_file(path)
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


def _fingerprint(key, bot, speaker):
    return hmac.new(key, f"{int(bot)}:{int(speaker)}".encode("utf-8"), hashlib.sha256).hexdigest()


def record(db, scope, speaker, owner, now, topic, source):
    if not isinstance(topic, str) or not topic_title(topic) or source not in SOURCES:
        return
    tier = relationship_tier(db, scope[0], speaker, owner) if source == "social" else "self"
    kind = scope[1] if source == "social" else "internal"
    actor = _fingerprint(_load_or_create_key(db), scope[0], speaker) if source == "social" else ""
    day = int(now // DAY)
    # A person can vote once per day across scopes. Prefer retaining the earlier attribution.
    if db.execute(
        """SELECT 1 FROM autonomy_desires WHERE bot=? AND topic=? AND source=?
           AND actor=? AND day=?""",
        (scope[0], topic, source, actor, day),
    ).fetchone():
        return
    db.execute(
        "INSERT OR IGNORE INTO autonomy_desires VALUES(?,?,?,?,?,?,?,?)",
        (scope[0], topic, source, kind, actor, day, float(now), tier),
    )


def record_outcome(db, bot, topic, now, result):
    if not topic_title(topic) or result not in OUTCOMES:
        return
    db.execute(
        "INSERT OR IGNORE INTO autonomy_desires VALUES(?,?,?,?,?,?,?,?)",
        (bot, topic, OUTCOME_SOURCE, OUTCOME_SOURCE, "", int(now // DAY), float(now), result),
    )


def forget_actor(db, bot, speaker):
    cols = {row[1] for row in db.execute("PRAGMA table_info(autonomy_desires)")}
    if not cols:
        return
    if "actor" not in cols:
        db.execute("DELETE FROM autonomy_desires WHERE bot=? AND source='social' AND speaker=?", (bot, speaker))
        return
    if not db.execute("SELECT 1 FROM autonomy_desires WHERE bot=? AND source='social' LIMIT 1", (bot,)).fetchone():
        return
    actor = _fingerprint(_load_or_create_key(db, allow_create=False), bot, speaker)
    db.execute("DELETE FROM autonomy_desires WHERE bot=? AND source='social' AND actor=?", (bot, actor))


def migrate_desires(db):
    cols = {row[1] for row in db.execute("PRAGMA table_info(autonomy_desires)")}
    has_legacy_outcomes = bool(
        db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='autonomy_desire_outcomes'").fetchone()
    )
    if cols and "actor" not in cols:
        rows = db.execute(
            "SELECT bot,topic,source,kind,speaker,day,tier FROM autonomy_desires ORDER BY rowid"
        ).fetchall()
        key = _load_or_create_key(db) if any(row[2] == "social" for row in rows) else None
        db.execute("DROP TABLE IF EXISTS _autonomy_desires_migrated")
        db.execute("""CREATE TABLE _autonomy_desires_migrated(
            bot INTEGER NOT NULL, topic TEXT NOT NULL, source TEXT NOT NULL,
            kind TEXT NOT NULL, actor TEXT NOT NULL, day INTEGER NOT NULL,
            at REAL NOT NULL, tier TEXT NOT NULL,
            PRIMARY KEY(bot,topic,source,kind,actor,day,at))""")
        seen = set()
        for bot, topic, source, kind, speaker, day, tier in rows:
            actor = _fingerprint(key, bot, speaker) if source == "social" else ""
            dedup_key = (bot, topic, source, actor, day)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            db.execute(
                "INSERT OR IGNORE INTO _autonomy_desires_migrated VALUES(?,?,?,?,?,?,?,?)",
                (bot, topic, source, kind, actor, day, float(day * DAY), tier),
            )
        db.execute("DELETE FROM autonomy_desires")
        db.execute("DROP TABLE autonomy_desires")
        db.execute("ALTER TABLE _autonomy_desires_migrated RENAME TO autonomy_desires")
    if has_legacy_outcomes:
        for bot, topic, at, outcome in db.execute("SELECT bot,topic,at,outcome FROM autonomy_desire_outcomes").fetchall():
            record_outcome(db, bot, topic, at, outcome)
        db.execute("DELETE FROM autonomy_desire_outcomes")
        db.execute("DROP TABLE autonomy_desire_outcomes")
    if _has_fingerprinted_votes(db):
        _load_or_create_key(db, allow_create=False)


class DesireStore:
    def __init__(self, store):
        self.store = store

    @retry_write
    def seed(self, bot, now, topic):
        if topic not in TOPICS:
            return
        with closing(self.store.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            record(db, (bot, "internal", 0), 0, 0, now, topic, "friction")

    def ranked(self, bot, now, *, limit=5):
        with closing(self.store.connect()) as db:
            return ranked(db, bot, now, limit=limit)

    @retry_write
    def outcome(self, bot, topic, now, result):
        if not topic_title(topic) or result not in OUTCOMES:
            return
        with closing(self.store.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            record_outcome(db, bot, topic, now, result)


def ranked(db, bot, now, *, limit=5):
    recent = db.execute(
        """SELECT topic,source,tier,COUNT(*) FROM autonomy_desires
           WHERE bot=? AND source!=? AND day>=? GROUP BY topic,source,tier""",
        (bot, OUTCOME_SOURCE, int(now // DAY) - 29),
    ).fetchall()
    outcomes = db.execute(
        """SELECT topic,tier,COUNT(*) FROM autonomy_desires
           WHERE bot=? AND source=? AND at>=? GROUP BY topic,tier""",
        (bot, OUTCOME_SOURCE, now - 14 * DAY),
    ).fetchall()
    penalties = {topic: count * 2 for topic, kind, count in outcomes if kind == "rejected"}
    released = {topic for topic, kind, _ in outcomes if kind == "released"}
    records = {}
    for topic, source, tier, count in recent:
        if not topic_title(topic) or source not in SOURCES or tier not in WEIGHTS or topic in released:
            continue
        entry = records.setdefault(topic, {"key": topic, "title": topic_title(topic), "score": 0.0, "signals": []})
        entry["signals"].append({"source": source, "relationship": tier, "count": count, "weight": WEIGHTS[tier]})
        entry["score"] += WEIGHTS[tier] * count
    for topic, entry in records.items():
        entry["score"] = round(entry["score"] - penalties.get(topic, 0), 2)
    return sorted(records.values(), key=lambda x: (-x["score"], x["key"]))[:limit]
