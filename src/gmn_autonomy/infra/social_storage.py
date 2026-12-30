"""Versioned social budgets, review evidence, expression feedback and anonymous telemetry."""
from contextlib import closing

from .desires import (
    SCHEMA as DESIRE_SCHEMA,
    DesireStore,
    migrate_desires,
    prune_desires,
    record,
)
from .memory_v3 import SCHEMA as V3_SCHEMA, MemoryStore, migrate_memory_v3
from .storage import retry_write
from .telemetry import TELEMETRY_SCHEMA, TelemetryStore, prune_telemetry

DAY = 86400
SCHEMA = """
CREATE TABLE IF NOT EXISTS social_budget(
    bot INTEGER NOT NULL, kind TEXT NOT NULL, owner INTEGER NOT NULL, day INTEGER NOT NULL,
    used INTEGER NOT NULL, last REAL NOT NULL, PRIMARY KEY(bot,kind,owner));
CREATE TABLE IF NOT EXISTS social_profiles(
    bot INTEGER NOT NULL, kind TEXT NOT NULL, owner INTEGER NOT NULL, updated REAL NOT NULL,
    warmth INTEGER NOT NULL, style TEXT NOT NULL, room TEXT NOT NULL,
    PRIMARY KEY(bot,kind,owner));
CREATE TABLE IF NOT EXISTS social_reviews(
    id INTEGER PRIMARY KEY, bot INTEGER NOT NULL, kind TEXT NOT NULL, owner INTEGER NOT NULL,
    at REAL NOT NULL, turns INTEGER NOT NULL, ai_tone INTEGER NOT NULL,
    engagement TEXT NOT NULL, mood_shift TEXT NOT NULL, speaker INTEGER);
CREATE INDEX IF NOT EXISTS social_reviews_owner ON social_reviews(bot,kind,owner,at DESC);
CREATE TABLE IF NOT EXISTS social_expression_feedback(
    id INTEGER PRIMARY KEY,
    bot INTEGER NOT NULL,
    kind TEXT NOT NULL,
    owner INTEGER NOT NULL,
    speaker INTEGER NOT NULL DEFAULT 0,
    signal TEXT NOT NULL,
    at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS social_expr_fb_scope ON social_expression_feedback(bot,kind,owner,at DESC);
"""
PROFILE = {"warmth": 0, "style": "balanced", "room": "normal"}


class SocialStore:
    def __init__(self, store):
        self.store = store
        self.desires = DesireStore(store)
        self.telemetry = TelemetryStore(store)
        with closing(store.connect()) as db:
            prev_secure = None
            has_legacy_outcomes = bool(
                db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='autonomy_desire_outcomes'").fetchone()
            )
            prop_table_existed = bool(
                db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='autonomy_desire_proposals'").fetchone()
            )
            desire_cols = {row[1] for row in db.execute("PRAGMA table_info(autonomy_desires)")}
            if has_legacy_outcomes or (desire_cols and "actor" not in desire_cols):
                prev_secure = db.execute("PRAGMA secure_delete").fetchone()[0]
                db.execute("PRAGMA secure_delete=ON")
            try:
                with db:
                    db.executescript("BEGIN IMMEDIATE;\n" + SCHEMA + V3_SCHEMA + DESIRE_SCHEMA + TELEMETRY_SCHEMA)
                    if db.execute("PRAGMA user_version").fetchone()[0] > 3:
                        raise ValueError("Unsupported autonomy storage schema")
                    if "speaker" not in {row[1] for row in db.execute("PRAGMA table_info(social_reviews)")}:
                        db.execute("ALTER TABLE social_reviews ADD COLUMN speaker INTEGER")
                    if "positive_reply" not in {row[1] for row in db.execute("PRAGMA table_info(social_outreach_v3)")}:
                        db.execute("ALTER TABLE social_outreach_v3 ADD COLUMN positive_reply INTEGER NOT NULL DEFAULT 0")
                    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='social_episodes'").fetchone():
                        db.execute("""INSERT OR IGNORE INTO social_memories_v3
                            (bot,kind,owner,speaker,tier,fact_key,text,topic,updated,expires)
                            SELECT bot,'private',actor,actor,'private_only','legacy:' || rowid,summary,'',created,created+(7+7*weight)*?
                            FROM social_episodes""", (DAY,))
                        db.execute("DROP TABLE social_episodes")
                    migrate_memory_v3(db)
                    migrate_desires(db, backfill_legacy_proposals=not prop_table_existed)
                    db.execute("PRAGMA user_version=3")
            finally:
                if prev_secure is not None:
                    db.execute(f"PRAGMA secure_delete={int(prev_secure)}")

    def read(self, scope):
        with closing(self.store.connect()) as db:
            row = db.execute(
                "SELECT warmth,style,room FROM social_profiles WHERE bot=? AND kind=? AND owner=?", scope
            ).fetchone()
        return dict(zip(PROFILE, row)) if row else PROFILE.copy()

    @staticmethod
    def _usage(db, scope, day):
        row = db.execute("SELECT day,used,last FROM social_budget WHERE bot=? AND kind=? AND owner=?",
                         scope).fetchone()
        return (row[1] if row[0] == day else 0, row[2]) if row else (0, float("-inf"))

    def peek(self, scope, day, now, limit, interval):
        with closing(self.store.connect()) as db:
            used, last = self._usage(db, scope, day)
            return used < limit and now - last >= interval

    @retry_write
    def consume(self, scope, day, now):
        with closing(self.store.connect()) as db, db:
            db.execute("""INSERT INTO social_budget VALUES(?,?,?,?,?,?)
                ON CONFLICT(bot,kind,owner) DO UPDATE SET
                used=CASE WHEN social_budget.day=excluded.day THEN social_budget.used+1 ELSE 1 END,
                day=excluded.day,last=excluded.last
                WHERE social_budget.day<=excluded.day""", (*scope, day, 1, now))

    @retry_write
    def record_expression_feedback(self, scope, now, signals, *, speaker=0):
        if not signals:
            return
        with closing(self.store.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if speaker and not MemoryStore(self.store)._allowed(db, scope, speaker):
                return
            for sig in signals:
                if isinstance(sig, str) and sig:
                    db.execute(
                        "INSERT INTO social_expression_feedback(bot,kind,owner,speaker,signal,at) VALUES(?,?,?,?,?,?)",
                        (*scope, int(speaker or 0), sig[:32], float(now)),
                    )
            db.execute(
                """DELETE FROM social_expression_feedback WHERE bot=? AND kind=? AND owner=? AND id NOT IN (
                   SELECT id FROM social_expression_feedback WHERE bot=? AND kind=? AND owner=?
                   ORDER BY at DESC, id DESC LIMIT 60)""",
                (*scope, *scope),
            )

    def expression_feedback_counts(self, scope, now, *, window_days=30):
        cutoff = float(now) - window_days * DAY
        with closing(self.store.connect()) as db:
            exists = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='social_expression_feedback'"
            ).fetchone()
            if not exists:
                return {}
            rows = db.execute(
                """SELECT signal, COUNT(*) FROM social_expression_feedback
                   WHERE bot=? AND kind=? AND owner=? AND at>=? GROUP BY signal""",
                (*scope, cutoff),
            ).fetchall()
        return {sig: int(cnt) for sig, cnt in rows}

    @retry_write
    def save_review(self, scope, now, delta, style, room, evidence, *,
                    speaker=None, desire=None, owner=0, desire_meta=None, feedback_signals=()):
        with closing(self.store.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if speaker is not None and not MemoryStore(self.store)._allowed(db, scope, speaker):
                return None
            desire_result = None
            if desire is not None and speaker is not None:
                desire_result = record(db, scope, speaker, owner, now, *desire, metadata=desire_meta)
            row = db.execute("SELECT warmth,style,room FROM social_profiles WHERE bot=? AND kind=? AND owner=?",
                             scope).fetchone()
            warmth, previous_style, previous_room = row or tuple(PROFILE.values())
            db.execute("""INSERT INTO social_profiles VALUES(?,?,?,?,?,?,?)
                       ON CONFLICT(bot,kind,owner) DO UPDATE SET updated=excluded.updated,warmth=excluded.warmth,
                       style=excluded.style,room=excluded.room""",
                       (*scope, now, max(0, min(8, warmth + delta)), style or previous_style, room or previous_room))
            db.execute("""INSERT INTO social_reviews(bot,kind,owner,at,turns,ai_tone,engagement,mood_shift,speaker)
                       VALUES(?,?,?,?,?,?,?,?,?)""", (*scope, now, *evidence, speaker))
            db.execute("""DELETE FROM social_reviews WHERE bot=? AND kind=? AND owner=? AND id NOT IN (
                       SELECT id FROM social_reviews WHERE bot=? AND kind=? AND owner=?
                       ORDER BY at DESC,id DESC LIMIT 20)""", (*scope, *scope))
            for sig in feedback_signals or ():
                if isinstance(sig, str) and sig:
                    db.execute(
                        "INSERT INTO social_expression_feedback(bot,kind,owner,speaker,signal,at) VALUES(?,?,?,?,?,?)",
                        (*scope, int(speaker or 0), sig[:32], float(now)),
                    )
            if feedback_signals:
                db.execute(
                    """DELETE FROM social_expression_feedback WHERE bot=? AND kind=? AND owner=? AND id NOT IN (
                       SELECT id FROM social_expression_feedback WHERE bot=? AND kind=? AND owner=?
                       ORDER BY at DESC, id DESC LIMIT 60)""",
                    (*scope, *scope),
                )
            return desire_result

    @retry_write
    def prune(self, now):
        with closing(self.store.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            prune_desires(db, now)
            prune_telemetry(db, now)
            db.execute("DELETE FROM social_budget WHERE last<?", (now - 7 * DAY,))
            db.execute("DELETE FROM social_profiles WHERE updated<?", (now - 45 * DAY,))
            db.execute("DELETE FROM social_reviews WHERE at<?", (now - 30 * DAY,))
            db.execute("DELETE FROM social_expression_feedback WHERE at<?", (now - 30 * DAY,))
            return 0
