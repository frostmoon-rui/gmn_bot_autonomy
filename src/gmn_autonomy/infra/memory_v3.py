"""Scoped memories, typed fact lifecycle, mention throttling and consented social outreach."""
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from ..core.memory_parser import identity_keys, replaces
from .desires import forget_actor
from .storage import retry_write

DAY = 86400
BEIJING = timezone(timedelta(hours=8))
OUTCOME_TABLE_SQL = """CREATE TABLE IF NOT EXISTS social_outreach_outcomes(
 bot INTEGER NOT NULL, day TEXT NOT NULL, event TEXT NOT NULL,
 kind TEXT NOT NULL, owner INTEGER NOT NULL, at REAL NOT NULL)"""
OUTCOME_INDEX_SQL = "CREATE INDEX IF NOT EXISTS v3_outcome_day ON social_outreach_outcomes(bot,day,event)"
OUTCOME_SCHEMA = OUTCOME_TABLE_SQL + ";\n" + OUTCOME_INDEX_SQL + ";\n"


def _ensure_outcomes(db):
    db.execute(OUTCOME_TABLE_SQL)
    db.execute(OUTCOME_INDEX_SQL)


SCHEMA = """
CREATE TABLE IF NOT EXISTS social_review_handoff(
 bot INTEGER NOT NULL, kind TEXT NOT NULL, owner INTEGER NOT NULL, speaker INTEGER NOT NULL,
 ready INTEGER NOT NULL, at REAL NOT NULL, payload BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS social_memories_v3(
 bot INTEGER NOT NULL, kind TEXT NOT NULL, owner INTEGER NOT NULL, speaker INTEGER NOT NULL,
 tier TEXT NOT NULL, fact_key TEXT NOT NULL, text TEXT NOT NULL, topic TEXT NOT NULL,
 updated REAL NOT NULL, expires REAL,
 memory_type TEXT NOT NULL DEFAULT 'episode',
 subject_role TEXT NOT NULL DEFAULT 'self',
 event_time TEXT NOT NULL DEFAULT '',
 status TEXT NOT NULL DEFAULT 'active',
 confidence TEXT NOT NULL DEFAULT 'confirmed',
 last_mentioned REAL NOT NULL DEFAULT 0,
 mention_count INTEGER NOT NULL DEFAULT 0,
 PRIMARY KEY(bot,kind,owner,speaker,tier,fact_key));
CREATE INDEX IF NOT EXISTS v3_memory_scope ON social_memories_v3(bot,kind,owner,updated DESC);
CREATE TABLE IF NOT EXISTS social_permissions_v3(
 bot INTEGER NOT NULL, kind TEXT NOT NULL, owner INTEGER NOT NULL, speaker INTEGER NOT NULL,
 enabled INTEGER NOT NULL, PRIMARY KEY(bot,kind,owner,speaker));
CREATE TABLE IF NOT EXISTS social_outreach_v3(
 bot INTEGER NOT NULL, kind TEXT NOT NULL, owner INTEGER NOT NULL, consent INTEGER NOT NULL DEFAULT 0,
 last_in REAL NOT NULL DEFAULT 0, due REAL, topic TEXT NOT NULL DEFAULT '',
 sent REAL NOT NULL DEFAULT 0, awaiting INTEGER NOT NULL DEFAULT 0,
 PRIMARY KEY(bot,kind,owner));
CREATE TABLE IF NOT EXISTS social_outreach_budget_v3(
 bot INTEGER NOT NULL, day INTEGER NOT NULL, used INTEGER NOT NULL, sent REAL NOT NULL,
 PRIMARY KEY(bot,day));
CREATE TABLE IF NOT EXISTS social_pending_delivery(
 bot INTEGER PRIMARY KEY, token TEXT NOT NULL, expires REAL NOT NULL,
 kind TEXT NOT NULL, owner INTEGER NOT NULL, due REAL, topic TEXT);
""" + OUTCOME_SCHEMA

TOPICS = frozenset({"astronomy", "cats", "music", "games", "books", "cooking", "plants", "weather",
                    "tech", "travel", "food", "movies", "study", "photography"})
TYPES = frozenset({"exam", "interview", "presentation", "performance", "wellbeing"})
MEMORY_EXTRA_COLS = (
    ("memory_type", "TEXT NOT NULL DEFAULT 'episode'"),
    ("subject_role", "TEXT NOT NULL DEFAULT 'self'"),
    ("event_time", "TEXT NOT NULL DEFAULT ''"),
    ("status", "TEXT NOT NULL DEFAULT 'active'"),
    ("confidence", "TEXT NOT NULL DEFAULT 'confirmed'"),
    ("last_mentioned", "REAL NOT NULL DEFAULT 0"),
    ("mention_count", "INTEGER NOT NULL DEFAULT 0"),
)


def migrate_memory_v3(db):
    """Idempotently add v0.4.0 typed-memory columns while keeping PRAGMA user_version=3."""
    existing = {row[1] for row in db.execute("PRAGMA table_info(social_memories_v3)")}
    if not existing:
        return
    for col, definition in MEMORY_EXTRA_COLS:
        if col not in existing:
            db.execute(f"ALTER TABLE social_memories_v3 ADD COLUMN {col} {definition}")


@dataclass(frozen=True, slots=True)
class Outreach:
    account: int
    kind: str
    target: int
    reason: str
    topic: str


class _ScopedRow(dict):
    """Retain the SQL boundary in memory without adding IDs to the payload."""
    __slots__ = ("origin",)


class MemoryStore:
    def __init__(self, episodes):
        self.episodes = episodes

    @staticmethod
    def _permission_scope(scope):
        return (scope[0], "group", 0) if scope[1] == "group" else scope

    def allowed(self, scope, speaker):
        with closing(self.episodes.connect()) as db:
            return self._allowed(db, scope, speaker)

    def _allowed(self, db, scope, speaker):
        row = db.execute(
            "SELECT enabled FROM social_permissions_v3 WHERE bot=? AND kind=? AND owner=? AND speaker=?",
            (*self._permission_scope(scope), speaker),
        ).fetchone()
        return not row or bool(row[0])

    @retry_write
    def set_learning(self, scope, speaker, enabled):
        with closing(self.episodes.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "INSERT OR REPLACE INTO social_permissions_v3 VALUES(?,?,?,?,?)",
                (*self._permission_scope(scope), speaker, int(enabled)),
            )
            if not enabled:
                self._delete(db, scope, speaker, stop_outreach=True)

    @retry_write
    def forget(self, scope, speaker):
        with closing(self.episodes.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self._delete(db, scope, speaker)

    @staticmethod
    def _delete(db, scope, speaker, *, stop_outreach=False):
        bot, kind, owner = scope
        db.execute("DELETE FROM social_review_handoff WHERE bot=? AND kind=? AND speaker=?",
                   (bot, kind, speaker))
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='autonomy_desires'").fetchone():
            forget_actor(db, bot, speaker)
        has_expr_fb = bool(
            db.execute("SELECT 1 FROM sqlite_master WHERE name='social_expression_feedback'").fetchone()
        )
        has_outcomes = bool(
            db.execute("SELECT 1 FROM sqlite_master WHERE name='social_outreach_outcomes'").fetchone()
        )
        if kind == "group":
            db.execute("DELETE FROM social_memories_v3 WHERE bot=? AND kind='group' AND speaker=?", (bot, speaker))
            db.execute(
                """DELETE FROM social_profiles WHERE bot=? AND kind='group' AND owner IN
                   (SELECT owner FROM social_reviews WHERE bot=? AND kind='group' AND speaker=?)""",
                (bot, bot, speaker),
            )
            db.execute("DELETE FROM social_reviews WHERE bot=? AND kind='group' AND speaker=?", (bot, speaker))
            if has_expr_fb:
                db.execute(
                    "DELETE FROM social_expression_feedback WHERE bot=? AND kind='group' AND speaker=?",
                    (bot, speaker),
                )
        else:
            db.execute(
                "DELETE FROM social_memories_v3 WHERE bot=? AND kind=? AND owner=? AND speaker=?",
                (*scope, speaker),
            )
            db.execute("DELETE FROM memories WHERE bot=? AND actor=?", (bot, speaker))
            db.execute("DELETE FROM social_profiles WHERE bot=? AND kind=? AND owner=?", scope)
            db.execute("DELETE FROM social_reviews WHERE bot=? AND kind=? AND owner=?", scope)
            db.execute("DELETE FROM social_budget WHERE bot=? AND kind=? AND owner=?", scope)
            db.execute("DELETE FROM social_pending_delivery WHERE bot=? AND kind=? AND owner=?", scope)
            if has_expr_fb:
                db.execute(
                    "DELETE FROM social_expression_feedback WHERE bot=? AND kind=? AND owner=?",
                    scope,
                )
            if has_outcomes:
                db.execute(
                    "DELETE FROM social_outreach_outcomes WHERE bot=? AND kind=? AND owner=?",
                    scope,
                )
            if stop_outreach:
                db.execute("DELETE FROM social_outreach_v3 WHERE bot=? AND kind=? AND owner=?", scope)
            else:
                db.execute("UPDATE social_outreach_v3 SET due=NULL,topic='' WHERE bot=? AND kind=? AND owner=?", scope)

    @retry_write
    def remember(
        self,
        scope,
        speaker,
        tier,
        key,
        text,
        topic,
        now,
        expires,
        *,
        memory_type="episode",
        subject_role="self",
        event_time="",
        status="active",
        confidence="confirmed",
    ):
        bot, kind, owner = scope
        source_scope, source_speaker = scope, speaker
        # Never persist uncertain/speculated claims as permanent confirmed facts.
        if confidence != "confirmed" and expires is None:
            expires = float(now) + 7 * DAY
        if tier == "public":
            if topic not in TOPICS or text != topic or expires is None:
                raise ValueError("Public memories can only be anonymous topic IDs")
            scope, speaker = (bot, "public", 0), 0
        elif tier == "group_only" and kind != "group" or tier in {"private_only", "secret"} and kind != "private":
            raise ValueError("Memory scope mismatch")
        elif tier not in {"group_only", "private_only", "secret"}:
            raise ValueError("Unknown memory tier")
        with closing(self.episodes.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if not self._allowed(db, source_scope, source_speaker):
                return "disabled"
            migrate_memory_v3(db)
            # Remove stale episodes before upsert and the 24-slot recency trim.
            # Reusing an expired key must not inherit its mention cooldown.
            db.execute(
                """DELETE FROM social_memories_v3 WHERE bot=? AND kind=? AND owner=? AND speaker=?
                   AND expires IS NOT NULL AND expires<=?""",
                (*scope, speaker, now),
            )
            # Reconcile legacy hash keys and episode echoes in the same transaction
            # as the new fact. An unrelated speaker or scope is never a candidate.
            if tier != "public":
                scoped = (*scope, speaker)
                if (confidence == "confirmed" and subject_role in {"self", "group"} and
                        (key == "birthday" or key.startswith(("preference:", "commitment:self:")))):
                    targets = replaces(text, key)
                    older = db.execute(
                        """SELECT rowid, fact_key, text, updated FROM social_memories_v3
                           WHERE bot=? AND kind=? AND owner=? AND speaker=?
                           AND (status NOT IN ('cancelled','closed','superseded') OR updated>?)
                           AND confidence='confirmed'""", (*scoped, now),
                    ).fetchall()
                    for rowid, old_key, previous, updated in older:
                        if old_key not in targets and not targets.intersection(identity_keys(previous)):
                            continue
                        if updated > now:
                            db.rollback()
                            return "ungrounded"
                        if old_key != key:
                            db.execute(
                                """UPDATE social_memories_v3 SET status='superseded',expires=?
                                   WHERE rowid=?""", (now + 7 * DAY, rowid),
                            )
                if tier in {"private_only", "secret"}:
                    db.execute(
                        """DELETE FROM social_memories_v3 WHERE bot=? AND kind=?
                           AND owner=? AND speaker=? AND fact_key=? AND tier<>?""",
                        (*scoped, key, tier),
                    )
            if status in ("cancelled", "closed", "superseded"):
                expires = now + 7 * DAY
            if expires is None:
                count, existing = db.execute(
                    """SELECT count(*), max(tier=? AND fact_key=?) FROM social_memories_v3
                       WHERE bot=? AND kind=? AND owner=? AND speaker=? AND expires IS NULL""",
                    (tier, key, *scope, speaker),
                ).fetchone()
                if count >= 32 and not existing:
                    db.rollback()
                    return "capacity"
            db.execute(
                """INSERT INTO social_memories_v3(
                       bot,kind,owner,speaker,tier,fact_key,text,topic,updated,expires,
                       memory_type,subject_role,event_time,status,confidence,last_mentioned,mention_count)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0,0)
                   ON CONFLICT(bot,kind,owner,speaker,tier,fact_key) DO UPDATE SET
                       last_mentioned=CASE WHEN text=excluded.text THEN last_mentioned ELSE 0 END,
                       mention_count=CASE WHEN text=excluded.text THEN mention_count ELSE 0 END,
                       text=excluded.text,
                       topic=excluded.topic,
                       updated=excluded.updated,
                       expires=excluded.expires,
                       memory_type=excluded.memory_type,
                       subject_role=excluded.subject_role,
                       event_time=excluded.event_time,
                       status=excluded.status,
                       confidence=excluded.confidence""",
                (*scope, speaker, tier, key, text, topic, now, expires,
                 memory_type, subject_role, event_time, status, confidence),
            )
            db.execute(
                """DELETE FROM social_memories_v3 WHERE bot=? AND kind=? AND owner=? AND speaker=? AND expires IS NOT NULL
                   AND rowid NOT IN (SELECT rowid FROM social_memories_v3
                   WHERE bot=? AND kind=? AND owner=? AND speaker=? AND expires IS NOT NULL ORDER BY updated DESC,rowid DESC LIMIT 24)""",
                (*scope, speaker, *scope, speaker),
            )

    @retry_write
    def cancel_matching(self, scope, speaker, keywords, now, replacement_text=""):
        """Cancel active commitments/open loops matching supplied topic tokens."""
        if not keywords:
            return 0
        bot, kind, owner = scope
        with closing(self.episodes.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            migrate_memory_v3(db)
            rows = db.execute(
                """SELECT tier, fact_key, text FROM social_memories_v3
                   WHERE bot=? AND kind=? AND owner=? AND speaker=? AND status='active'
                   AND memory_type IN ('commitment','open_loop','corrected_fact')""",
                (bot, kind, owner, speaker),
            ).fetchall()
            updated = 0
            for tier, fact_key, text in rows:
                low = text.lower()
                if any(tok in low for tok in keywords):
                    db.execute(
                        """UPDATE social_memories_v3 SET status='cancelled', updated=?, expires=?,
                           text=CASE WHEN ?!='' THEN ? ELSE text END
                           WHERE bot=? AND kind=? AND owner=? AND speaker=? AND tier=? AND fact_key=?""",
                        (now, now + 7 * DAY, replacement_text, replacement_text,
                         bot, kind, owner, speaker, tier, fact_key),
                    )
                    updated += 1
            return updated

    def recall(self, scope, now):
        bot, kind, owner = scope
        tiers = ("group_only", "public", "public") if kind == "group" else ("private_only", "secret", "public")
        with closing(self.episodes.connect()) as db:
            migrate_memory_v3(db)
            return db.execute(
                """SELECT tier,text,topic,updated,expires FROM social_memories_v3
                   WHERE bot=? AND tier IN (?,?,?) AND ((kind=? AND owner=?) OR (kind='public' AND owner=0))
                   AND status NOT IN ('cancelled','closed','superseded')
                   AND confidence='confirmed'
                   AND (expires IS NULL OR expires>?) ORDER BY updated DESC LIMIT 32""",
                (bot, *tiers, kind, owner, now),
            ).fetchall()

    def recall_rich(self, scope, now, *, include_inactive=False):
        bot, kind, owner = scope
        tiers = ("group_only", "public", "public") if kind == "group" else ("private_only", "secret", "public")
        # Score up to 32 facts + 24 episodes + 14 anonymous topics. The
        # five-field recall() API keeps its original most-recent-32 contract.
        status_clause = "" if include_inactive else "AND status NOT IN ('cancelled','closed','superseded') AND confidence='confirmed'"
        with closing(self.episodes.connect()) as db:
            migrate_memory_v3(db)
            rows = db.execute(
                f"""SELECT tier,fact_key,text,topic,updated,expires,memory_type,subject_role,
                           event_time,status,confidence,last_mentioned,mention_count
                    FROM social_memories_v3
                    WHERE bot=? AND tier IN (?,?,?) AND ((kind=? AND owner=?) OR (kind='public' AND owner=0))
                    {status_clause}
                    AND (expires IS NULL OR expires>?) ORDER BY updated DESC, rowid DESC LIMIT 70""",
                (bot, *tiers, kind, owner, now),
            ).fetchall()
        cols = (
            "tier", "fact_key", "text", "topic", "updated", "expires",
            "memory_type", "subject_role", "event_time", "status", "confidence",
            "last_mentioned", "mention_count",
        )
        result = []
        for record in rows:
            row = _ScopedRow(zip(cols, record))
            row.origin = (bot, "public", 0) if row["tier"] == "public" else scope
            result.append(row)
        return result

    @retry_write
    def mark_mentioned(self, scope, fact_keys, now):
        """Track memory mention timestamps to prevent repetitive resurfacing."""
        if not fact_keys:
            return
        bot, kind, owner = scope
        with closing(self.episodes.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            migrate_memory_v3(db)
            for fk in fact_keys:
                db.execute(
                    """UPDATE social_memories_v3 SET last_mentioned=?, mention_count=mention_count+1
                       WHERE bot=? AND kind=? AND owner=? AND fact_key=?""",
                    (float(now), bot, kind, owner, fk),
                )

    @retry_write
    def import_legacy_care(self, records, now):
        with closing(self.episodes.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            for bot, owner, enabled, due, sent, awaiting in records:
                scope = (bot, "private", owner)
                if not self._allowed(db, scope, owner):
                    continue
                db.execute(
                    """INSERT OR IGNORE INTO social_outreach_v3
                       (bot,kind,owner,consent,last_in,due,topic,sent,awaiting) VALUES(?,?,?,?,?,?,?,?,?)""",
                    (*scope, 1 if enabled else -1, now, due if enabled else None, "wellbeing" if due else "",
                     sent, int(awaiting)),
                )

    @retry_write
    def contact(self, scope, now, *, consent=None, cue=None, due=None, cleared=False, positive=False, cancel_due=False):
        if scope[1] != "private":
            return
        with closing(self.episodes.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if not self._allowed(db, scope, scope[2]):
                return
            if consent is not None:
                db.execute("INSERT OR IGNORE INTO social_outreach_v3(bot,kind,owner) VALUES(?,?,?)", scope)
            _ensure_outcomes(db)
            prev = db.execute(
                "SELECT awaiting, sent FROM social_outreach_v3 WHERE bot=? AND kind=? AND owner=?", scope
            ).fetchone()
            day_iso = datetime.fromtimestamp(now, BEIJING).strftime("%Y-%m-%d")
            if prev and prev[0] == 1 and prev[1] < now:
                outcome_event = "stopped" if (consent is not None and consent < 0) else ("positive" if positive else "replied")
                db.execute(
                    "INSERT INTO social_outreach_outcomes VALUES(?,?,?,?,?,?)",
                    (scope[0], day_iso, outcome_event, scope[1], scope[2], now),
                )
            elif consent is not None and consent < 0:
                db.execute(
                    "INSERT INTO social_outreach_outcomes VALUES(?,?,?,?,?,?)",
                    (scope[0], day_iso, "stopped", scope[1], scope[2], now),
                )
            db.execute(
                """UPDATE social_outreach_v3 SET last_in=?,
                   positive_reply=CASE WHEN awaiting=1 AND sent<? AND ? THEN 1 ELSE positive_reply END,
                   awaiting=CASE WHEN sent<? THEN 0 ELSE awaiting END
                   WHERE bot=? AND kind=? AND owner=?""",
                (now, now, positive, now, *scope),
            )
            if consent is not None:
                db.execute(
                    """UPDATE social_outreach_v3 SET consent=?, due=CASE WHEN ?<0 THEN NULL ELSE due END,
                       topic=CASE WHEN ?<0 THEN '' ELSE topic END
                       WHERE bot=? AND kind=? AND owner=?""",
                    (consent, consent, consent, *scope),
                )
                if consent < 0:
                    db.execute("DELETE FROM social_pending_delivery WHERE bot=? AND kind=? AND owner=?", scope)
            if cancel_due:
                db.execute("UPDATE social_outreach_v3 SET due=NULL,topic='' WHERE bot=? AND kind=? AND owner=?", scope)
                db.execute("DELETE FROM social_pending_delivery WHERE bot=? AND kind=? AND owner=?", scope)
                return
            if cleared and cue in TYPES:
                db.execute(
                    "UPDATE social_outreach_v3 SET due=NULL,topic='' WHERE bot=? AND kind=? AND owner=? AND topic=?",
                    (*scope, cue),
                )
            if cue in TYPES and due is not None:
                db.execute(
                    """UPDATE social_outreach_v3 SET due=?,topic=?
                       WHERE bot=? AND kind=? AND owner=? AND consent=1 AND (due IS NULL OR due>?)""",
                    (due, cue, *scope, due),
                )

    def candidates(self, bot, now):
        with closing(self.episodes.connect()) as db:
            rows = db.execute(
                """SELECT q.owner,q.due,q.topic,p.warmth,q.last_in
                   FROM social_outreach_v3 q LEFT JOIN social_profiles p ON p.bot=q.bot AND p.kind=q.kind AND p.owner=q.owner
                   WHERE q.bot=? AND q.kind='private' AND q.consent=1 AND q.awaiting=0
                   AND q.sent<=? - CASE WHEN q.positive_reply THEN ? ELSE ? END
                   AND q.last_in<=?
                   AND ((q.due IS NOT NULL AND q.due BETWEEN ? AND ?) OR (q.due IS NULL AND p.warmth>=4 AND q.last_in BETWEEN ? AND ?))
                   ORDER BY q.due IS NULL,q.due,q.last_in LIMIT 8""",
                (bot, now, 1 * DAY, 2 * DAY, now - 1800, now - 2 * DAY, now, now - 45 * DAY, now - 10 * DAY),
            ).fetchall()
        return [
            Outreach(bot, "private", owner, "follow_up" if due is not None else "reconnect",
                     topic if topic in TYPES else "")
            for owner, due, topic, _, _ in rows
        ]

    @retry_write
    def claim(self, candidate, now, day, *, reserve=True):
        bot, kind, owner = candidate.account, candidate.kind, candidate.target
        with closing(self.episodes.connect()) as db, db:
            if reserve:
                db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM social_pending_delivery WHERE bot=? AND expires>?", (bot, now)).fetchone():
                return False
            last = db.execute("SELECT max(sent) FROM social_outreach_budget_v3 WHERE bot=?", (bot,)).fetchone()[0]
            day_used = db.execute("SELECT used FROM social_outreach_budget_v3 WHERE bot=? AND day=?", (bot, day)).fetchone()
            if (last and now - last < 3600) or (day_used and day_used[0] >= 6):
                return False
            row = db.execute(
                "SELECT consent,last_in,due,topic,sent,awaiting,positive_reply FROM social_outreach_v3 WHERE bot=? AND kind=? AND owner=?",
                (bot, kind, owner),
            ).fetchone()
            cooldown_days = 1 if (kind == "group" or (kind == "private" and row and row[6])) else 2
            if row and row[4] > now - cooldown_days * DAY:
                return False
            if kind == "private":
                if not row or row[0] != 1 or row[5] or row[1] > now - 1800:
                    return False
                if candidate.reason == "follow_up" and (row[2] is None or not now - 2 * DAY <= row[2] <= now or row[3] != candidate.topic):
                    return False
                if candidate.reason == "reconnect":
                    if row[2] is not None or not now - 45 * DAY <= row[1] <= now - 10 * DAY:
                        return False
                    warmth = db.execute(
                        "SELECT warmth FROM social_profiles WHERE bot=? AND kind=? AND owner=?", (bot, kind, owner)
                    ).fetchone()
                    if not warmth or warmth[0] < 4:
                        return False
            if not reserve:
                return True
            token = uuid4().hex
            db.execute(
                "INSERT OR REPLACE INTO social_pending_delivery VALUES(?,?,?,?,?,?,?)",
                (bot, token, now + 300, kind, owner, row[2] if row else None, row[3] if row else None),
            )
            return token

    @retry_write
    def confirm_outreach(self, bot, token, now, day, *, uncertain=False):
        """Consume the reservation and attention budget even for uncertain sends."""
        with closing(self.episodes.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                """DELETE FROM social_pending_delivery WHERE bot=? AND token=?
                   RETURNING kind,owner,due,topic""",
                (bot, token),
            ).fetchone()
            if not row:
                return False
            kind, owner, due, topic = row
            db.execute(
                """INSERT INTO social_outreach_v3(bot,kind,owner,sent,awaiting) VALUES(?,?,?,?,?)
                   ON CONFLICT(bot,kind,owner) DO UPDATE SET
                   due=CASE WHEN due IS ? AND topic IS ? THEN NULL ELSE due END,
                   topic=CASE WHEN due IS ? AND topic IS ? THEN '' ELSE topic END,
                   sent=excluded.sent,awaiting=excluded.awaiting,positive_reply=0""",
                (bot, kind, owner, now, int(kind == "private"), due, topic, due, topic),
            )
            db.execute(
                """INSERT INTO social_outreach_budget_v3 VALUES(?,?,1,?)
                   ON CONFLICT(bot,day) DO UPDATE SET used=used+1,sent=excluded.sent""",
                (bot, day, now),
            )
            _ensure_outcomes(db)
            day_iso = datetime.fromtimestamp(now, BEIJING).strftime("%Y-%m-%d")
            db.execute("INSERT INTO social_outreach_outcomes VALUES(?,?,?,?,?,?)", (bot, day_iso, "unknown" if uncertain else "sent", kind, owner, now))
            return True

    @retry_write
    def rollback_outreach(self, bot, token, now=None):
        with closing(self.episodes.connect()) as db, db:
            row = db.execute(
                "DELETE FROM social_pending_delivery WHERE bot=? AND token=? RETURNING kind,owner",
                (bot, token),
            ).fetchone()
            if row and now is not None:
                _ensure_outcomes(db)
                day_iso = datetime.fromtimestamp(now, BEIJING).strftime("%Y-%m-%d")
                db.execute(
                    "INSERT INTO social_outreach_outcomes VALUES(?,?,?,?,?,?)",
                    (bot, day_iso, "rolled_back", row[0], row[1], now),
                )

    def outcome_summary(self, bot, day_iso):
        counts = {"sent": 0, "replied": 0, "positive": 0, "stopped": 0, "rolled_back": 0}
        with closing(self.episodes.connect()) as db:
            exists = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='social_outreach_outcomes'"
            ).fetchone()
            if not exists:
                return counts
            for event, total in db.execute(
                "SELECT event, COUNT(*) FROM social_outreach_outcomes WHERE bot=? AND day=? GROUP BY event",
                (bot, day_iso),
            ).fetchall():
                if event in counts:
                    counts[event] = int(total)
        return counts

    def delivery_valid(self, bot, token):
        with closing(self.episodes.connect()) as db:
            return bool(
                db.execute("SELECT 1 FROM social_pending_delivery WHERE bot=? AND token=?", (bot, token)).fetchone()
            )

    def prune(self, now):
        with closing(self.episodes.connect()) as db, db:
            db.execute("DELETE FROM social_pending_delivery WHERE expires<=?", (now,))
            db.execute("DELETE FROM social_outreach_budget_v3 WHERE sent<?", (now - 30 * DAY,))
            db.execute("UPDATE social_outreach_v3 SET due=NULL,topic='' WHERE due<?", (now - 2 * DAY,))
            return db.execute("DELETE FROM social_memories_v3 WHERE expires IS NOT NULL AND expires<=?", (now,)).rowcount
