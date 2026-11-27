"""Scoped memories and a durable queue for consented social outreach."""
from contextlib import closing
from dataclasses import dataclass

DAY = 86400
SCHEMA = """
CREATE TABLE IF NOT EXISTS social_memories_v3(
 bot INTEGER NOT NULL, kind TEXT NOT NULL, owner INTEGER NOT NULL, speaker INTEGER NOT NULL,
 tier TEXT NOT NULL, fact_key TEXT NOT NULL, text TEXT NOT NULL, topic TEXT NOT NULL,
 updated REAL NOT NULL, expires REAL,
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
"""
TOPICS = frozenset({"astronomy", "cats", "music", "games", "books", "cooking", "plants", "weather"})
TYPES = frozenset({"exam", "interview", "presentation", "performance", "wellbeing"})


@dataclass(frozen=True, slots=True)
class Outreach:
    account: int
    kind: str
    target: int
    reason: str
    topic: str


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
        row = db.execute("SELECT enabled FROM social_permissions_v3 WHERE bot=? AND kind=? AND owner=? AND speaker=?",
                         (*self._permission_scope(scope), speaker)).fetchone()
        return not row or bool(row[0])

    def set_learning(self, scope, speaker, enabled):
        with closing(self.episodes.connect()) as db, db:
            db.execute("INSERT OR REPLACE INTO social_permissions_v3 VALUES(?,?,?,?,?)", (*self._permission_scope(scope), speaker, int(enabled)))
            if not enabled:
                self._delete(db, scope, speaker)
                if scope[1] == "private":
                    db.execute("DELETE FROM social_outreach_v3 WHERE bot=? AND kind=? AND owner=?", scope)

    def forget(self, scope, speaker):
        with closing(self.episodes.connect()) as db, db:
            self._delete(db, scope, speaker)
            if scope[1] == "private":
                db.execute("UPDATE social_outreach_v3 SET due=NULL,topic='' WHERE bot=? AND kind=? AND owner=?", scope)

    @staticmethod
    def _delete(db, scope, speaker):
        bot, kind, owner = scope
        if kind == "group":
            db.execute("DELETE FROM social_memories_v3 WHERE bot=? AND kind='group' AND speaker=?", (bot, speaker))
        else:
            db.execute("DELETE FROM social_memories_v3 WHERE bot=? AND kind=? AND owner=? AND speaker=?", (*scope, speaker))

    def remember(self, scope, speaker, tier, key, text, topic, now, expires):
        bot, kind, owner = scope
        source_scope, source_speaker = scope, speaker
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
                return
            if tier == "secret":
                db.execute("""DELETE FROM social_memories_v3 WHERE bot=? AND kind='private'
                           AND owner=? AND speaker=? AND fact_key=?""", (bot, owner, speaker, key))
            elif tier == "private_only":
                db.execute("""DELETE FROM social_memories_v3 WHERE bot=? AND kind='private'
                           AND owner=? AND speaker=? AND tier='secret' AND fact_key=?""", (bot, owner, speaker, key))
            if expires is None:
                count, existing = db.execute("""SELECT count(*), max(tier=? AND fact_key=?) FROM social_memories_v3
                    WHERE bot=? AND kind=? AND owner=? AND speaker=? AND expires IS NULL""", (tier, key, *scope, speaker)).fetchone()
                if count >= 32 and not existing:
                    return
            db.execute("""INSERT INTO social_memories_v3 VALUES(?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(bot,kind,owner,speaker,tier,fact_key) DO UPDATE SET text=excluded.text,
                topic=excluded.topic,updated=excluded.updated,expires=excluded.expires""",
                       (*scope, speaker, tier, key, text, topic, now, expires))
            db.execute("""DELETE FROM social_memories_v3 WHERE bot=? AND kind=? AND owner=? AND speaker=? AND expires IS NOT NULL
                AND rowid NOT IN (SELECT rowid FROM social_memories_v3
                WHERE bot=? AND kind=? AND owner=? AND speaker=? AND expires IS NOT NULL ORDER BY updated DESC,rowid DESC LIMIT 24)""",
                       (*scope, speaker, *scope, speaker))

    def recall(self, scope, now):
        bot, kind, owner = scope
        tiers = ("group_only", "public", "public") if kind == "group" else ("private_only", "secret", "public")
        with closing(self.episodes.connect()) as db:
            return db.execute("""SELECT tier,text,topic,updated,expires FROM social_memories_v3
                WHERE bot=? AND tier IN (?,?,?) AND ((kind=? AND owner=?) OR (kind='public' AND owner=0))
                AND (expires IS NULL OR expires>?) ORDER BY updated DESC LIMIT 32""",
                (bot, *tiers, kind, owner, now)).fetchall()

    def contact(self, scope, now, *, consent=None, cue=None, due=None, cleared=False):
        if scope[1] != "private":
            return
        with closing(self.episodes.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if not self._allowed(db, scope, scope[2]):
                return
            if consent is not None:
                db.execute("INSERT OR IGNORE INTO social_outreach_v3(bot,kind,owner) VALUES(?,?,?)", scope)
            db.execute("""UPDATE social_outreach_v3 SET last_in=?, awaiting=CASE WHEN sent<=? THEN 0 ELSE awaiting END
                        WHERE bot=? AND kind=? AND owner=?""", (now, now - 20, *scope))
            if consent is not None:
                db.execute("""UPDATE social_outreach_v3 SET consent=?, due=CASE WHEN ?<0 THEN NULL ELSE due END
                           WHERE bot=? AND kind=? AND owner=?""", (consent, consent, *scope))
            if cleared and cue in TYPES:
                db.execute("UPDATE social_outreach_v3 SET due=NULL,topic='' WHERE bot=? AND kind=? AND owner=? AND topic=?",
                           (*scope, cue))
            if cue in TYPES and due is not None:
                db.execute("""UPDATE social_outreach_v3 SET due=?,topic=?
                           WHERE bot=? AND kind=? AND owner=? AND consent=1 AND (due IS NULL OR due>?)""",
                           (due, cue, *scope, due))

    def candidates(self, bot, now):
        with closing(self.episodes.connect()) as db:
            rows = db.execute("""SELECT q.owner,q.due,q.topic,p.warmth,q.last_in
                 FROM social_outreach_v3 q LEFT JOIN social_profiles p ON p.bot=q.bot AND p.kind=q.kind AND p.owner=q.owner
                 WHERE q.bot=? AND q.kind='private' AND q.consent=1 AND q.awaiting=0 AND q.sent<=?
                 AND q.last_in<=?
                 AND ((q.due IS NOT NULL AND q.due BETWEEN ? AND ?) OR (q.due IS NULL AND p.warmth>=4 AND q.last_in BETWEEN ? AND ?))
                 ORDER BY q.due IS NULL,q.due,q.last_in LIMIT 8""",
                 (bot, now-7*DAY, now-1800, now-2*DAY, now, now-45*DAY, now-10*DAY)).fetchall()
        return [Outreach(bot, "private", owner, "follow_up" if due is not None else "reconnect",
                         topic if topic in TYPES else "") for owner, due, topic, _, _ in rows]

    def claim(self, candidate, now, day, *, reserve=True):
        bot, kind, owner = candidate.account, candidate.kind, candidate.target
        with closing(self.episodes.connect()) as db, db:
            if reserve:
                db.execute("BEGIN IMMEDIATE")
            last = db.execute("SELECT max(sent) FROM social_outreach_budget_v3 WHERE bot=?", (bot,)).fetchone()[0]
            day_used = db.execute("SELECT used FROM social_outreach_budget_v3 WHERE bot=? AND day=?", (bot,day)).fetchone()
            if (last and now-last < 3*3600) or (day_used and day_used[0] >= 2):
                return False
            row = db.execute("SELECT consent,last_in,due,topic,sent,awaiting FROM social_outreach_v3 WHERE bot=? AND kind=? AND owner=?",
                             (bot,kind,owner)).fetchone()
            if row and row[4] > now-7*DAY:
                return False
            if kind == "private":
                if not row or row[0] != 1 or row[5] or row[1] > now-1800:
                    return False
                if candidate.reason == "follow_up" and (row[2] is None or not now-2*DAY <= row[2] <= now or row[3] != candidate.topic):
                    return False
                if candidate.reason == "reconnect":
                    if row[2] is not None or not now-45*DAY <= row[1] <= now-10*DAY:
                        return False
                    warmth = db.execute("SELECT warmth FROM social_profiles WHERE bot=? AND kind=? AND owner=?", (bot,kind,owner)).fetchone()
                    if not warmth or warmth[0]<4:
                        return False
            if not reserve:
                return True
            db.execute("""INSERT INTO social_outreach_v3(bot,kind,owner,sent,awaiting) VALUES(?,?,?,?,?)
                       ON CONFLICT(bot,kind,owner) DO UPDATE SET due=NULL,sent=excluded.sent,awaiting=excluded.awaiting""",
                       (bot,kind,owner,now,int(kind=="private")))
            db.execute("""INSERT INTO social_outreach_budget_v3 VALUES(?,?,1,?)
                     ON CONFLICT(bot,day) DO UPDATE SET used=used+1,sent=excluded.sent""",(bot,day,now))
            return True

    def prune(self, now):
        with closing(self.episodes.connect()) as db, db:
            db.execute("DELETE FROM social_outreach_budget_v3 WHERE sent<?",(now-30*DAY,))
            db.execute("UPDATE social_outreach_v3 SET due=NULL,topic='' WHERE due<?",(now-2*DAY,))
            return db.execute("DELETE FROM social_memories_v3 WHERE expires IS NOT NULL AND expires<=?",(now,)).rowcount
