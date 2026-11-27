"""Add versioned social tables alongside existing explicit memories."""
from contextlib import closing
from .memory_v3 import SCHEMA as V3_SCHEMA

DAY = 86400
SCHEMA = """
CREATE TABLE IF NOT EXISTS social_budget(
    bot INTEGER NOT NULL, kind TEXT NOT NULL, owner INTEGER NOT NULL, day INTEGER NOT NULL,
    used INTEGER NOT NULL, last REAL NOT NULL, PRIMARY KEY(bot,kind,owner));
CREATE TABLE IF NOT EXISTS social_profiles(
    bot INTEGER NOT NULL, kind TEXT NOT NULL, owner INTEGER NOT NULL, updated REAL NOT NULL,
    warmth INTEGER NOT NULL, style TEXT NOT NULL, room TEXT NOT NULL,
    PRIMARY KEY(bot,kind,owner));
CREATE TABLE IF NOT EXISTS social_episodes(
    bot INTEGER NOT NULL, actor INTEGER NOT NULL, created REAL NOT NULL,
    topic TEXT NOT NULL, emotion TEXT NOT NULL, weight INTEGER NOT NULL, summary TEXT NOT NULL,
    PRIMARY KEY(bot,actor,summary));
CREATE INDEX IF NOT EXISTS social_episodes_owner ON social_episodes(bot,actor,created DESC);
CREATE TABLE IF NOT EXISTS social_reviews(
    id INTEGER PRIMARY KEY, bot INTEGER NOT NULL, kind TEXT NOT NULL, owner INTEGER NOT NULL,
    at REAL NOT NULL, turns INTEGER NOT NULL, ai_tone INTEGER NOT NULL,
    engagement TEXT NOT NULL, mood_shift TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS social_reviews_owner ON social_reviews(bot,kind,owner,at DESC);
"""
PROFILE = {"warmth": 0, "style": "balanced", "room": "normal"}


class SocialStore:
    def __init__(self, store):
        self.store = store
        with closing(store.connect()) as db, db:
            if db.execute("PRAGMA user_version").fetchone()[0] > 3:
                raise ValueError("Unsupported autonomy storage schema")
            db.executescript("BEGIN IMMEDIATE;\n" + SCHEMA + V3_SCHEMA + "\nPRAGMA user_version=3;\nCOMMIT;")

    def read(self, scope):
        with closing(self.store.connect()) as db:
            row = db.execute(
                "SELECT warmth,style,room FROM social_profiles WHERE bot=? AND kind=? AND owner=?", scope
            ).fetchone()
        return dict(zip(PROFILE, row)) if row else PROFILE.copy()

    def reserve(self, scope, day, now, limit, interval):
        with closing(self.store.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT day,used,last FROM social_budget WHERE bot=? AND kind=? AND owner=?",
                             scope).fetchone()
            used = row[1] if row and row[0] == day else 0
            if used >= limit or (row and now - row[2] < interval):
                return False
            db.execute("""INSERT INTO social_budget VALUES(?,?,?,?,?,?)
                       ON CONFLICT(bot,kind,owner) DO UPDATE SET day=excluded.day,used=excluded.used,last=excluded.last""",
                       (*scope, day, used + 1, now))
            return True

    def save_review(self, scope, now, delta, style, room, episode, evidence):
        with closing(self.store.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT warmth,style,room FROM social_profiles WHERE bot=? AND kind=? AND owner=?",
                             scope).fetchone()
            warmth, previous_style, previous_room = row or tuple(PROFILE.values())
            db.execute("""INSERT INTO social_profiles VALUES(?,?,?,?,?,?,?)
                       ON CONFLICT(bot,kind,owner) DO UPDATE SET updated=excluded.updated,warmth=excluded.warmth,
                       style=excluded.style,room=excluded.room""",
                       (*scope, now, max(0, min(8, warmth + delta)), style or previous_style, room or previous_room))
            db.execute("INSERT INTO social_reviews(bot,kind,owner,at,turns,ai_tone,engagement,mood_shift) VALUES(?,?,?,?,?,?,?,?)",
                       (*scope, now, *evidence))
            db.execute("""DELETE FROM social_reviews WHERE bot=? AND kind=? AND owner=? AND id NOT IN (
                       SELECT id FROM social_reviews WHERE bot=? AND kind=? AND owner=?
                       ORDER BY at DESC,id DESC LIMIT 20)""", (*scope, *scope))
            if episode and scope[1] == "private":
                db.execute("""INSERT INTO social_episodes VALUES(?,?,?,?,?,?,?)
                           ON CONFLICT(bot,actor,summary) DO UPDATE SET created=excluded.created,
                           topic=excluded.topic,emotion=excluded.emotion,weight=excluded.weight""",
                           (scope[0], scope[2], now, *episode))
                db.execute("""DELETE FROM social_episodes WHERE bot=? AND actor=? AND summary NOT IN (
                           SELECT summary FROM social_episodes WHERE bot=? AND actor=?
                           ORDER BY created DESC LIMIT 20)""", (scope[0], scope[2], scope[0], scope[2]))

    def recall(self, scope, now):
        if scope[1] != "private":
            return []
        with closing(self.store.connect()) as db:
            return db.execute("""SELECT created,topic,emotion,weight,summary FROM social_episodes
                    WHERE bot=? AND actor=? AND created+(7+weight*7)*?>? ORDER BY created DESC""",
                    (scope[0], scope[2], DAY, now)).fetchall()

    def forget(self, scope):
        with closing(self.store.connect()) as db, db:
            db.execute("DELETE FROM social_episodes WHERE bot=? AND actor=?", (scope[0], scope[2]))
            db.execute("DELETE FROM social_profiles WHERE bot=? AND kind=? AND owner=?", scope)
            db.execute("DELETE FROM social_reviews WHERE bot=? AND kind=? AND owner=?", scope)

    def prune(self, now):
        with closing(self.store.connect()) as db, db:
            db.execute("DELETE FROM social_budget WHERE last<?", (now - 7*DAY,))
            db.execute("DELETE FROM social_profiles WHERE updated<?", (now - 45*DAY,))
            db.execute("DELETE FROM social_reviews WHERE at<?", (now - 30*DAY,))
            return db.execute("DELETE FROM social_episodes WHERE created+(7+weight*7)*?<=?", (DAY, now)).rowcount
