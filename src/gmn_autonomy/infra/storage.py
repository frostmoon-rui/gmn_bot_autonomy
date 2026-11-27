from contextlib import closing
from pathlib import Path
import sqlite3


class EpisodeStore:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY, bot INTEGER NOT NULL, actor INTEGER NOT NULL,
                text TEXT NOT NULL, expires REAL NOT NULL, UNIQUE(bot, actor, text))""")
            db.execute("CREATE INDEX IF NOT EXISTS memories_expiry ON memories(expires)")

    def connect(self):
        return sqlite3.connect(self.path, timeout=2)

    def remember(self, scope, text, expires):
        with closing(self.connect()) as db, db:
            db.execute("""INSERT INTO memories(bot, actor, text, expires) VALUES (?,?,?,?)
                         ON CONFLICT(bot, actor, text) DO UPDATE SET expires=excluded.expires""",
                       (*scope, text, expires))
            db.execute("""DELETE FROM memories WHERE bot=? AND actor=? AND id NOT IN (
                       SELECT id FROM memories WHERE bot=? AND actor=? ORDER BY expires DESC,id DESC LIMIT 20)""",
                       (*scope, *scope))

    def recall(self, scope, now):
        with closing(self.connect()) as db:
            return [row[0] for row in db.execute("""SELECT text FROM memories WHERE bot=? AND actor=?
                       AND expires>? ORDER BY expires DESC,id DESC LIMIT 4""", (*scope, now))]

    def forget(self, scope):
        with closing(self.connect()) as db, db:
            db.execute("DELETE FROM memories WHERE bot=? AND actor=?", scope)

    def prune(self, now):
        with closing(self.connect()) as db, db:
            return db.execute("DELETE FROM memories WHERE expires<=?", (now,)).rowcount
