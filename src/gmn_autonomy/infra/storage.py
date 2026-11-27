from contextlib import closing
from functools import wraps
from pathlib import Path
import sqlite3
from time import sleep


def lock_error(error):
    code = getattr(error, "sqlite_errorcode", None)
    return (code & 255 in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED} if code is not None
            else "locked" in str(error).lower() or "busy" in str(error).lower())


def retry_write(method):
    @wraps(method)
    def run(*args, **kwargs):
        for delay in (0.05, 0.15, None):
            try:
                return method(*args, **kwargs)
            except sqlite3.OperationalError as error:
                if delay is None or not lock_error(error):
                    raise
                sleep(delay)
    return run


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
        db = sqlite3.connect(self.path, timeout=20)
        db.execute("PRAGMA busy_timeout=15000")
        return db

    @retry_write
    def remember(self, scope, text, expires, *, respect_permission=False):
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if respect_permission:
                permission = db.execute("""SELECT enabled FROM social_permissions_v3
                                         WHERE bot=? AND kind='private' AND owner=? AND speaker=?""",
                                        (*scope, scope[1])).fetchone()
                if permission and not permission[0]:
                    return False
            db.execute("""INSERT INTO memories(bot, actor, text, expires) VALUES (?,?,?,?)
                         ON CONFLICT(bot, actor, text) DO UPDATE SET expires=excluded.expires""",
                       (*scope, text, expires))
            db.execute("""DELETE FROM memories WHERE bot=? AND actor=? AND id NOT IN (
                       SELECT id FROM memories WHERE bot=? AND actor=? ORDER BY expires DESC,id DESC LIMIT 20)""",
                       (*scope, *scope))
            return True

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
