"""One-shot encrypted handoff for a single host per database."""
from contextlib import closing
import hmac
import json
import os
import sqlite3
import time

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .desires import _load_or_create_key
from ..social import plain
from ..v3 import PRIVATE_FLAG, WELLBEING

TTL = 1200
CAP = 96


def _cipher(db, create):
    key = _load_or_create_key(db, allow_create=create)
    return AESGCM(hmac.digest(key, b"gmn-review-handoff-v1", "sha256"))


def _safe(turns):
    return (isinstance(turns, list) and 0 < len(turns) <= 5
            and all(isinstance(pair, (list, tuple)) and len(pair) == 2
                    and all(isinstance(t, str) and 0 < len(t) <= 240 and plain(t) == t
                            and not PRIVATE_FLAG.search(t) and not WELLBEING.search(t)
                            for t in pair) for pair in turns))


def save(engine):
    deadline = time.monotonic() + 0.75
    memory, now = engine.memory, engine.clock()
    count = 0
    with closing(sqlite3.connect(memory.episodes.path, timeout=0.1)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("DELETE FROM social_review_handoff")
        cipher = None
        for ready, batches in ((1, engine.ready), (0, engine.sessions.items())):
            for (scope, speaker), item in list(batches)[-CAP:]:
                at, turns = item[0], item[1]
                if time.monotonic() >= deadline:
                    break
                if not 0 <= now - at <= TTL or not _safe(turns) or not memory._allowed(db, scope, speaker):
                    continue
                fields = (*scope, speaker, ready, float(at))
                cipher = cipher or _cipher(db, True)
                nonce = os.urandom(12)
                data = cipher.encrypt(nonce, json.dumps(turns).encode(), json.dumps(fields).encode())
                db.execute("INSERT INTO social_review_handoff VALUES(?,?,?,?,?,?,?)", (*fields, nonce + data))
                count += 1
    return count


def restore(engine):
    memory, now = engine.memory, engine.clock()
    with closing(memory.episodes.connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        rows = db.execute("""SELECT bot,kind,owner,speaker,ready,at,payload FROM social_review_handoff
                             WHERE at BETWEEN ? AND ? AND length(payload) <= 32768
                             ORDER BY rowid LIMIT ?""", (now - TTL, now, CAP * 2)).fetchall()
        db.execute("DELETE FROM social_review_handoff")
        if not rows:
            return
        try:
            cipher = _cipher(db, False)
        except (OSError, RuntimeError, ValueError):
            return
        for *fields, data in rows:
            bot, kind, owner, speaker, ready, at = fields
            scope = (bot, kind, owner)
            if not isinstance(data, bytes) or not memory._allowed(db, scope, speaker):
                continue
            try:
                turns = json.loads(cipher.decrypt(data[:12], data[12:], json.dumps(fields).encode()))
            except (InvalidTag, ValueError):
                continue
            if not _safe(turns):
                continue
            key = (scope, speaker)
            batch = (at, [tuple(pair) for pair in turns])
            if ready:
                engine.ready.append((key, batch))
            elif len(engine.sessions) < CAP:
                engine.sessions[key] = batch
