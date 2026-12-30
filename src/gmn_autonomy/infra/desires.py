"""Store bounded, anonymous, open-ended development signals and audited capability proposals."""

import hashlib
import hmac
import math
import os
import re
import secrets
from contextlib import closing
from pathlib import Path

from .privacy_audit import deterministic_audit_proposal, is_audited_flag, validate_open_capability_label
from .storage import retry_write

DAY = 86400
# Legacy catalog categories retained for grouping, retrieval and backward compatibility — NOT a discovery ceiling.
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
ACTIONS = "read interpret compare summarize translate verify extract organize track explain transcribe convert reconcile diagnose".split()
TARGETS = (
    "screenshots handwriting diagrams tables formulas charts subtitles speech recordings archives "
    "documents messages references jokes sarcasm context corrections formats events deadlines "
    "locations instructions attachments errors results"
).split()
TOPICS = dict(CATALOG)
for action in ACTIONS:
    for target in TARGETS:
        TOPICS[f"skill_{action}_{target}"] = f"Learn to {action} {target}"

SOURCES = ("friction", "curiosity", "social")
OUTCOME_SOURCE = "outcome"
OUTCOMES = frozenset({"rejected", "released", "deferred", "verified"})
PROPOSAL_STATUSES = frozenset({"active", "deferred", "merged", "rejected", "released", "verified"})
WEIGHTS = {"owner": 5.0, "close": 2.5, "self": 2.0, "familiar": 1.0, "new": 0.3}
REPEAT_FACTORS = (1.0, 0.5, 0.25)  # Diminishing returns per speaker per topic within 30d; max 3 votes.
RETENTION_THRESHOLD = 2.0
_KEY_BYTES = 32
_MEMORY_KEY = secrets.token_bytes(_KEY_BYTES)

# Stem / synonym canonicalization for semantic deduplication of open-ended capability proposals.
_SYNONYM_MAP = {
    "detect": "identify",
    "recognize": "identify",
    "spot": "identify",
    "find": "identify",
    "classify": "identify",
    "parse": "extract",
    "read": "extract",
    "decode": "extract",
    "analyze": "interpret",
    "analyse": "interpret",
    "understand": "interpret",
    "rhythmic": "rhythm",
    "rhythms": "rhythm",
    "beat": "rhythm",
    "beats": "rhythm",
    "tempo": "rhythm",
    "pattern": "patterns",
    "table": "tables",
    "chart": "charts",
    "diagram": "diagrams",
    "formula": "formulas",
    "formulae": "formulas",
    "audio": "sound",
    "recording": "sound",
    "recordings": "sound",
    "clip": "clips",
    "redundant": "duplicate",
    "repetitive": "duplicate",
    "noisy": "duplicate",
    "notifications": "alerts",
    "notification": "alerts",
    "rethink": "redesign",
    "question": "redesign",
    "simplify": "redesign",
    "reduce": "redesign",
}
_STOPWORDS = frozenset({"the", "and", "for", "with", "from", "into", "when", "that", "this", "more", "better", "in", "of", "on", "to", "a", "an"})

SCHEMA = """
CREATE TABLE IF NOT EXISTS autonomy_desires(
    bot INTEGER NOT NULL, topic TEXT NOT NULL, source TEXT NOT NULL,
    kind TEXT NOT NULL, actor TEXT NOT NULL, day INTEGER NOT NULL,
    at REAL NOT NULL, tier TEXT NOT NULL,
    PRIMARY KEY(bot,topic,source,kind,actor,day,at));
CREATE TABLE IF NOT EXISTS autonomy_desire_proposals(
    bot INTEGER NOT NULL,
    proposal_id TEXT NOT NULL,
    capability_key TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'open',
    title TEXT NOT NULL,
    motivation TEXT NOT NULL DEFAULT 'friction',
    observed_gap TEXT NOT NULL DEFAULT '',
    desired_behavior TEXT NOT NULL DEFAULT '',
    expected_benefit TEXT NOT NULL DEFAULT '',
    acceptance_criteria TEXT NOT NULL DEFAULT '',
    evidence_count INTEGER NOT NULL DEFAULT 1,
    relationship_weight REAL NOT NULL DEFAULT 2.0,
    intrinsic_weight REAL NOT NULL DEFAULT 1.0,
    novelty_score REAL NOT NULL DEFAULT 0.5,
    confidence REAL NOT NULL DEFAULT 0.7,
    estimated_cost TEXT NOT NULL DEFAULT 'low',
    risk_level TEXT NOT NULL DEFAULT 'low',
    status TEXT NOT NULL DEFAULT 'active',
    merged_into TEXT NOT NULL DEFAULT '',
    privacy_audited INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    last_feedback TEXT NOT NULL DEFAULT '',
    PRIMARY KEY(bot, capability_key)
);
CREATE INDEX IF NOT EXISTS desire_proposals_status ON autonomy_desire_proposals(bot, status, updated_at DESC);
"""


def open_key(description):
    """Validate and normalize an open-ended generic English capability phrase."""
    return validate_open_capability_label(description)


def topic_title(key):
    """Return human-readable title for catalog, composed skill, or validated open_* capability."""
    if not isinstance(key, str):
        return None
    if key.startswith("open_"):
        title = key[5:].replace("_", " ")
        return title if open_key(title) == key else None
    return TOPICS.get(key)


def capability_category(key):
    """Map any capability key to a grouping category without ever rejecting novel open capabilities."""
    if key in CATALOG:
        return key
    if isinstance(key, str) and key.startswith("skill_"):
        return "skill_composed"
    if isinstance(key, str) and key.startswith("open_"):
        return "open_discovered"
    return "open_discovered"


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


def _semantic_tokens(text):
    words = re.findall(r"[a-z]{2,}", (text or "").lower().replace("_", " "))
    tokens = set()
    for word in words:
        if word in _STOPWORDS or word == "open":
            continue
        stem = _SYNONYM_MAP.get(word, word)
        if len(stem) > 4 and stem.endswith("ing"):
            stem = stem[:-3]
        elif len(stem) > 4 and stem.endswith("ed"):
            stem = stem[:-2]
        elif len(stem) > 4 and stem.endswith("s") and not stem.endswith("ss"):
            stem = stem[:-1]
        tokens.add(_SYNONYM_MAP.get(stem, stem))
    return tokens


def semantic_similarity(text_a, text_b):
    """Compute normalized token Jaccard similarity between two capability descriptions."""
    ta, tb = _semantic_tokens(text_a), _semantic_tokens(text_b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def find_similar_open_capability(db, bot, candidate_key, candidate_title="", *, threshold=0.55):
    """Return existing canonical open_* key if semantically equivalent to an active proposal."""
    if not isinstance(candidate_key, str) or not candidate_key.startswith("open_"):
        return candidate_key
    cand_text = candidate_title or candidate_key[5:].replace("_", " ")
    existing_keys = set()
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='autonomy_desire_proposals'").fetchone():
        for key, title, status, merged_into in db.execute(
            "SELECT capability_key, title, status, merged_into FROM autonomy_desire_proposals WHERE bot=?",
            (bot,),
        ).fetchall():
            if status in ("released", "rejected"):
                continue
            target_key = merged_into if status == "merged" and merged_into else key
            if target_key == candidate_key:
                return candidate_key
            if target_key.startswith("open_"):
                existing_keys.add((target_key, title or target_key[5:].replace("_", " ")))
    for (topic,) in db.execute(
        "SELECT DISTINCT topic FROM autonomy_desires WHERE bot=? AND topic LIKE 'open_%'", (bot,)
    ).fetchall():
        existing_keys.add((topic, topic[5:].replace("_", " ")))
    best_key, best_sim = candidate_key, 0.0
    for key, title in sorted(existing_keys):
        sim = semantic_similarity(cand_text, title)
        if sim >= threshold and sim > best_sim:
            best_key, best_sim = key, sim
    return best_key


def proposal_id_for(bot, capability_key):
    digest = hashlib.sha256(f"{int(bot)}:{capability_key}".encode("utf-8")).hexdigest()[:12]
    return f"prop_{digest}"


def relationship_tier(db, bot, speaker, owner):
    if speaker == owner:
        return "owner"
    row = db.execute(
        "SELECT warmth FROM social_profiles WHERE bot=? AND kind='private' AND owner=?",
        (bot, speaker),
    ).fetchone()
    if row is None:
        row = db.execute(
            "SELECT 1 FROM social_reviews WHERE bot=? AND speaker=? LIMIT 1", (bot, speaker)
        ).fetchone()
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


def ensure_proposal_schema(db):
    db.executescript(SCHEMA)


def _upsert_proposal(db, bot, topic, source, tier, now, metadata=None):
    ensure_proposal_schema(db)
    meta = metadata if isinstance(metadata, dict) else {}
    title = topic_title(topic) or topic
    pid = proposal_id_for(bot, topic)
    cat = capability_category(topic)
    weight = WEIGHTS.get(tier, 1.0)
    novelty = 0.85 if topic.startswith("open_") else (0.6 if topic.startswith("skill_") else 0.35)
    intrinsic = 1.0 if source in ("friction", "curiosity") else 0.75
    confidence = float(meta.get("confidence", 0.75 if topic in CATALOG else 0.7))
    confidence = max(0.1, min(1.0, confidence))
    est_cost = str(meta.get("estimated_cost") or ("medium" if topic.startswith("open_") else "low"))[:16]
    risk = str(meta.get("risk_level") or "low")[:16]
    if est_cost not in ("low", "medium", "high"):
        est_cost = "low"
    if risk not in ("low", "medium", "high"):
        risk = "low"
    observed_gap = str(meta.get("observed_gap") or "")[:180]
    desired_behavior = str(meta.get("desired_behavior") or title)[:180]
    expected_benefit = str(meta.get("expected_benefit") or "")[:160]
    acceptance_criteria = str(meta.get("acceptance_criteria") or "")[:180]
    privacy_audited = int(bool(meta.get("privacy_audited") or topic in TOPICS))

    existing = db.execute(
        "SELECT evidence_count, relationship_weight, status, observed_gap, desired_behavior, "
        "expected_benefit, acceptance_criteria, privacy_audited FROM autonomy_desire_proposals "
        "WHERE bot=? AND capability_key=?",
        (bot, topic),
    ).fetchone()
    if existing:
        ev_count, rel_w, status, cur_gap, cur_beh, cur_ben, cur_acc, cur_aud = existing
        new_status = "active" if status == "deferred" else status
        db.execute(
            """UPDATE autonomy_desire_proposals SET
               evidence_count=?, relationship_weight=?, observed_gap=?, desired_behavior=?,
               expected_benefit=?, acceptance_criteria=?, privacy_audited=?, status=?, updated_at=?
               WHERE bot=? AND capability_key=?""",
            (
                ev_count + 1,
                max(float(rel_w), weight),
                observed_gap or cur_gap,
                desired_behavior or cur_beh,
                expected_benefit or cur_ben,
                acceptance_criteria or cur_acc,
                max(int(cur_aud), privacy_audited),
                new_status,
                float(now),
                bot,
                topic,
            ),
        )
    else:
        db.execute(
            """INSERT INTO autonomy_desire_proposals(
               bot, proposal_id, capability_key, category, title, motivation,
               observed_gap, desired_behavior, expected_benefit, acceptance_criteria,
               evidence_count, relationship_weight, intrinsic_weight, novelty_score,
               confidence, estimated_cost, risk_level, status, merged_into,
               privacy_audited, created_at, updated_at, last_feedback)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                bot, pid, topic, cat, title, source,
                observed_gap, desired_behavior, expected_benefit, acceptance_criteria,
                1, weight, intrinsic, novelty,
                confidence, est_cost, risk, "active", "",
                privacy_audited, float(now), float(now), "",
            ),
        )


def _has_audited_open_proposal(db, bot, topic):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='autonomy_desire_proposals'").fetchone():
        return False
    row = db.execute(
        "SELECT privacy_audited FROM autonomy_desire_proposals WHERE bot=? AND capability_key=?",
        (bot, topic),
    ).fetchone()
    return bool(row and is_audited_flag(row[0]))


def record(db, scope, speaker, owner, now, topic, source, *, metadata=None):
    """Record one anonymous vote + structured capability proposal with semantic open_* deduplication."""
    if not isinstance(topic, str) or not topic_title(topic) or source not in SOURCES:
        return None
    canonical = find_similar_open_capability(db, scope[0], topic, (metadata or {}).get("title", ""))
    merged = canonical != topic
    topic = canonical
    if topic.startswith("open_"):
        meta_audited = is_audited_flag((metadata or {}).get("privacy_audited"))
        if not meta_audited and not _has_audited_open_proposal(db, scope[0], topic):
            return {"topic": topic, "recorded": False, "merged": False, "reason": "unaudited_open_capability"}
    tier = relationship_tier(db, scope[0], speaker, owner) if source == "social" else "self"
    kind = scope[1] if source == "social" else "internal"
    actor = _fingerprint(_load_or_create_key(db), scope[0], speaker) if source == "social" else ""
    day = int(now // DAY)
    if db.execute(
        """SELECT 1 FROM autonomy_desires WHERE bot=? AND topic=? AND source=?
           AND actor=? AND day=?""",
        (scope[0], topic, source, actor, day),
    ).fetchone():
        return {"topic": topic, "recorded": False, "merged": merged, "reason": "same_day_duplicate"}
    db.execute(
        "INSERT OR IGNORE INTO autonomy_desires VALUES(?,?,?,?,?,?,?,?)",
        (scope[0], topic, source, kind, actor, day, float(now), tier),
    )
    _upsert_proposal(db, scope[0], topic, source, tier, now, metadata=metadata)
    return {"topic": topic, "recorded": True, "merged": merged}


def record_outcome(db, bot, topic, now, result, *, feedback=""):
    if not topic_title(topic) or result not in OUTCOMES:
        return
    db.execute(
        "INSERT OR IGNORE INTO autonomy_desires VALUES(?,?,?,?,?,?,?,?)",
        (bot, topic, OUTCOME_SOURCE, OUTCOME_SOURCE, "", int(now // DAY), float(now), result),
    )
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='autonomy_desire_proposals'").fetchone():
        clean_fb = " ".join(str(feedback or "").split())[:160]
        db.execute(
            "UPDATE autonomy_desire_proposals SET status=?, updated_at=?, last_feedback=CASE WHEN ?!='' THEN ? ELSE last_feedback END "
            "WHERE bot=? AND capability_key=?",
            (result, float(now), clean_fb, clean_fb, bot, topic),
        )


def merge_proposals(db, bot, source_key, target_key, now):
    """Merge votes and proposal metadata from source_key into target_key."""
    if not topic_title(source_key) or not topic_title(target_key) or source_key == target_key:
        return False
    ensure_proposal_schema(db)
    rows = db.execute(
        "SELECT source, kind, actor, day, at, tier FROM autonomy_desires WHERE bot=? AND topic=? AND source!=?",
        (bot, source_key, OUTCOME_SOURCE),
    ).fetchall()
    for src, kind, actor, day, at, tier in rows:
        if not db.execute(
            "SELECT 1 FROM autonomy_desires WHERE bot=? AND topic=? AND source=? AND actor=? AND day=?",
            (bot, target_key, src, actor, day),
        ).fetchone():
            db.execute(
                "INSERT OR IGNORE INTO autonomy_desires VALUES(?,?,?,?,?,?,?,?)",
                (bot, target_key, src, kind, actor, day, at, tier),
            )
    db.execute("DELETE FROM autonomy_desires WHERE bot=? AND topic=? AND source!=?", (bot, source_key, OUTCOME_SOURCE))
    db.execute(
        "UPDATE autonomy_desire_proposals SET status='merged', merged_into=?, updated_at=? WHERE bot=? AND capability_key=?",
        (target_key, float(now), bot, source_key),
    )
    return True


def reevaluate_proposal(db, bot, topic, now, *, status="active", feedback=""):
    """Re-open or transition a proposal's status after evaluation."""
    if status not in PROPOSAL_STATUSES or not topic_title(topic):
        return False
    ensure_proposal_schema(db)
    clean_fb = " ".join(str(feedback or "").split())[:160]
    cur = db.execute(
        "UPDATE autonomy_desire_proposals SET status=?, updated_at=?, last_feedback=CASE WHEN ?!='' THEN ? ELSE last_feedback END "
        "WHERE bot=? AND capability_key=?",
        (status, float(now), clean_fb, clean_fb, bot, topic),
    )
    return cur.rowcount > 0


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
    affected = [
        row[0]
        for row in db.execute(
            "SELECT DISTINCT topic FROM autonomy_desires WHERE bot=? AND source='social' AND actor=?",
            (bot, actor),
        ).fetchall()
    ]
    db.execute("DELETE FROM autonomy_desires WHERE bot=? AND source='social' AND actor=?", (bot, actor))
    if affected and db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='autonomy_desire_proposals'"
    ).fetchone():
        for topic in affected:
            remaining = db.execute(
                "SELECT COUNT(*) FROM autonomy_desires WHERE bot=? AND topic=? AND source!=?",
                (bot, topic, OUTCOME_SOURCE),
            ).fetchone()[0]
            if remaining == 0:
                db.execute("DELETE FROM autonomy_desire_proposals WHERE bot=? AND capability_key=?", (bot, topic))
            else:
                db.execute(
                    "UPDATE autonomy_desire_proposals SET evidence_count=? WHERE bot=? AND capability_key=?",
                    (remaining, bot, topic),
                )


def migrate_desires(db, *, backfill_legacy_proposals=None):
    if backfill_legacy_proposals is None:
        prop_table_existed = bool(
            db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='autonomy_desire_proposals'").fetchone()
        )
        backfill_legacy_proposals = not prop_table_existed
    ensure_proposal_schema(db)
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
    if backfill_legacy_proposals:
        # Lossless upgrade from pre-v0.4.0 DBs (e.g. 1a14a89): backfill pre-existing wishes
        # into autonomy_desire_proposals ONLY when they pass Layer-2 deterministic privacy checks.
        legacy_rows = db.execute(
            """SELECT bot, topic, source, tier, COUNT(*), MAX(at)
               FROM autonomy_desires WHERE source!=?
               GROUP BY bot, topic""",
            (OUTCOME_SOURCE,),
        ).fetchall()
        for bot, topic, source, tier, count, latest_at in legacy_rows:
            title = topic_title(topic)
            if not title or source not in SOURCES:
                continue
            verdict = deterministic_audit_proposal(
                {"capability_key": topic, "title": title},
                require_model_audit=False,
                known_topic_fn=topic_title,
            )
            if not verdict.approved:
                continue
            _upsert_proposal(
                db, bot, topic, source, tier, float(latest_at or 0.0),
                metadata={"privacy_audited": True, "desired_behavior": title},
            )
            if count > 1:
                db.execute(
                    "UPDATE autonomy_desire_proposals SET evidence_count=? WHERE bot=? AND capability_key=?",
                    (int(count), bot, topic),
                )
    if _has_fingerprinted_votes(db):
        _load_or_create_key(db, allow_create=False)


def _build_external_proposal(proposal, verdict):
    out = dict(verdict.sanitized)
    if not out.get("title"):
        out["title"] = topic_title(out["capability_key"]) or out["capability_key"]
    out["schema_version"] = 1
    ev_count = proposal.get("evidence_count")
    if type(ev_count) is int and 0 <= ev_count <= 1_000_000:
        out["evidence_count"] = ev_count
    for float_field, lo, hi in (
        ("score", 0.0, 1_000_000.0),
        ("relationship_weight", 0.0, 100.0),
        ("intrinsic_weight", 0.0, 10.0),
        ("novelty_score", 0.0, 1.0),
        ("confidence", 0.0, 1.0),
    ):
        val = proposal.get(float_field)
        if type(val) in (int, float) and math.isfinite(val) and lo <= float(val) <= hi:
            out[float_field] = round(float(val), 3)
    for enum_field, allowed in (
        ("motivation", set(SOURCES)),
        ("estimated_cost", {"low", "medium", "high"}),
        ("risk_level", {"low", "medium", "high"}),
        ("status", set(PROPOSAL_STATUSES)),
    ):
        if proposal.get(enum_field) in allowed:
            out[enum_field] = proposal[enum_field]
    if isinstance(proposal.get("proposal_id"), str) and re.fullmatch(r"prop_[0-9a-f]{12}", proposal["proposal_id"]):
        out["proposal_id"] = proposal["proposal_id"]
    return out


def sanitize_proposal_for_export(proposal, *, require_model_audit=True):
    """Internal DB -> External Queue export validator.

    Requires local Layer-1 independent model audit certification (Python bool True or SQLite INTEGER 1)
    by default, plus Layer-2 deterministic privacy/injection validation. Strips internal audit state
    from the returned external wire dict so remote queues can never forge audit authority.
    """
    verdict = deterministic_audit_proposal(
        proposal, require_model_audit=require_model_audit, known_topic_fn=topic_title
    )
    if not verdict.approved:
        return None
    return _build_external_proposal(proposal, verdict)


def validate_external_proposal_with_reason(proposal, *, require_local_audit=False):
    """Validate and normalize one queue proposal idempotently, returning (clean_dict|None, reasons).

    External queue data is treated as untrusted: remote privacy_audited=True claims are NEVER trusted
    and full deterministic Layer-2 privacy/injection/schema validation always executes.
    """
    verdict = deterministic_audit_proposal(
        proposal, require_model_audit=require_local_audit, known_topic_fn=topic_title
    )
    if not verdict.approved:
        return None, verdict.reasons
    return _build_external_proposal(proposal, verdict), ()


def validate_external_proposal(proposal):
    """Idempotent external wire proposal validator (never trusts remote privacy_audited=True)."""
    cleaned, _ = validate_external_proposal_with_reason(proposal, require_local_audit=False)
    return cleaned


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

    def proposals(self, bot, *, include_resolved=False):
        with closing(self.store.connect()) as db:
            return list_proposals(db, bot, include_resolved=include_resolved)

    @retry_write
    def outcome(self, bot, topic, now, result, *, feedback=""):
        if not topic_title(topic) or result not in OUTCOMES:
            return
        with closing(self.store.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            record_outcome(db, bot, topic, now, result, feedback=feedback)

    @retry_write
    def merge(self, bot, source_key, target_key, now):
        with closing(self.store.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            return merge_proposals(db, bot, source_key, target_key, now)

    @retry_write
    def reevaluate(self, bot, topic, now, *, status="active", feedback=""):
        with closing(self.store.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            return reevaluate_proposal(db, bot, topic, now, status=status, feedback=feedback)


def list_proposals(db, bot, *, include_resolved=False):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='autonomy_desire_proposals'").fetchone():
        return []
    cols = (
        "proposal_id", "capability_key", "category", "title", "motivation",
        "observed_gap", "desired_behavior", "expected_benefit", "acceptance_criteria",
        "evidence_count", "relationship_weight", "intrinsic_weight", "novelty_score",
        "confidence", "estimated_cost", "risk_level", "status", "merged_into",
        "privacy_audited", "created_at", "updated_at", "last_feedback",
    )
    where = "WHERE bot=?" if include_resolved else "WHERE bot=? AND status NOT IN ('released','merged')"
    rows = db.execute(
        f"SELECT {','.join(cols)} FROM autonomy_desire_proposals {where} ORDER BY updated_at DESC",
        (bot,),
    ).fetchall()
    result = []
    for row in rows:
        item = dict(zip(cols, row))
        item["privacy_audited"] = is_audited_flag(item["privacy_audited"])
        result.append(item)
    return result


def _score_votes(rows):
    """Aggregate votes with diminishing returns for same-actor repeat voting (max 3 votes/30d)."""
    per_topic = {}
    speaker_seen = {}
    for topic, source, actor, tier, day, at in rows:
        if not topic_title(topic) or source not in SOURCES or tier not in WEIGHTS:
            continue
        factor = 1.0
        if source == "social" and actor:
            k = (topic, actor)
            seen = speaker_seen.get(k, 0)
            if seen >= len(REPEAT_FACTORS):
                continue
            factor = REPEAT_FACTORS[seen]
            speaker_seen[k] = seen + 1
        entry = per_topic.setdefault(topic, {"score": 0.0, "signals": {}, "latest_day": day})
        entry["latest_day"] = max(entry["latest_day"], day)
        sig_key = (source, tier)
        sig = entry["signals"].setdefault(
            sig_key, {"source": source, "relationship": tier, "count": 0, "weight": WEIGHTS[tier]}
        )
        sig["count"] += 1
        entry["score"] += WEIGHTS[tier] * factor
    return per_topic


def ranked(db, bot, now, *, limit=5):
    """Rank active wishes: recent 30-day window + retention of unresolved important wishes (>= 2.0)."""
    cutoff_day = int(now // DAY) - 29
    recent_rows = db.execute(
        """SELECT topic,source,actor,tier,day,at FROM autonomy_desires
           WHERE bot=? AND source!=? AND day>=? ORDER BY day ASC, at ASC""",
        (bot, OUTCOME_SOURCE, cutoff_day),
    ).fetchall()
    outcomes_14d = db.execute(
        """SELECT topic,tier,COUNT(*) FROM autonomy_desires
           WHERE bot=? AND source=? AND at>=? GROUP BY topic,tier""",
        (bot, OUTCOME_SOURCE, now - 14 * DAY),
    ).fetchall()
    all_outcomes = db.execute(
        """SELECT topic, tier, MAX(at) FROM autonomy_desires
           WHERE bot=? AND source=? GROUP BY topic, tier""",
        (bot, OUTCOME_SOURCE),
    ).fetchall()

    penalties = {topic: count * 2 for topic, kind, count in outcomes_14d if kind == "rejected"}
    released = {topic for topic, kind, _ in outcomes_14d if kind == "released"}
    ever_closed_or_rejected = {topic for topic, kind, _ in all_outcomes if kind in ("released", "rejected", "deferred")}

    proposal_map = {}
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='autonomy_desire_proposals'").fetchone():
        for row in list_proposals(db, bot, include_resolved=True):
            proposal_map[row["capability_key"]] = row

    scored = _score_votes(recent_rows)

    # Retain unresolved important wishes (>= 2.0) beyond the 30-day window with bounded decay,
    # while allowing rejected/deferred/released wishes to expire naturally after 30 days.
    older_rows = db.execute(
        """SELECT topic,source,actor,tier,day,at FROM autonomy_desires
           WHERE bot=? AND source!=? AND day<? ORDER BY day ASC, at ASC""",
        (bot, OUTCOME_SOURCE, cutoff_day),
    ).fetchall()
    if older_rows:
        older_scored = _score_votes(older_rows)
        now_day = int(now // DAY)
        for topic, data in older_scored.items():
            if topic in scored or topic in released or topic in ever_closed_or_rejected:
                continue
            prop = proposal_map.get(topic)
            if prop and prop.get("status") in ("rejected", "released", "merged", "deferred"):
                continue
            if data["score"] < RETENTION_THRESHOLD:
                continue
            months_overdue = max(1, (now_day - data["latest_day"] - 29) // 30 + 1)
            decayed = max(RETENTION_THRESHOLD, round(data["score"] * (0.9 ** min(6, months_overdue)), 2))
            scored[topic] = {
                "score": decayed,
                "signals": data["signals"],
                "latest_day": data["latest_day"],
                "retained_beyond_window": True,
            }

    records = []
    for topic, data in scored.items():
        if topic in released:
            continue
        prop = proposal_map.get(topic)
        if prop and prop.get("status") in ("merged", "deferred", "released"):
            continue
        final_score = round(data["score"] - penalties.get(topic, 0), 2)
        entry = {
            "key": topic,
            "title": topic_title(topic),
            "score": final_score,
            "signals": list(data["signals"].values()),
        }
        if prop:
            entry["proposal_id"] = prop["proposal_id"]
            entry["category"] = prop["category"]
            entry["status"] = prop["status"]
            entry["evidence_count"] = prop["evidence_count"]
            entry["novelty_score"] = prop["novelty_score"]
            entry["risk_level"] = prop["risk_level"]
        if data.get("retained_beyond_window"):
            entry["retained_unresolved"] = True
        records.append(entry)

    return sorted(records, key=lambda x: (-x["score"], x["key"]))[:limit]


def prune_desires(db, now):
    """Prune expired low-score or closed desires while preserving unresolved important wishes (>= 2.0)."""
    cutoff_day = int(now // DAY) - 29
    # Identify unresolved important topics to preserve.
    protected = set()
    closed = {
        (bot, topic)
        for bot, topic, kind in db.execute(
            "SELECT DISTINCT bot, topic, tier FROM autonomy_desires WHERE source=? AND tier IN ('released','rejected','deferred')",
            (OUTCOME_SOURCE,),
        ).fetchall()
    }
    by_bot = {}
    for row in db.execute(
        "SELECT bot,topic,source,actor,tier,day,at FROM autonomy_desires WHERE source!=? ORDER BY day ASC, at ASC",
        (OUTCOME_SOURCE,),
    ).fetchall():
        by_bot.setdefault(row[0], []).append(row[1:])
    for bot, bot_rows in by_bot.items():
        for topic, data in _score_votes(bot_rows).items():
            if data["score"] >= RETENTION_THRESHOLD and (bot, topic) not in closed:
                protected.add((bot, topic))

    # Delete stale outcome records > 14d (except if needed? outcome 14d window matches existing behavior).
    db.execute("DELETE FROM autonomy_desires WHERE source=? AND at<?", (OUTCOME_SOURCE, now - 14 * DAY))
    old_topics = db.execute(
        "SELECT DISTINCT bot, topic FROM autonomy_desires WHERE source!=? AND day<?",
        (OUTCOME_SOURCE, cutoff_day),
    ).fetchall()
    for bot, topic in old_topics:
        if (bot, topic) not in protected:
            db.execute(
                "DELETE FROM autonomy_desires WHERE bot=? AND topic=? AND source!=? AND day<?",
                (bot, topic, OUTCOME_SOURCE, cutoff_day),
            )
