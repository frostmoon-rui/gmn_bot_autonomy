"""Anonymous, bounded observability counters for autonomy review, discovery and evolution."""
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json

from .storage import retry_write

DAY = 86400
BEIJING = timezone(timedelta(hours=8))

TELEMETRY_SCHEMA = """
CREATE TABLE IF NOT EXISTS autonomy_telemetry_daily(
    bot INTEGER NOT NULL,
    day TEXT NOT NULL,
    metric TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT '',
    count INTEGER NOT NULL DEFAULT 0,
    updated REAL NOT NULL,
    PRIMARY KEY(bot, day, metric, detail)
);
CREATE INDEX IF NOT EXISTS telemetry_day_idx ON autonomy_telemetry_daily(bot, day);
"""

# Strict allowlist of anonymous metric names (never store chat content or user IDs).
ALLOWED_METRICS = frozenset({
    "observe_accepted",
    "observe_dropped",
    "review_degraded",
    "memory_filtered",
    "review_attempted",
    "review_succeeded",
    "review_failed",
    "review_skipped",
    "desire_candidate",
    "desire_accepted",
    "desire_merged",
    "desire_rejected",
    "desire_filtered",
    "desire_resolved",
    "privacy_audit_passed",
    "privacy_audit_rejected",
    "github_sync_ok",
    "github_sync_failed",
    "role_call",
    "role_error",
    "dev_stage",
})


def _day_iso(now):
    return datetime.fromtimestamp(float(now), BEIJING).strftime("%Y-%m-%d")


def _clean_detail(detail):
    if not isinstance(detail, str):
        return ""
    cleaned = "".join(ch for ch in detail.strip().lower() if (ch.isascii() and ch.isalnum()) or ch in ("_", "-", ":"))
    return cleaned[:48]


def ensure_telemetry_schema(db):
    db.executescript(TELEMETRY_SCHEMA)


def record_metric(db, bot, now, metric, detail="", delta=1):
    """Increment one anonymous counter inside an existing transaction."""
    if metric not in ALLOWED_METRICS or not isinstance(delta, int) or delta <= 0:
        return
    ensure_telemetry_schema(db)
    day = _day_iso(now)
    key_detail = _clean_detail(detail)
    if metric == "memory_filtered" and key_detail not in {
        "sensitive", "private", "topic", "group_context", "ungrounded",
        "ownership", "no_episode", "disabled", "capacity",
    }:
        key_detail = "unknown"
    db.execute(
        """INSERT INTO autonomy_telemetry_daily(bot, day, metric, detail, count, updated)
           VALUES(?, ?, ?, ?, ?, ?)
           ON CONFLICT(bot, day, metric, detail)
           DO UPDATE SET count=count+excluded.count, updated=excluded.updated""",
        (int(bot), day, metric, key_detail, int(delta), float(now)),
    )


def summarize_day(db, bot, day_iso):
    """Return a structured anonymous summary for one UTC+8 calendar day."""
    exists = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='autonomy_telemetry_daily'"
    ).fetchone()
    summary = {
        "day": day_iso,
        "observed": {"total": 0, "by_kind": {}},
        "dropped": {"total": 0, "by_reason": {}},
        "reviews": {
            "attempted": 0,
            "succeeded": 0,
            "failed": 0,
            "skipped": 0,
            "review_degraded": {},
            "memory_filtered": {},
            "failure_reasons": {},
            "skip_reasons": {},
        },
        "desires": {
            "candidates": 0,
            "accepted": 0,
            "merged": 0,
            "rejected": 0,
            "filtered": 0,
            "resolved": 0,
            "filter_reasons": {},
        },
        "privacy_audit": {"passed": 0, "rejected": 0, "reasons": {}},
        "github_sync": {"ok": 0, "failed": 0, "success_rate": None},
        "roles": {"calls": {}, "errors": {}},
        "dev_stage": "",
    }
    if not exists:
        return summary
    rows = db.execute(
        """SELECT metric, detail, count, updated FROM autonomy_telemetry_daily
           WHERE bot=? AND day=? ORDER BY updated DESC""",
        (int(bot), day_iso),
    ).fetchall()
    latest_stage_at = -1.0
    for metric, detail, count, updated in rows:
        count = int(count)
        if metric == "observe_accepted":
            summary["observed"]["total"] += count
            if detail:
                summary["observed"]["by_kind"][detail] = summary["observed"]["by_kind"].get(detail, 0) + count
        elif metric == "observe_dropped":
            summary["dropped"]["total"] += count
            if detail:
                summary["dropped"]["by_reason"][detail] = summary["dropped"]["by_reason"].get(detail, 0) + count
        elif metric in ("review_degraded", "memory_filtered"):
            counts = summary["reviews"][metric]
            counts[detail] = counts.get(detail, 0) + count
        elif metric == "review_attempted":
            summary["reviews"]["attempted"] += count
        elif metric == "review_succeeded":
            summary["reviews"]["succeeded"] += count
        elif metric == "review_failed":
            summary["reviews"]["failed"] += count
            key = detail or "unknown"
            summary["reviews"]["failure_reasons"][key] = summary["reviews"]["failure_reasons"].get(key, 0) + count
        elif metric == "review_skipped":
            summary["reviews"]["skipped"] += count
            key = detail or "unknown"
            summary["reviews"]["skip_reasons"][key] = summary["reviews"]["skip_reasons"].get(key, 0) + count
        elif metric == "desire_candidate":
            summary["desires"]["candidates"] += count
        elif metric == "desire_accepted":
            summary["desires"]["accepted"] += count
        elif metric == "desire_merged":
            summary["desires"]["merged"] += count
        elif metric == "desire_rejected":
            summary["desires"]["rejected"] += count
        elif metric == "desire_filtered":
            summary["desires"]["filtered"] += count
            key = detail or "unknown"
            summary["desires"]["filter_reasons"][key] = summary["desires"]["filter_reasons"].get(key, 0) + count
        elif metric == "desire_resolved":
            summary["desires"]["resolved"] += count
        elif metric == "privacy_audit_passed":
            summary["privacy_audit"]["passed"] += count
        elif metric == "privacy_audit_rejected":
            summary["privacy_audit"]["rejected"] += count
            key = detail or "unknown"
            summary["privacy_audit"]["reasons"][key] = summary["privacy_audit"]["reasons"].get(key, 0) + count
        elif metric == "github_sync_ok":
            summary["github_sync"]["ok"] += count
        elif metric == "github_sync_failed":
            summary["github_sync"]["failed"] += count
        elif metric == "role_call":
            key = detail or "unknown"
            summary["roles"]["calls"][key] = summary["roles"]["calls"].get(key, 0) + count
        elif metric == "role_error":
            key = detail or "unknown"
            summary["roles"]["errors"][key] = summary["roles"]["errors"].get(key, 0) + count
        elif metric == "dev_stage" and updated >= latest_stage_at:
            latest_stage_at = float(updated)
            summary["dev_stage"] = detail
    total_sync = summary["github_sync"]["ok"] + summary["github_sync"]["failed"]
    if total_sync > 0:
        summary["github_sync"]["success_rate"] = round(summary["github_sync"]["ok"] / total_sync, 3)
    return summary


def prune_telemetry(db, now, retain_days=60):
    exists = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='autonomy_telemetry_daily'"
    ).fetchone()
    if not exists:
        return 0
    cutoff = float(now) - retain_days * DAY
    return db.execute("DELETE FROM autonomy_telemetry_daily WHERE updated < ?", (cutoff,)).rowcount


class TelemetryStore:
    def __init__(self, store):
        self.store = store

    @retry_write
    def increment(self, bot, now, metric, detail="", delta=1):
        if metric not in ALLOWED_METRICS:
            return
        with closing(self.store.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            record_metric(db, bot, now, metric, detail=detail, delta=delta)

    def day_summary(self, bot, day_iso):
        with closing(self.store.connect()) as db:
            return summarize_day(db, bot, day_iso)

    def snapshot_json(self, bot, day_iso):
        return json.dumps(self.day_summary(bot, day_iso), ensure_ascii=False, sort_keys=True)
