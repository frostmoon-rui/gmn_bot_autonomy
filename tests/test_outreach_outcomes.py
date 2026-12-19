"""Regression tests for post-trigger outreach outcome feedback tracking."""
from datetime import datetime
from pathlib import Path

from gmn_autonomy.infra.memory_v3 import BEIJING, MemoryStore, Outreach
from gmn_autonomy.infra.social_storage import SocialStore
from gmn_autonomy.infra.storage import EpisodeStore


def test_outreach_outcomes_track_sent_positive_stopped_and_rollback(tmp_path: Path):
    episodes = EpisodeStore(tmp_path / "outcomes.sqlite3")
    SocialStore(episodes)
    store = MemoryStore(episodes)
    t0 = datetime(2026, 12, 19, 10, 0, tzinfo=BEIJING).timestamp()
    day_iso = "2026-12-19"
    scope = (1, "private", 2)

    store.contact(scope, t0 - 3600, consent=1)
    token1 = store.claim(Outreach(1, "private", 2, "icebreaker", "cats"), t0, 100)
    assert token1
    store.confirm_outreach(1, token1, t0, 100)
    store.contact(scope, t0 + 120, positive=True)

    token2 = store.claim(Outreach(1, "group", 9, "icebreaker", "games"), t0 + 4 * 3600, 100)
    assert token2
    store.rollback_outreach(1, token2, t0 + 4 * 3600 + 5)

    store.contact(scope, t0 + 5 * 3600, consent=-1)
    summary = store.outcome_summary(1, day_iso)
    assert summary == {
        "sent": 1,
        "replied": 0,
        "positive": 1,
        "stopped": 1,
        "rolled_back": 1,
    }
