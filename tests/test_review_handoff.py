import asyncio
import os
import signal
import sqlite3
import subprocess
import sys
from unittest.mock import AsyncMock

import pytest

from gmn_autonomy import ActiveLearningRuntime, HostEvent
from gmn_autonomy.social import plain
from gmn_autonomy.v3 import retain


def test_validate_full_quote_before_clipping(tmp_path):
    async def run():
        rt = await ActiveLearningRuntime.open(tmp_path / "a.db", AsyncMock())
        store = rt.social.memory
        prefix = "I saw " + "a" * 114
        for i, (tail, quote_tail, valid) in enumerate([
            (" real", " real", True), (" real", " invented", False),
            (" password", " password", False), ("", "", True),
        ], 2):
            scope = (1, "private", i)
            await retain(store, scope, i, [(prefix + tail, "ok")], 100,
                         {"episode": prefix + quote_tail}, plain)
            rows = store.recall(scope, 101)
            assert [r[1] for r in rows] == ([prefix] if valid else [])
        await retain(store, (1, "group", 7), 2, [("today we played games", "ok")],
                     100, {"episode": "we played games elsewhere"}, plain)
        assert not any(r[0] == "group_only" for r in store.recall((1, "group", 7), 101))
    asyncio.run(run())


def test_one_shot_boundaries_and_revocation(tmp_path):
    async def run():
        path, model, now = tmp_path / "b.db", AsyncMock(), 1000
        async def start():
            return await ActiveLearningRuntime.open(path, model, clock=lambda: now)
        rt = await start()
        for i in range(2, 10):
            msg = "keep this private" if i == 6 else "ordinary message"
            rt.social.observe(HostEvent(1, i, 8, True, msg), "answer", learn=True)
        now += 121
        rt.social.observe(HostEvent(1, 2, 8, True, "new topic"), "ok", learn=True)
        rt.social.observe(HostEvent(1, 3, None, True, "private text"), "ok", learn=True)
        assert rt.checkpoint_reviews() == 9
        rt.social.memory.forget((1, "group", 8), 3)
        rt.social.memory.set_learning((1, "group", 8), 4, False)
        rt.social.memory.set_learning((1, "group", 8), 4, True)
        with sqlite3.connect(path) as db:
            assert all(b"ordinary" not in b for b, in db.execute("SELECT payload FROM social_review_handoff"))
            db.execute("INSERT INTO social_permissions_v3 VALUES(1,'group',0,5,0)")
            db.execute("UPDATE social_review_handoff SET owner=7 WHERE speaker=7")
            db.execute("UPDATE social_review_handoff SET payload=x'00' WHERE speaker=8")
        now += 1
        rt = await start()
        assert set(rt.social.sessions) == {((1, "group", 8), 2), ((1, "group", 8), 9),
                                           ((1, "private", 3), 3)}
        assert len(rt.social.ready) == 1 and rt.social.ready[0][1][0] == 1000
        assert not (await start()).social.sessions
        assert rt.checkpoint_reviews() == 4
        now += 1201
        rt = await start()
        assert not rt.social.ready and not rt.social.sessions
        with sqlite3.connect(path) as db:
            db.execute("BEGIN IMMEDIATE")
            assert rt.checkpoint_reviews() == 0
        model.assert_not_called()
    asyncio.run(run())


@pytest.mark.skipif(os.name != "posix", reason="POSIX SIGTERM semantics")
def test_real_sigterm(tmp_path):
    path = tmp_path / "signal.db"
    source = """
import asyncio, os, signal, sys
from pathlib import Path
from gmn_autonomy import ActiveLearningRuntime, HostEvent
async def no_model(*args, **kwargs):
    os._exit(9)
async def run():
    rt = await ActiveLearningRuntime.open(Path(sys.argv[1]), no_model, handle_sigterm=True)
    rt.social.observe(HostEvent(1,2,None,True,'I saw a cat'), 'Nice!', learn=True)
    os.kill(os.getpid(), signal.SIGTERM)
    await asyncio.Event().wait()
asyncio.run(run())
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    result = subprocess.run([sys.executable, "-c", source, str(path)], timeout=8, env=env)
    assert result.returncode == -signal.SIGTERM
    rt = asyncio.run(ActiveLearningRuntime.open(path, AsyncMock(), handle_sigterm=False))
    assert len(rt.social.sessions) == 1
