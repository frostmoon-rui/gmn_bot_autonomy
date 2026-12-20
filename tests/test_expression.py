from gmn_autonomy.voice import Expression, reserve


def test_buildup_decay_and_boundaries():
    now = [0]
    engine = Expression(lambda: now[0])
    scores = dict(heated=.55, joy=.1, surprise=.1, spoken=.9, avoid=.1)
    assert not engine.choose((1, 1), scores)
    assert not engine.choose((2, 1), scores)
    now[0] += 10
    assert engine.choose((1, 1), scores) == "heated"
    now[0] += 95
    assert not engine.choose((1, 1), scores)
    assert not engine.choose((1, 1), scores, passive=True)
    assert not engine.choose((1, 1), dict(scores, avoid=.9))
    assert not engine.choose((1, 1), dict(scores, heated=1), resistance=2)
    assert engine.choose((1, 1), dict(scores, heated=.80, spoken=.80), passive=True)
    assert engine.choose((3, 1), dict(scores, heated=.59), warmth=4)
    slots = {}
    assert reserve(slots, "group", 1, "That was close", mood="surprise")
    assert not reserve(slots, "group", 1, "Another", mood="joy")
    assert not reserve(slots, "group", 2, "https://example.org", mood="joy")
