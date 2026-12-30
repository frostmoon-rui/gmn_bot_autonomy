"""Transport-independent voice policy. The host owns consent and delivery."""
import random
import re
import time

_PROFILES = {
    "normal": ("+14%", "+4Hz", "+0%"),
    "heated": ("+23%", "+9Hz", "+6%"),
    "joy": ("+21%", "+13Hz", "+4%"),
    "surprise": ("+12%", "+16Hz", "+3%"),
    "soft": ("+2%", "-2Hz", "-6%"),
}
_CUES = {
    "soft": r"take your time|here for you|sending hugs|sorry for your loss|\u6162\u6162\u6765|\u62b1\u62b1|\u8f9b\u82e6\u4e86",
    "heated": r"i'm mad|i'm furious|enough already|cut it out|\u6c14\u6b7b\u6211\u4e86|\u592a\u8fc7\u5206\u4e86|\u53d7\u591f\u4e86",
    "joy": r"we did it|so excited|hooray|hahaha|\u592a\u597d\u4e86|\u592a\u68d2\u4e86|\u6210\u529f\u4e86|\u597d\u5f00\u5fc3|\u54c8\u54c8\u54c8",
    "surprise": r"no way[!?]|oh wow|what[!?]{2}|\u4e0d\u4f1a\u5427|\u5929\u54ea|\u7adf\u7136|\u554a\uff1f",
}
_QUIET = r"text only|no voice|no audio|don't speak|\u522b\u53d1\u8bed\u97f3|\u4e0d\u8981\u8bed\u97f3|\u53d1\u6587\u5b57"


def emotion(text, cues=None):
    for mood, pattern in (cues or _CUES).items():
        if mood in _PROFILES and re.search(pattern, text, re.I):
            return mood
    return "normal"


def prosody(mood):
    return _PROFILES.get(mood, _PROFILES["normal"])


def suitable(text, limit):
    return bool(2 <= len(text) <= limit and not re.search(
        r"http|www\.|[<>@#\[\]`]|\d{6,}|\b\w+://", text, re.I))


def should_send_outreach_voice(text, *, rng=None, rate=0.45):
    if not suitable((text or "").strip(), 120):
        return False
    return rate >= 1 or (rate > 0 and (rng or random).random() < rate)


def reserve(deliveries, kind, target, text, *, outreach=False, request="",
            cues=None, quiet=_QUIET, mood=None, clock=time.monotonic):
    """Reserve before awaiting synthesis. Use one mapping for both channels."""
    if kind not in ("group", "private") or not target:
        return False
    if not suitable(text, 120 if outreach else 90) or re.search(quiet, request or "", re.I):
        return False
    if not outreach and (mood or emotion(text, cues)) not in ("heated", "joy", "surprise"):
        return False
    now = clock()
    for key in list(deliveries):
        if deliveries[key] <= now:
            del deliveries[key]
    key = (kind, str(target))
    if key in deliveries:
        return False
    deliveries[key] = now + (180 if kind == "group" else 60)
    return True


class Expression:
    """Track only recent tone, never conversation text."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.recent = {}

    def choose(self, key, scores, *, passive=False, warmth=0, resistance=0):
        now = self.clock()
        previous, at = self.recent.pop(key, (None, now))
        if scores["avoid"] >= .50 or resistance >= 2:
            return None
        mood = max(("heated", "joy", "surprise"), key=scores.get)
        strength = min(scores[mood], scores["spoken"])
        if strength < .45:
            return None
        if len(self.recent) >= 512:
            self.recent.pop(next(iter(self.recent)))
        self.recent[key] = mood, now
        lift = .12 * max(0, 1 - (now - at) / 90) if previous == mood else 0
        threshold = (.72 if passive else .62) + .09 * resistance - .01 * min(4, warmth)
        return mood if strength + lift >= threshold else None
