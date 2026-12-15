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
    "soft": r"take your time|here for you|sending hugs|sorry for your loss",
    "heated": r"i'm mad|i'm furious|enough already|cut it out",
    "joy": r"we did it|so excited|hooray|hahaha",
    "surprise": r"no way[!?]|oh wow|what[!?]{2}",
}
_QUIET = r"text only|no voice|no audio|don't speak"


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
            cues=None, quiet=_QUIET, clock=time.monotonic):
    """Reserve before awaiting synthesis. Use one mapping for both channels."""
    if kind not in ("group", "private") or not target:
        return False
    if not suitable(text, 120 if outreach else 90) or re.search(quiet, request or "", re.I):
        return False
    if not outreach and emotion(text, cues) not in ("heated", "joy", "surprise"):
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
