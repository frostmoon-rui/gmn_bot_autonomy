"""Context-driven expression policy, technical-safe anti-template guard and adaptive feedback profile."""
from collections import deque
from dataclasses import dataclass
import re

from .conversation import HELP, PLAY, SARCASM, SERIOUS
from .rapport import SUBDUED

EXPRESSION_MODES = frozenset({
    "silence",
    "ack",
    "reply",
    "deep_reply",
    "ask",
    "react",
    "voice",
    "tool",
    "close",
})

# Detect technical / structured content that must NEVER be stripped or truncated by casual scrubbers.
_TECHNICAL_CONTENT = re.compile(
    r"```|`|Traceback \(most recent call last\)|^\s*(?:def |class |import |from \S+ import |SELECT |CREATE TABLE |\$ |git |pip |python3? |pytest |curl |docker |systemctl )|"
    r"\b(?:HTTP [1-5]\d\d|JSON|SQLite|UTF-8|regex|stack trace|exit code|async def|traceback|exception|stdout|stderr)\b|"
    r"--[a-z][a-z0-9-]+|\b[a-z_]+\.[a-z_]+\([^)]*\)",
    re.M,
)

# Detect when another group member already answered a question in recent turns.
_ANSWER_CUES = re.compile(
    r"\b(?:you can|try |it's |it is |because |the answer is|fixed it|already solved|go to |use )\b|"
    r"\u53ef\u4ee5\u7528|\u662f\u56e0\u4e3a|\u89e3\u51b3\u4e86|\u5df2\u7ecf\u597d\u4e86|\u7b54\u6848\u662f|\u76f4\u63a5\u7528|\u53bb\u770b",
    re.I,
)
_QUESTION_LIKE = re.compile(r"[?\uFF1F]|\b(?:how|why|what|where|which|anyone know)\b|\u600e\u4e48|\u4e3a\u4ec0\u4e48|\u6709\u4eba\u77e5\u9053", re.I)
_CLOSING_CUES = re.compile(
    r"\b(?:gotta go|good night|talk later|bye|see ya|nvm|never mind|all good now|got it thanks)\b|"
    r"\u665a\u5b89|\u5148\u5fd9\u4e86|\u56de\u5934\u804a|\u62dc\u62dc|\u884c\u5427|\u597d\u7684\u8c22\u8c22|\u6ca1\u4e8b\u4e86",
    re.I,
)
_CONTINUED_SHARING = re.compile(
    r"\b(?:also|and then|by the way|btw|guess what|actually|another thing)\b|"
    r"\u5bf9\u4e86|\u800c\u4e14|\u7136\u540e|\u987a\u4fbf|\u8fd8\u6709|\u4f60\u731c",
    re.I,
)
_ANNOYED = re.compile(
    r"\b(?:annoying|shut up|stop talking|too noisy|so robotic|like customer service|stop repeating|quiet)\b|"
    r"\u597d\u70e6|\u522b\u8bf4\u4e86|\u95ed\u5634|\u592a\u5435|\u50cf\u5ba2\u670d|\u592a\u673a\u68b0|\u522b\u5570\u55e6|\u522b\u63d2\u5634",
    re.I,
)
_CORRECTION = re.compile(
    r"\b(?:that's wrong|you misunderstood|not what i meant|wrong answer|no, actually|you got it wrong|you forgot)\b|"
    r"\u8bf4\u9519\u4e86|\u7406\u89e3\u9519\u4e86|\u4e0d\u662f\u8fd9\u4e2a\u610f\u601d|\u4f60\u8bb0\u9519\u4e86|\u4e0d\u5bf9|\u9519\u4e86",
    re.I,
)
_POSITIVE = re.compile(
    r"\b(?:thanks|thank you|haha|nice|awesome|helpful|love that|spot on|exactly)\b|"
    r"\u8c22\u8c22|\u592a\u597d\u4e86|\u54c8\u54c8|\u5e2e\u5927\u5fd9|\u6709\u610f\u601d|\u7b11\u6b7b|\u5bf9\u5bf9\u5bf9",
    re.I,
)
_ASKED_BRIEF = re.compile(
    r"\b(?:too long|too wordy|shorter|keep it brief|tl;dr|one sentence)\b|"
    r"\u592a\u957f|\u77ed\u4e00\u70b9|\u7b80\u77ed|\u4e00\u53e5\u8bdd|\u522b\u5199\u90a3\u4e48\u957f",
    re.I,
)
_ASKED_STOP = re.compile(
    r"\b(?:stop asking|stop replying|leave me alone|no more|enough)\b|"
    r"\u522b\u95ee\u4e86|\u522b\u56de\u4e86|\u4e0d\u7528\u56de\u4e86|\u505c\u4e0b",
    re.I,
)

# Template / customer-service / repetitive-habit scrubbers (casual chat only).
_CANNED_ENDINGS = re.compile(
    r"(?:\s*(?:Hope that helps|Let me know if you need anything else|Feel free to ask|Is there anything else I can help you with|"
    r"What do you think|How does that sound|Would you like to know more)[!?.\s]*$|"
    r"\s*(?:\u5e0c\u671b\u8fd9\u5bf9\u4f60\u6709\u5e2e\u52a9|\u5982\u679c\u6709\u4efb\u4f55\u95ee\u9898\u968f\u65f6\u544a\u8bc9\u6211|"
    r"\u8fd8\u6709\u4ec0\u4e48\u6211\u53ef\u4ee5\u5e2e\u4f60\u7684\u5417|\u4f60\u89c9\u5f97\u5462|\u4f60\u600e\u4e48\u770b)[!?。？！\s]*$)",
    re.I,
)
_OVER_APOLOGY = re.compile(
    r"^(?:(?:I'?m |I am )?(?:so |really |very |truly )?sorry[,.!\s]+){2,}|"
    r"^(?:(?:\u975e\u5e38|\u5b9e\u5728|\u771f\u7684)?(?:\u62b1\u6b49|\u5bf9\u4e0d\u8d77)[，,！!\s]*){2,}",
    re.I,
)
_MEOW_TAIL = re.compile(r"(?:[，,\s]*(?:meow|nya|~?\u55b5~?))[!！。.~～\s]*$", re.I)


def is_technical_content(text):
    """Return True when text contains code, commands, stack traces, flags or structured tech content."""
    if not isinstance(text, str) or not text:
        return False
    return bool(_TECHNICAL_CONTENT.search(text))


@dataclass(frozen=True, slots=True)
class AdaptiveProfile:
    verbosity: str          # brief | balanced | detailed
    proactivity: float      # 0.0..1.0
    voice_affinity: float   # 0.0..1.0
    humor_level: float      # 0.0..1.0
    pacing: str             # calm | normal | lively


@dataclass(frozen=True, slots=True)
class ExpressionDecision:
    action: str             # compatible host action: reply | ack | silence | privacy
    mode: str               # one of EXPRESSION_MODES
    bubble_limit: int | None
    voice_suggested: bool
    avoid_question: bool
    guidance: tuple[str, ...]
    factors: dict


def derive_adaptive_profile(profile, feedback_counts):
    """Adjust verbosity, proactivity, voice affinity and humor from long-term anonymous outcomes."""
    pos = (
        feedback_counts.get("natural_followup", 0)
        + feedback_counts.get("continued_sharing", 0)
        + feedback_counts.get("positive_reaction", 0)
    )
    neg = (
        feedback_counts.get("annoyed", 0) * 2
        + feedback_counts.get("asked_stop", 0) * 2
        + feedback_counts.get("asked_brief", 0)
        + feedback_counts.get("correction", 0)
    )
    # Silence is ambiguous and intentionally excluded from negative penalties.
    warmth = int(profile.get("warmth", 0))
    verbosity = profile.get("style", "balanced")
    if feedback_counts.get("asked_brief", 0) >= 2:
        verbosity = "brief"
    proactivity = max(0.15, min(0.9, 0.45 + 0.06 * warmth + 0.04 * min(5, pos) - 0.12 * min(5, neg)))
    voice_affinity = max(0.1, min(0.85, 0.35 + 0.05 * warmth + 0.03 * min(5, pos) - 0.15 * feedback_counts.get("annoyed", 0)))
    humor = max(0.15, min(0.9, 0.5 + 0.05 * warmth - 0.15 * feedback_counts.get("annoyed", 0) - 0.1 * feedback_counts.get("correction", 0)))
    pacing = "calm" if neg > pos or profile.get("room") == "quiet" else ("lively" if pos >= 3 and warmth >= 3 else "normal")
    return AdaptiveProfile(verbosity, round(proactivity, 2), round(voice_affinity, 2), round(humor, 2), pacing)


def classify_feedback_signals(turns):
    """Extract anonymous outcome signals from a finished exchange. Silence is ambiguous, not negative."""
    if not turns:
        return ()
    if len(turns) == 1:
        user = turns[0][0]
        signals = []
        if _ANNOYED.search(user):
            signals.append("annoyed")
        if _ASKED_BRIEF.search(user):
            signals.append("asked_brief")
        if _ASKED_STOP.search(user):
            signals.append("asked_stop")
        if _CORRECTION.search(user):
            signals.append("correction")
        if not signals:
            signals.append("ambiguous_silence")
        return tuple(dict.fromkeys(signals))

    signals = []
    for user, _ in turns[1:]:
        if _ANNOYED.search(user):
            signals.append("annoyed")
        if _ASKED_BRIEF.search(user):
            signals.append("asked_brief")
        if _ASKED_STOP.search(user):
            signals.append("asked_stop")
        if _CORRECTION.search(user):
            signals.append("correction")
        if _POSITIVE.search(user):
            signals.append("positive_reaction")
        if _CLOSING_CUES.search(user):
            signals.append("natural_close")
        elif _CONTINUED_SHARING.search(user) or len(user) >= 45:
            signals.append("continued_sharing")
        elif len(user.strip()) >= 4 and not _ANNOYED.search(user) and not _ASKED_STOP.search(user):
            signals.append("natural_followup")
    return tuple(dict.fromkeys(signals)) or ("ambiguous_silence",)


def already_answered(text, recent):
    """Check whether another member in recent group turns already answered the question."""
    if not recent or len(recent) < 2:
        return False
    prev_question = any(_QUESTION_LIKE.search(line) for line in recent[:-1])
    last_answer = bool(_ANSWER_CUES.search(recent[-1]))
    return prev_question and last_answer and not _QUESTION_LIKE.search(text)


def decide_expression(
    *,
    text,
    mood,
    phase_name,
    cue,
    turns,
    recent,
    group,
    passive,
    profile,
    feedback_counts,
    bot_recent_count=0,
    habit_notes=(),
):
    """Synthesize contextual factors into a concrete expression mode and prompt guidance."""
    adaptive = derive_adaptive_profile(profile, feedback_counts)
    technical = bool(is_technical_content(text) or SERIOUS.search(text))
    serious = bool(technical or HELP.search(text) or mood in {"conflict", "help"})
    playful = bool(PLAY.search(text) or SARCASM.search(text) or mood == "banter")
    closing = bool(cue in {"close", "ease"} or _CLOSING_CUES.search(text))
    answered_by_other = group and passive and already_answered(text, recent)
    spoke_too_much = bot_recent_count >= (2 if group else 4)

    factors = {
        "mood": mood,
        "phase": phase_name,
        "cue": cue or "none",
        "technical": technical,
        "serious": serious,
        "playful": playful,
        "closing": closing,
        "already_answered": answered_by_other,
        "spoke_too_much": spoke_too_much,
        "warmth": int(profile.get("warmth", 0)),
        "adaptive_verbosity": adaptive.verbosity,
        "adaptive_proactivity": adaptive.proactivity,
    }

    if passive and (answered_by_other or (spoke_too_much and adaptive.proactivity < 0.65) or closing):
        return ExpressionDecision("silence", "silence", 1, False, True, (), factors)

    guidance = []
    voice_suggested = False
    avoid_question = False
    bubble_limit = None

    if closing:
        mode = "close"
        action = "ack" if passive else "reply"
        bubble_limit = 1
        avoid_question = True
        guidance.append("Wrap up naturally in a few warm words without opening a new topic or asking a question.")
    elif passive:
        mode = "ack" if mood in {"banter", "busy"} or spoke_too_much else "react"
        action = "ack" if mood in {"banter", "busy"} else "reply"
        bubble_limit = 1
        avoid_question = True
        guidance.append("Chime in lightly like a group member. One natural line is enough.")
    elif serious:
        mode = "deep_reply" if (technical or adaptive.verbosity == "detailed" or len(text) > 100) else "reply"
        action = "reply"
        guidance.append("Give a complete, accurate technical or serious answer. Preserve code, steps and details; skip forced cuteness.")
    elif cue == "repair":
        mode = "reply"
        action = "reply"
        avoid_question = True
        guidance.append("Acknowledge the mistake briefly once, fix the point directly, and avoid over-apologizing.")
    elif cue == "listen":
        mode = "reply"
        action = "reply"
        avoid_question = True
        guidance.append("Stay present with their concrete words; avoid empty reassurance, lectures or rapid-fire questions.")
    elif cue == "celebrate":
        mode = "voice" if adaptive.voice_affinity >= 0.45 and not group else "reply"
        action = "reply"
        voice_suggested = adaptive.voice_affinity >= 0.45
        guidance.append("Share the excitement genuinely without turning it into advice.")
    elif playful:
        mode = "reply"
        action = "reply"
        if adaptive.humor_level >= 0.45:
            guidance.append("Read the joke or irony accurately; add a fresh, light response rather than echoing the same line.")
        else:
            guidance.append("Keep the banter understated and grounded.")
    else:
        mode = "reply"
        action = "reply"
        if adaptive.verbosity == "brief" or spoke_too_much:
            bubble_limit = 1
            guidance.append("Keep it compact and natural; you have been talkative recently.")
        elif adaptive.verbosity == "detailed":
            mode = "deep_reply"
            guidance.append("Give a clear, thorough response without customer-service formatting.")

    if not technical and len(turns) >= 2 and all(re.search(r"[?\uFF1F]\s*$", reply or "") for _, reply in turns[-2:]):
        avoid_question = True
        guidance.append("Do not end this reply with another question.")
    if avoid_question:
        guidance.append("Avoid tacking a trailing question onto the end.")
    for note in habit_notes:
        guidance.append(note)
    guidance.append(
        "Never fabricate real-world experiences, offline actions or nonexistent memories. "
        "It is fine to express mild preferences, curiosity or polite refusal."
    )
    return ExpressionDecision(action, mode, bubble_limit, voice_suggested, avoid_question, tuple(dict.fromkeys(guidance)), factors)


class AntiTemplateGuard:
    """Track anonymous structural habits per scope (never chat text) to suppress repetitive phrasing."""

    def __init__(self, *, max_scopes=128):
        self.max_scopes = max_scopes
        self.history = {}

    def _entry(self, key):
        buf = self.history.get(key)
        if buf is None:
            if len(self.history) >= self.max_scopes:
                self.history.pop(next(iter(self.history)))
            buf = deque(maxlen=6)
            self.history[key] = buf
        return buf

    @staticmethod
    def _fingerprint(text):
        clean = " ".join((text or "").split())
        words = clean.split()
        opener = " ".join(words[:2]).lower()[:20] if words else clean[:6].lower()
        has_meow = bool(re.search(r"\bmeow\b|\u55b5", clean, re.I))
        ends_question = bool(re.search(r"[?\uFF1F]\s*$", clean))
        return {"opener": opener, "meow": has_meow, "question": ends_question}

    def note_reply(self, scope_key, reply_text):
        if not reply_text:
            return
        self._entry(scope_key).append(self._fingerprint(reply_text))

    def bot_recent_count(self, scope_key):
        return len(self.history.get(scope_key, ()))

    def notes_for(self, scope_key):
        buf = self.history.get(scope_key)
        if not buf:
            return ()
        notes = []
        recent = list(buf)[-3:]
        if sum(1 for item in recent if item["meow"]) >= 2:
            notes.append("Skip 'meow' or cat catchphrases in this turn to avoid sounding repetitive.")
        if sum(1 for item in recent if item["question"]) >= 2:
            notes.append("Avoid ending with a question; you asked questions in the last two turns.")
        openers = [item["opener"] for item in recent if item["opener"]]
        if len(openers) >= 2 and openers[-1] == openers[-2]:
            notes.append("Vary your opening phrasing from the previous turn.")
        return tuple(notes)

    def scrub_reply(self, scope_key, text, *, avoid_question=False):
        """Remove repetitive catchphrase tails and canned closers without touching technical content."""
        if not text:
            return text
        # Technical replies (code blocks, CLI commands, stack traces, flags, API snippets) stay intact.
        if is_technical_content(text):
            return text
        out = _OVER_APOLOGY.sub("Sorry, ", text)
        out = re.sub(
            r"(?:I understand how you feel|Everything will be okay|\u6211\u5b8c\u5168\u7406\u89e3\u4f60\u7684\u611f\u53d7|\u4e00\u5207\u90fd\u4f1a\u597d\u8d77\u6765\u7684)[,.!。！\s]*",
            "",
            out,
            flags=re.I,
        ).strip() or out
        for _ in range(3):
            changed = False
            stripped_end = _CANNED_ENDINGS.sub("", out).strip()
            if stripped_end and stripped_end != out and len(stripped_end) >= 6:
                out = stripped_end
                changed = True
            if avoid_question:
                parts = [p.strip() for p in re.split(r"(?<=[。！？!?])\s*|(?<=\.)\s+", out) if p.strip()]
                if len(parts) >= 2 and re.search(r"[?\uFF1F]\s*$", parts[-1]):
                    candidate = " ".join(parts[:-1]).strip()
                    if len(candidate) >= 6:
                        out = candidate
                        changed = True
            if not changed:
                break
        buf = list(self.history.get(scope_key, ()))[-2:]
        if len(buf) >= 2 and all(item["meow"] for item in buf):
            trimmed = _MEOW_TAIL.sub("", out).strip()
            if trimmed and len(trimmed) >= 4:
                out = trimmed
        return out.strip()
