"""Pure decisions for conversational style, scene and timing."""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import re

LOCAL = timezone(timedelta(hours=8))
FIGHT = re.compile(r"shut up|go away|idiot|fuck off|闭嘴|滚开|吵架|别吵|傻逼", re.I)
HELP = re.compile(r"\b(?:help|emergency|how do I|urgent)\b|救命|求助|很急|怎么办", re.I)
PLAY = re.compile(r"\blol\b|\blmao\b|哈哈|笑死|绷不住|乐了|玩梗|🙃|doge|😂", re.I)
SARCASM = re.compile(r"(?:great|fantastic|太好了|真棒).*(?:🙃|呵呵|又要|again[\s!.]*$)", re.I)
EXPLICIT = re.compile(r"\x60{3}|https?://|^\s*(?:>\s|\|)|Traceback \(most recent call last\)|^\s*(?:def |class |import |from \S+ import )", re.M)
SERIOUS = re.compile(r"\b(?:explain|compare|steps|code|recipe|sources|translate|detailed|debug|error|python|sql|api)\b|详细|解释|如何|步骤|教程|代码|来源|翻译|分析|报错|调试", re.I)
FILLER = re.compile(r"^\s*(?:您好[，,！!：:\s]*|很高兴为您解答[，,:：！!\s]*|好的[，,]\s*|总而言之[，,：:\s]*|hello there[!,\s]*|happy to help[!,\s]*|certainly[!,\s]*|in conclusion[,:!\s]*)", re.I)
SENTENCES = re.compile(r"(?<=[。！？!?；;])|(?<=[.])\s+|\n+")
STYLE = (
    "For casual chat speak as the established cat persona, with dry or playful warmth. Use natural short "
    "thoughts. Favor an easy joke, take sincere requests seriously and set a boundary on spamming. Avoid service greetings, canned reassurance, repeated apologies, Markdown headings and "
    "list summaries. Express a mild preference or decline badgering naturally. Never claim a human "
    "identity or real-life experiences. Preserve requested explanations, code and necessary safety "
    "information. Follow the host's tool protocol and explicit user instructions."
)


@dataclass(frozen=True, slots=True)
class Plan:
    action: str
    scene: str
    phase: str
    prompt: str
    transient: bool = False
    format_text: bool = True
    bubble_limit: int | None = None
    budgeted: bool = False
    restrained: bool = False
    warmth: int = 0
    mode: str = "reply"
    voice_suggested: bool = False
    avoid_question: bool = False


@dataclass(frozen=True, slots=True)
class Bubbles:
    parts: tuple[str, ...]
    delays: tuple[float, ...]
    initial: float = 0


def phase(now, zone=LOCAL):
    hour = datetime.fromtimestamp(now, zone).hour
    if hour < 7:
        return "do_not_disturb"
    if hour >= 22:
        return "sleepy"
    return "active" if hour >= 17 else "normal"


def scene(text, recent):
    last = " ".join((*recent[-3:], text))
    if FIGHT.search(last):
        return "conflict"
    if HELP.search(last):
        return "help"
    if PLAY.search(last) or SARCASM.search(last):
        return "banter"
    return "busy" if len(recent) >= 5 else "quiet"


def render(text, *, group=False, passive=False, phase_name="normal", bubble_limit=None):
    """Prepare all bubbles before transport. Leave rich or technical output intact on the host path."""
    if not text or "[CQ:" in text or EXPLICIT.search(text.replace("[SPLIT]", "\n")):
        return None
    natural = re.sub(r"(?m)^\s*#{1,6}\s+", "", text.replace("[SPLIT]", "\n"))
    natural = re.sub(r"(?m)^\s*(?:[-*]\s+|\d+[.)、]\s*)", "", natural)
    natural = re.sub(r"\u5728\u3010(?:\u6240\u5728\u5730\u533a|\u5f53\u524d\u5730\u533a)\u3011\u9644\u8fd1", "\u5728\u4f60\u9644\u8fd1", natural)
    natural = re.sub(r"\u3010(?:\u6240\u5728\u5730\u533a|\u5f53\u524d\u5730\u533a)\u3011", "\u4f60\u90a3\u8fb9", natural)
    natural = natural.replace("**", "").replace("__", "").strip()
    for _ in range(2):
        natural = FILLER.sub("", natural, count=1).strip()
    if not natural:
        return None
    candidates = [value.strip() for value in SENTENCES.split(natural) if value.strip()]
    if bubble_limit == 1 and len(candidates) > 1:
        first = candidates[0]
        if len(first) < 12 and not candidates[1].endswith(("?", "\uFF1F")):
            first += ("" if re.search(r"[\u3400-\u9fff]", first) else " ") + candidates[1]
        candidates = [first]
    limit = 1 if passive else 2 if group else 4
    if bubble_limit is not None:
        limit = min(limit, bubble_limit)
    target = 32 if re.search(r"[\u3400-\u9fff]", natural) else 85
    ceiling = target * 2
    bubbles = []
    for value in candidates:
        joiner = "" if not bubbles or (re.search(r"[。！？；\u3400-\u9fff]$", bubbles[-1]) and re.match(r"[\u3400-\u9fff]", value)) else " "
        if bubbles and len(bubbles[-1]) + len(joiner) + len(value) <= target:
            bubbles[-1] += joiner + value
        elif len(bubbles) < limit:
            bubbles.append(value if len(value) <= ceiling else value[:ceiling - 1].rstrip() + "…")
        elif len(bubbles[-1]) + len(joiner) + len(value) <= ceiling:
            bubbles[-1] += joiner + value
        else:
            bubbles[-1] = bubbles[-1].rstrip("。.…") + "…"
            break
    last = bubbles[-1]
    bubbles[-1] = last.removesuffix("。").rstrip() or last
    bubbles = tuple(bubbles)
    factor = 1.22 if phase_name in {"sleepy", "do_not_disturb"} else 0.9 if phase_name == "active" else 1
    delays = tuple(round(min(2.5, max(0.8, (0.62 + len(value) * 0.026) * factor)), 2)
                   for value in bubbles[1:])
    initial = 0 if passive else {"active": 0.35, "normal": 0.5, "sleepy": 0.9, "do_not_disturb": 1.1}[phase_name]
    return Bubbles(bubbles, delays, initial)
