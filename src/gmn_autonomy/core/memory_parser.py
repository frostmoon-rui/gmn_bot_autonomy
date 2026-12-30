"""Semantic-first multilingual fact, commitment, attribution and correction parser.

Pipeline:
  full message -> semantic segmentation -> candidate fact localization
  -> subject & time attribution -> negation / joke / sarcasm / hypothetical filter
  -> privacy tier & importance classification -> minimal necessary fact compression
"""
from dataclasses import dataclass
import hashlib
import re

MEMORY_TYPES = frozenset({
    "core_fact",
    "episode",
    "emotion",
    "relationship",
    "preference",
    "commitment",
    "open_loop",
    "corrected_fact",
    "uncertain",
})

_SEGMENT_RE = re.compile(r"(?<=[。！？；;!\?\n])|(?<=\.)(?=\s|$)")

PRIVATE_FLAG = re.compile(
    r"between us|don't tell anyone|keep this private|keep it secret|"
    r"\u522b\u544a\u8bc9\u522b\u4eba|\u53ea\u80fd\u4f60\u77e5\u9053|\u6211\u4eec\u4e4b\u95f4\u7684\u79d8\u5bc6|"
    r"\u522b\u5916\u4f20|\u4fdd\u5bc6|\u79d8\u5bc6\u306b\u3057\u3066|\u5185\u7dd2|\u043d\u0438\u043a\u043e\u043c\u0443 \u043d\u0435 \u0433\u043e\u0432\u043e\u0440\u0438",
    re.I,
)
SHARE_FLAG = re.compile(
    r"\b(?:you can share|safe to share|feel free to share)\b|"
    r"\u53ef\u4ee5\u548c\u522b\u4eba\u804a|\u53ef\u4ee5\u5bf9\u5916\u5206\u4eab|\u8fd9\u4e2a\u8bdd\u9898\u53ef\u4ee5\u516c\u5f00",
    re.I,
)

# Jokes, sarcasm, irony, hypotheticals, speculation (CN / EN / JA / RU).
JOKE_OR_SARCASM = re.compile(
    r"\b(?:lol|lmao|jk|just kidding|not really|sarcasm|kidding|joking|haha+|hehe+|/s)\b|"
    r"\u5f00\u73a9\u7b11|\u54c8\u54c8|\u53cd\u8bdd|\u624b\u52a8\u72d7\u5934|\u9017\u4f60\u73a9|\u778e\u8bf4\u7684|\u5047\u7684\u5566|"
    r"\u5197\u8ac7|\u306a\u3093\u3061\u3083\u3063\u3066|\u0448\u0443\u0447\u0443|\u0448\u0443\u0442\u043a\u0430|"
    r"\U0001f643|\U0001f923|\U0001f602",
    re.I,
)
HYPOTHETICAL = re.compile(
    r"\b(?:what if|suppose|imagine if|hypothetically|pretend that|if i were)\b|"
    r"\u5982\u679c\u6211|\u5047\u8bbe|\u5047\u5982|\u8981\u662f\u6211|\u3082\u3057\u79c1\u304c|\u0435\u0441\u043b\u0438 \u0431\u044b",
    re.I,
)
UNCERTAIN_CUE = re.compile(
    r"\b(?:maybe|perhaps|might be|probably|not sure|i guess|possibly)\b|"
    r"\u53ef\u80fd|\u4e5f\u8bb8|\u5927\u6982|\u4e0d\u786e\u5b9a|\u6211\u731c|\u304b\u3082\u3057\u308c\u306a\u3044|\u0432\u043e\u0437\u043c\u043e\u0436\u043d\u043e",
    re.I,
)
QUESTION_CUE = re.compile(
    r"[?\uFF1F]|\b(?:what|when|which|who|where|do you know|can you tell)\b|"
    r"\u4ec0\u4e48\u65f6\u5019|\u54ea\u5929|\u662f\u5417|\u8bb0\u5f97\u5417|\u3044\u3064\u3067\u3059\u304b|\u043a\u043e\u0433\u0434\u0430",
    re.I,
)
NEGATION = re.compile(
    r"\b(?:not anymore|no longer|don't actually|do not actually|never liked|stopped liking|don't like|hate|dislike|isn't|is not|wasn't|not my)\b|"
    r"\u4e0d\u559c\u6b22|\u4e0d\u518d\u559c\u6b22|\u4e0d\u662f\u6211\u7684|\u5176\u5b9e\u4e0d|\u5df2\u7ecf\u4e0d|\u6ca1\u7b54\u5e94|\u4e0d\u7b97\u6570|"
    r"\u597d\u304d\u3058\u3083\u306a\u3044|\u3067\u306f\u306a\u3044|\u043d\u0435 \u043b\u044e\u0431\u043b\u044e|\u043d\u0435 \u043c\u043e\u0439",
    re.I,
)
CANCELLATION = re.compile(
    r"\b(?:cancell?ed|called off|scrapped|not going anymore|won't be going|dropped the plan|never mind the plan|plan is off)\b|"
    r"\u53d6\u6d88\u4e86|\u4e0d\u53bb\u4e86|\u653e\u9e3d\u5b50|\u6ce1\u6c64\u4e86|\u4f5c\u5e9f|\u4e0d\u529e\u4e86|\u4e0d\u7528\u53bb\u4e86|"
    r"\u30ad\u30e3\u30f3\u30bb\u30eb|\u4e2d\u6b62|\u043e\u0442\u043c\u0435\u043d\u0438\u043b|\u043e\u0442\u043c\u0435\u043d\u0430",
    re.I,
)
CORRECTION = re.compile(
    r"\b(?:actually|correction|corrected|changed to|moved to|rescheduled to|not .+? but|instead of|meant to say|fix that)\b|"
    r"\u6539\u5230|\u6539\u6210|\u8c03\u5230|\u6362\u6210|\u4e0d\u5bf9\uff0c?\u662f|\u5176\u5b9e\u662f|\u8bb0\u9519\u4e86|\u66f4\u6b63|"
    r"\u5909\u66f4|\u3058\u3083\u306a\u304f\u3066|\u043f\u0435\u0440\u0435\u043d\u0435\u0441\u043b\u0438|\u043d\u0430 \u0441\u0430\u043c\u043e\u043c \u0434\u0435\u043b\u0435",
    re.I,
)
COMPLETION = re.compile(
    r"\b(?:finished|completed|done with|already handed in|went well|passed|is over)\b|"
    r"\u5b8c\u6210\u4e86|\u641e\u5b9a\u4e86|\u505a\u5b8c\u4e86|\u8003\u5b8c|\u7ed3\u675f\u4e86|\u5df2\u7ecf\u529e\u597d",
    re.I,
)

FIRST_PERSON = re.compile(
    r"\b(?:I|I'm|I've|I'll|my|mine|we|our)\b|\u6211|\u79c1|\u50d5|\u4ffa|\b(?:\u044f|\u043c\u043e\u0439|\u043c\u043e\u044f|\u043c\u043d\u0435)\b",
    re.I,
)
THIRD_PARTY_SUBJECT = re.compile(
    r"(?:\b(?:he|she|they|my friend|my brother|my sister|my coworker|my colleague|my boss|someone|my mom|my dad)(?:'s)?\s+"
    r"(?:said|told|has|is|was|will|promised|birthday|born|loves|prefers|cancelled|canceled|exam|interview|plan|meeting)\b)|"
    r"(?:\b(?:his|her|their)\s+(?:birthday|exam|interview|plan|meeting|promise)\b)|"
    r"(?:(?:我朋友|我室友|我同事|我哥|我姐|我弟|我妹|他|她|别人|群友|张三|李四|王五)(?:的生日|说|要|承诺|答应|明天|下周|喜欢|取消))|"
    r"(?:(?:友達|彼|彼女)の?(?:誕生日|予定|約束))|"
    r"(?:(?:\u0434\u0440\u0443\u0433|\u043e\u043d|\u043e\u043d\u0430)\s+(?:\u0441\u043a\u0430\u0437\u0430\u043b|\u043e\u0431\u0435\u0449\u0430\u043b|\u0440\u043e\u0434\u0438\u043b))|"
    r"(?:\bquoted\b|\baccording to\b|引用说|转述)",
    re.I,
)
OTHER_NAME_SUBJECT = re.compile(
    r"^(?:([A-Z][a-z]{1,18}|[\u4e00-\u9fff]{2,4})'s\s+birthday|([\u4e00-\u9fff]{2,4})的生日|"
    r"([A-Z][a-z]{1,18})\s+(?:said|promised|told|has an? |is born|was born))",
)

DATE_EXPR = re.compile(
    r"(?:\b20\d{2}[-/]\d{1,2}[-/]\d{1,2}\b|"
    r"\b\d{1,2}[/-]\d{1,2}\b|"
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\.?\s+\d{1,2}(?:st|nd|rd|th)?\b|"
    r"\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\b|"
    r"(?:\d{1,2}|[\u4e00-\u5341]{1,2})\u6708(?:\d{1,2}|[\u4e00-\u5341]{1,3})[\u65e5\u53f7]?|"
    r"\b(?:tomorrow|next\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|week)|this\s+(?:weekend|friday|saturday|sunday)|on\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b|"
    r"(?:\u660e\u5929|\u540e\u5929|\u4e0b\u5468[\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u65e5\u5929]?|\u8fd9\u5468[\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u65e5\u5929]|\u5468[\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u65e5\u5929]|\u661f\u671f[\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u65e5\u5929])|"
    r"(?:\u660e\u65e5|\u6765\u9031|\d{1,2}\u6708\d{1,2}\u65e5)|"
    r"(?:\d{1,2}\s+(?:\u044f\u043d\u0432\u0430\u0440\u044f|\u0444\u0435\u0432\u0440\u0430\u043b\u044f|\u043c\u0430\u0440\u0442\u0430|\u0430\u043f\u0440\u0435\u043b\u044f|\u043c\u0430\u044f|\u0438\u044e\u043d\u044f|\u0438\u044e\u043b\u044f|\u0430\u0432\u0433\u0443\u0441\u0442\u0430|\u0441\u0435\u043d\u0442\u044f\u0431\u0440\u044f|\u043e\u043a\u0442\u044f\u0431\u0440\u044f|\u043d\u043e\u044f\u0431\u0440\u044f|\u0434\u0435\u043a\u0430\u0431\u0440\u044f)|\u0437\u0430\u0432\u0442\u0440\u0430))",
    re.I,
)

BIRTHDAY_RE = re.compile(
    r"\b(?:my birthday is|birthday is(?: on)?|i was born on)\b|"
    r"(?:\u6211(?:\u7684)?|\u7684)?\u751f\u65e5\u662f|\u6211(?:\u7684)?\u751f\u65e5|\u79c1\u306e\u8a95\u751f\u65e5|\u043c\u043e\u0439 \u0434\u0435\u043d\u044c \u0440\u043e\u0436\u0434\u0435\u043d\u0438\u044f",
    re.I,
)
COMMITMENT_RE = re.compile(
    r"\b(?:i (?:promise|promised|committed to|agreed to|will bring|will meet|have an? (?:appointment|meeting|deadline|exam|interview))|let's meet|we agreed to|scheduled for|rescheduled to|moved to)\b|"
    r"\u6211(?:\u627f\u8bfa|\u7b54\u5e94|\u7ea6\u597d|\u7ea6\u4e86|\u4fdd\u8bc1|\u4e00\u5b9a\u5e26|\u8981\u53bb|\u6709(?:\u4e2a|\u573a)?(?:\u8003\u8bd5|\u9762\u8bd5|\u4f1a\u8bae|\u7ea6\u4f1a|\u6f14\u8bb2|\u6c47\u62a5))|"
    r"(?:\u7ea6\u5b9a|\u627f\u8bfa|\u7b54\u5e94\u4e86|\u6539\u5230|\u8c03\u5230|\u7d04\u675f|\u043e\u0431\u0435\u0449\u0430\u044e|\u0434\u043e\u0433\u043e\u0432\u043e\u0440\u0438\u043b\u0438\u0441\u044c)",
    re.I,
)
RELATION_RE = re.compile(
    r"\bmy (?:sibling|brother|sister|best friend|partner|roommate|mentor|cat|dog)\b|"
    r"\u6211\u7684(?:\u5144\u5f1f|\u59d0\u59b9|\u597d\u670b\u53cb|\u670b\u53cb|\u5ba4\u53cb|\u540c\u4e8b|\u5c0f\u732b|\u5c0f\u72d7)",
    re.I,
)
MILESTONE_RE = re.compile(
    r"\bI (?:graduated|got my first|published my|started my new job|passed the bar|defended my thesis)\b|"
    r"\u6211(?:\u6bd5\u4e1a\u4e86|\u7b2c\u4e00\u6b21\u53d1\u5e03|\u62ff\u5230offer|\u5165\u804c\u4e86|\u8003\u4e0a\u4e86)",
    re.I,
)
PREFERENCE_RE = re.compile(
    r"\bI (?:really (?:love|prefer|like)|have always liked|prefer|don't like|dislike|hate)\b|"
    r"\u6211(?:\u7279\u522b\u559c\u6b22|\u6700\u559c\u6b22|\u4e00\u76f4\u559c\u6b22|\u66f4\u559c\u6b22|\u4e0d\u559c\u6b22|\u8ba8\u538c|\u4e0d\u5403|\u4e0d\u559d)|"
    r"\u79c1\u306f.{1,20}\u597d\u304d|\u044f \u043b\u044e\u0431\u043b\u044e|\u044f \u043d\u0435 \u043b\u044e\u0431\u043b\u044e",
    re.I,
)
EMOTION_RE = re.compile(
    r"\bI(?:'m| am| feel| felt) (?:so |really |a bit )?(?:happy|excited|proud|glad|relieved|worried|nervous|stressed|exhausted|sad|anxious|overwhelmed)\b|"
    r"\u6211(?:\u5f88|\u6709\u70b9|\u611f\u89c9|\u771f\u7684|\u597d)?(?:\u5f00\u5fc3|\u9ad8\u5174|\u6fc0\u52a8|\u62c5\u5fc3|\u7d27\u5f20|\u96be\u8fc7|\u7126\u8651|\u597d\u7d2f|\u5d29\u6e83)",
    re.I,
)
OPEN_LOOP_RE = re.compile(
    r"\b(?:need to finish|still working on|haven't decided|waiting for (?:the )?(?:result|reply|offer)|plan to)\b|"
    r"\u8fd8\u6ca1\u505a\u5b8c|\u8fd8\u5728\u7b49(?:\u7ed3\u679c|\u901a\u77e5|\u56de\u590d)|\u6253\u7b97(?:\u8fd9\u5468|\u4e0b\u5468|\u660e\u5929)|\u5f85\u529e",
    re.I,
)


@dataclass(frozen=True, slots=True)
class ExtractedFact:
    memory_type: str      # core_fact, episode, emotion, relationship, preference, commitment, open_loop, corrected_fact, uncertain
    fact_key: str         # logical upsert/correction key
    text: str             # minimal necessary fact <= 120 chars
    subject_role: str     # "self" | "other" | "group"
    event_time: str       # extracted date/time string if any
    status: str           # "active" | "corrected" | "cancelled" | "closed"
    confidence: str       # "confirmed" | "uncertain"
    confidential: bool    # True if PRIVATE_FLAG applies
    permanent: bool       # True if no expiry
    importance: int       # 0..3


def segment_message(text):
    """Split a long message into ordered semantic sentences before any truncation."""
    if not isinstance(text, str):
        return []
    lines = [line.strip() for line in text.replace("\r\n", "\n").split("\n") if line.strip()]
    segments = []
    for line in lines:
        for chunk in _SEGMENT_RE.split(line):
            cleaned = chunk.strip()
            if cleaned:
                segments.append(cleaned)
    return segments


def _is_whole_message_joke(text):
    tail = text.strip()[-48:]
    return bool(re.search(
        r"(?:\b(?:jk|just kidding|not really|/s)\b|\u5f00\u73a9\u7b11\u7684?|\u9017\u4f60\u73a9|\u5197\u8ac7|\u0448\u0443\u0447\u0443)[.!。！\s]*$",
        tail,
        re.I,
    ))


def _is_joke_or_hypothetical(clause):
    return bool(JOKE_OR_SARCASM.search(clause) or HYPOTHETICAL.search(clause))


def _subject_of(clause):
    if OTHER_NAME_SUBJECT.search(clause):
        return "other"
    if THIRD_PARTY_SUBJECT.search(clause):
        if re.search(
            r"(?:\bI\s+(?:promise|promised|committed|really love|prefer|will|graduated|visited)\b|\u6211(?:\u627f\u8bfa|\u7b54\u5e94|\u559c\u6b22|\u7ea6\u4e86))",
            clause,
            re.I,
        ):
            return "self"
        return "other"
    if FIRST_PERSON.search(clause):
        return "self"
    return "group"


def _compress_clause(clause, anchor_match=None, limit=120):
    text = " ".join(clause.split()).strip(" ,，、;；.。!！")
    if len(text) <= limit:
        return text
    if anchor_match is not None:
        start = max(0, anchor_match.start() - 16)
        window = text[start:start + limit]
        if start > 0:
            boundary = re.search(r"[，,、：:\s]", window[:24])
            if boundary:
                window = window[boundary.end():]
        if len(text) > start + limit:
            cut = max((m.start() for m in re.finditer(r"[，,、：:\s]", window)), default=0)
            if cut >= 24:
                window = window[:cut]
        return window.strip(" ,，、;；.。!！")
    cut = max((m.start() for m in re.finditer(r"[，,、：:\s]", text[:limit])), default=0)
    return (text[:cut] if cut >= 24 else text[:limit]).strip(" ,，、;；.。!！")


def _topic_fingerprint(text):
    tokens = re.findall(r"[a-z]{3,}|[\u4e00-\u9fff]{2}|[\u3040-\u30ff]{2,}|[\u0400-\u04ff]{3,}", text.lower())
    stop = {
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "tomorrow", "today", "next", "this", "week", "actually", "moved", "rescheduled",
        "changed", "cancelled", "canceled", "promise", "promised", "agreed", "plan", "meeting",
        "\u660e\u5929", "\u540e\u5929", "\u6539\u5230", "\u6539\u6210", "\u53d6\u6d88", "\u627f\u8bfa", "\u7b54\u5e94",
    }
    core = [tok for tok in tokens if tok not in stop]
    seed = " ".join(core[:4]) if core else text.lower()[:40]
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12]


def _extract_from_clause(clause, *, confidential, kind, clean_fn):
    if _is_joke_or_hypothetical(clause) or QUESTION_CUE.search(clause):
        return []
    subject = _subject_of(clause)
    if kind == "private" and subject == "group":
        subject = "self"
    date_match = DATE_EXPR.search(clause)
    event_time = date_match.group(0).strip() if date_match else ""
    is_cancel = bool(CANCELLATION.search(clause))
    is_correction = bool(CORRECTION.search(clause))
    is_complete = bool(COMPLETION.search(clause))
    is_neg = bool(NEGATION.search(clause))
    is_uncertain = bool(UNCERTAIN_CUE.search(clause))
    confidence = "uncertain" if is_uncertain else "confirmed"

    results = []

    # 1. Birthday (core_fact)
    bday = BIRTHDAY_RE.search(clause)
    if bday and event_time and not is_neg:
        snippet = _compress_clause(clause[bday.start():] if len(clause) > 120 else clause, None, 120)
        cleaned = clean_fn(snippet, 120)
        if cleaned:
            key = "birthday" if subject == "self" else f"birthday:other:{_topic_fingerprint(clause)}"
            mtype = "uncertain" if is_uncertain else ("corrected_fact" if is_correction else "core_fact")
            results.append(ExtractedFact(
                memory_type=mtype,
                fact_key=key,
                text=cleaned,
                subject_role=subject,
                event_time=event_time,
                status="corrected" if is_correction else "active",
                confidence=confidence,
                confidential=confidential,
                permanent=(subject == "self" and not is_uncertain),
                importance=3 if subject == "self" else 1,
            ))
            return results

    # 2. Plan cancellation or completion
    if is_cancel or (is_complete and COMMITMENT_RE.search(clause)):
        cleaned = clean_fn(_compress_clause(clause, None, 120), 120)
        if cleaned:
            results.append(ExtractedFact(
                memory_type="commitment",
                fact_key=f"commitment:{subject}:{_topic_fingerprint(clause)}",
                text=cleaned,
                subject_role=subject,
                event_time=event_time,
                status="cancelled" if is_cancel else "closed",
                confidence=confidence,
                confidential=confidential,
                permanent=False,
                importance=2,
            ))
            return results

    # 3. Commitments / appointments / date rescheduling
    if COMMITMENT_RE.search(clause) or (is_correction and event_time):
        parts = [p.strip() for p in re.split(r"[；;]|(?:\band also\b|\u53e6\u5916|\u8fd8\u6709)", clause, flags=re.I) if p.strip()]
        for part in parts:
            if _is_joke_or_hypothetical(part) or QUESTION_CUE.search(part):
                continue
            p_date = DATE_EXPR.search(part)
            p_time = p_date.group(0).strip() if p_date else event_time
            if not (COMMITMENT_RE.search(part) or (CORRECTION.search(part) and p_time)):
                continue
            part_sub = _subject_of(part)
            if part_sub == "group" and subject != "group":
                part_sub = subject
            anchor = COMMITMENT_RE.search(part) or p_date
            cleaned = clean_fn(_compress_clause(part, anchor, 120), 120)
            if not cleaned:
                continue
            part_corrected = bool(CORRECTION.search(part) or is_correction)
            part_uncertain = bool(UNCERTAIN_CUE.search(part) or is_uncertain)
            results.append(ExtractedFact(
                memory_type="uncertain" if part_uncertain else ("corrected_fact" if part_corrected else "commitment"),
                fact_key=f"commitment:{part_sub}:{_topic_fingerprint(cleaned)}",
                text=cleaned,
                subject_role=part_sub,
                event_time=p_time,
                status="corrected" if part_corrected else "active",
                confidence="uncertain" if part_uncertain else "confirmed",
                confidential=confidential,
                permanent=(part_sub == "self" and not is_cancel and not part_uncertain),
                importance=3 if part_sub == "self" else 1,
            ))
        if results:
            return results

    # 4. Milestones
    mile = MILESTONE_RE.search(clause)
    if mile and subject == "self" and not is_neg:
        cleaned = clean_fn(_compress_clause(clause, mile, 120), 120)
        if cleaned:
            results.append(ExtractedFact(
                memory_type="uncertain" if is_uncertain else "core_fact",
                fact_key=f"milestone:{_topic_fingerprint(cleaned)}",
                text=cleaned,
                subject_role="self",
                event_time=event_time,
                status="active",
                confidence=confidence,
                confidential=confidential,
                permanent=not is_uncertain,
                importance=3,
            ))
            return results

    # 5. Preferences
    pref = PREFERENCE_RE.search(clause)
    if pref and subject == "self":
        cleaned = clean_fn(_compress_clause(clause, pref, 120), 120)
        if cleaned:
            results.append(ExtractedFact(
                memory_type="uncertain" if is_uncertain else ("corrected_fact" if (is_neg or is_correction) else "preference"),
                fact_key=f"preference:{_topic_fingerprint(cleaned)}",
                text=cleaned,
                subject_role="self",
                event_time="",
                status="corrected" if (is_neg or is_correction) else "active",
                confidence=confidence,
                confidential=confidential,
                permanent=not is_uncertain,
                importance=2,
            ))
            return results

    # 6. Relationships
    rel = RELATION_RE.search(clause)
    if rel and subject == "self" and not is_neg:
        cleaned = clean_fn(_compress_clause(clause, rel, 120), 120)
        if cleaned:
            results.append(ExtractedFact(
                memory_type="relationship",
                fact_key=f"relation:{_topic_fingerprint(cleaned)}",
                text=cleaned,
                subject_role="self",
                event_time="",
                status="active",
                confidence=confidence,
                confidential=confidential,
                permanent=not is_uncertain,
                importance=2,
            ))
            return results

    # 7. Open loops
    loop = OPEN_LOOP_RE.search(clause)
    if loop and subject == "self":
        cleaned = clean_fn(_compress_clause(clause, loop, 120), 120)
        if cleaned:
            results.append(ExtractedFact(
                memory_type="open_loop",
                fact_key=f"open_loop:{_topic_fingerprint(cleaned)}",
                text=cleaned,
                subject_role="self",
                event_time=event_time,
                status="closed" if is_complete else "active",
                confidence=confidence,
                confidential=confidential,
                permanent=False,
                importance=2,
            ))
            return results

    # 8. Explicitly stated emotion (private only, short-lived)
    emo = EMOTION_RE.search(clause)
    if emo and subject == "self" and kind == "private":
        cleaned = clean_fn(_compress_clause(clause, emo, 120), 120)
        if cleaned:
            results.append(ExtractedFact(
                memory_type="emotion",
                fact_key=f"emotion:{_topic_fingerprint(cleaned)}",
                text=cleaned,
                subject_role="self",
                event_time="",
                status="active",
                confidence=confidence,
                confidential=confidential,
                permanent=False,
                importance=1,
            ))
    return results


def parse_message_facts(text, *, kind="private", clean_fn=None):
    """Run semantic-first extraction on a complete message before truncation."""
    if not isinstance(text, str) or not text.strip():
        return []
    if _is_whole_message_joke(text):
        return []
    cleaner = clean_fn or (lambda v, lim=120: " ".join(v.split())[:lim])
    whole_confidential = bool(PRIVATE_FLAG.search(text))
    segments = segment_message(text)
    extracted = []
    seen_keys = set()
    for seg in segments:
        seg_conf = whole_confidential or bool(PRIVATE_FLAG.search(seg))
        for fact in _extract_from_clause(seg, confidential=seg_conf, kind=kind, clean_fn=cleaner):
            if fact.fact_key not in seen_keys:
                seen_keys.add(fact.fact_key)
                extracted.append(fact)
            else:
                # Later correction/cancellation in the same message supersedes the earlier clause.
                extracted = [f for f in extracted if f.fact_key != fact.fact_key]
                extracted.append(fact)
    return extracted[:8]
