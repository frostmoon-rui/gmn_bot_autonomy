"""Short-lived conversational cues from delivered turns in one session."""
import re

from .conversation import FIGHT, HELP, PLAY, SARCASM, SERIOUS

CUES = {
    "close": r"\b(?:stop asking|leave me alone|gotta go|good night|talk later|never mind|no more questions)\b",
    "repair": r"\b(?:you misunderstood|that's wrong|not what i meant|i already told you|wrong again)\b",
    "listen": r"\b(?:just venting|just listen|i feel awful|exhausted|heartbroken|rough day|no advice)\b",
    "celebrate": r"\b(?:i passed|i got the job|we did it|finally worked|i won|great news)\b",
    "short": r"^(?:ok(?:ay)?|yep|fine|sure|right|hmm+|yeah)[.! ]*$",
}
HINTS = {
    "close": "Let the conversation end. Acknowledge in a few words without a question or a new topic.",
    "repair": "Accept the correction once. Address the corrected point directly. Skip teasing, excuses and repeated apologies.",
    "listen": "Listen first. Pick up one concrete detail in their words. Leave space without advice, a follow-up question or forced cheer.",
    "settle": "Keep the softer tone of the last exchange. Let them lead without revisiting the difficult part or asking for more.",
    "celebrate": "Share their excitement about the specific win. Respond spontaneously without turning it into advice.",
    "irony": "Notice possible irony. Acknowledge the frustration lightly without congratulating or ridiculing anyone.",
    "play": "Play along with one detail. A small original twist works better than repeating the joke.",
    "ease": "Let this beat rest. No new question, topic or invitation to continue.",
    "focus": "Answer the actual request first. Keep the tone grounded and preserve useful detail.",
    "continue": "Continue the thread in a natural voice. Do not repeat your previous reaction or ask another question.",
}
SUBDUED = {"close", "repair", "listen", "settle", "ease", "focus", "continue"}


def reaction(text, turns, local=None):
    def matches(name, value):
        return bool(re.search(CUES[name], value, re.I) or
                    (local and name in local and re.search(local[name], value, re.I)))

    if matches("repair", text):
        return "repair"
    if HELP.search(text) or SERIOUS.search(text) or FIGHT.search(text):
        return "focus"
    if matches("close", text):
        return "close"
    if matches("listen", text):
        return "listen"
    if SARCASM.search(text):
        return "irony"
    if matches("celebrate", text):
        return "celebrate"
    if PLAY.search(text):
        return "play"
    if turns:
        last, answer = turns[-1]
        if matches("short", text) and matches("short", last):
            return "ease"
        if matches("listen", last) and len(text) <= 36:
            return "settle"
        if re.search(r"[?？]", answer):
            return "continue"
    return ""
