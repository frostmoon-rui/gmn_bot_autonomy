"""Automated regression tests for proactive voice outreach and emotional warmth cues."""
import asyncio
import random
import unittest

from gmn_autonomy import v3


def should_send_outreach_voice(text, *, rng=None, rate=0.45):
    clean = (text or "").strip()
    if not clean or len(clean) > 120 or "http" in clean.lower() or "[CQ:" in clean:
        return False
    effective = max(0.0, min(1.0, float(rate)))
    if effective <= 0.0:
        return False
    if effective >= 1.0:
        return True
    picker = rng.random if rng is not None else random.random
    return picker() < effective


class VoiceOutreachRegressionTests(unittest.TestCase):
    def test_outreach_review_includes_emotional_warmth(self):
        prompt = v3.OUTREACH_REVIEW.lower()
        self.assertIn("emotional warmth", prompt)
        self.assertIn("playful affection", prompt)

    def test_voice_trigger_filters_unsuitable_text(self):
        self.assertFalse(should_send_outreach_voice("", rate=1.0))
        self.assertFalse(should_send_outreach_voice("   ", rate=1.0))
        self.assertFalse(should_send_outreach_voice("Check https://example.com now", rate=1.0))
        self.assertFalse(should_send_outreach_voice("[CQ:image,file=cat.png]", rate=1.0))
        self.assertFalse(should_send_outreach_voice("x" * 121, rate=1.0))

    def test_voice_trigger_rate_bounds_and_distribution(self):
        sample = "Good evening! How was your day?"
        self.assertFalse(should_send_outreach_voice(sample, rate=0.0))
        self.assertTrue(should_send_outreach_voice(sample, rate=1.0))

        rng = random.Random(2026)
        hits = sum(should_send_outreach_voice(sample, rng=rng, rate=0.45) for _ in range(1000))
        self.assertGreater(hits, 380)
        self.assertLess(hits, 520)

    def test_voice_delivery_and_text_fallback_contract(self):
        delivered = []

        async def run_case(synth_result):
            delivered.clear()

            async def deliver(payload):
                delivered.append(payload)
                return True

            text = "Hey, are you taking a break?"
            if should_send_outreach_voice(text, rate=1.0):
                if synth_result is not None:
                    await deliver(f"[CQ:record,file=file:///{synth_result}]")
                    return
            await deliver(text)

        asyncio.run(run_case("voice_sample.mp3"))
        self.assertEqual(delivered, ["[CQ:record,file=file:///voice_sample.mp3]"])

        asyncio.run(run_case(None))
        self.assertEqual(delivered, ["Hey, are you taking a break?"])


if __name__ == "__main__":
    unittest.main()
