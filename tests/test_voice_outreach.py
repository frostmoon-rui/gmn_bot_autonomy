"""Automated regression tests for proactive voice outreach and emotional warmth cues."""
import random
import unittest

from gmn_autonomy import v3


from gmn_autonomy.voice import emotion, prosody, reserve, should_send_outreach_voice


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

    def test_shared_budget(self):
        state = {}
        self.assertTrue(reserve(state, "group", 2, "Hooray!", clock=lambda: 0))
        self.assertFalse(reserve(state, "group", "2", "Hello", outreach=True, clock=lambda: 179))
        self.assertTrue(reserve(state, "group", 2, "Hello", outreach=True, clock=lambda: 180))
        self.assertFalse(reserve(state, "group", 2, "Hooray!", clock=lambda: 181))
        self.assertTrue(reserve(state, "private", 2, "Oh wow", clock=lambda: 181))
        self.assertTrue(reserve(state, "private", 2, "Oh wow", clock=lambda: 241))

    def test_reactions(self):
        for text in ["Take your time, hooray", "Normal", "Hooray 123456", "Hooray @user"]:
            self.assertFalse(reserve({}, "private", 1, text))
        self.assertFalse(reserve({}, "private", 1, "Hooray!", request="text only"))
        self.assertEqual(emotion("Enough already"), "heated")
        self.assertEqual(prosody("heated"), ("+23%", "+9Hz", "+6%"))
        self.assertEqual(emotion("Wow", {"joy": "Wow"}), "joy")
