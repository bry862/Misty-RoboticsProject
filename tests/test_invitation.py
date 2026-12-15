"""Tests for the turn Misty gives someone after greeting them.

Run from the project folder with:  python -m unittest discover tests
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "MistySkills", "VoiceAssistant"))

from invitation import FINISH_SEC, REPLY_WINDOW_SEC, Invitation  # noqa: E402


class InvitationTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.invitation = Invitation(clock=lambda: self.now)

    def test_closed_until_opened(self):
        self.assertFalse(self.invitation.accepts(100.0))
        self.assertFalse(self.invitation.expired(None))

    def test_accepts_an_answer_once(self):
        self.invitation.open()
        self.assertTrue(self.invitation.accepts(102.0))
        self.assertFalse(self.invitation.accepts(103.0))

    def test_ignores_speech_from_before_the_greeting_ended(self):
        self.invitation.open()
        self.assertFalse(self.invitation.accepts(99.0))

    def test_expires_when_nobody_answers(self):
        self.invitation.open()
        self.now += REPLY_WINDOW_SEC + 1
        self.assertTrue(self.invitation.expired(None))

    def test_waits_for_someone_still_talking(self):
        self.invitation.open()
        started = self.now + REPLY_WINDOW_SEC - 1
        self.now += REPLY_WINDOW_SEC + 1
        self.assertFalse(self.invitation.expired(started))
        self.now = started + FINISH_SEC + 1
        self.assertTrue(self.invitation.expired(started))


if __name__ == "__main__":
    unittest.main()
