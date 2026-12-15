"""Misty's "your turn": after she greets someone, they can answer without saying "Hey Misty"."""
import time

REPLY_WINDOW_SEC = 10.0   # how long they have to start answering
FINISH_SEC = 20.0         # once they're talking: time to finish and be understood


class Invitation:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.clear()

    def clear(self):
        self.opened = self.closes = None

    def open(self):
        self.opened = self.clock()
        self.closes = self.opened + REPLY_WINDOW_SEC

    def pending(self):
        return self.opened is not None

    def accepts(self, speech_started):
        """True, once, if what was just heard began while they were invited to answer."""
        if not self.pending() or speech_started is None \
                or not self.opened <= speech_started <= self.closes:
            return False
        self.clear()
        return True

    def expired(self, speech_started):
        """True if nobody took the turn."""
        if not self.pending():
            return False
        deadline = self.closes
        if speech_started is not None and self.opened <= speech_started <= self.closes:
            deadline = max(deadline, speech_started + FINISH_SEC)
        return self.clock() > deadline
