"""Who Misty has already talked with during this run"""
import time

UNKNOWN_REPEAT_SEC = 60.0  # someone she can't recognize (no ID): greet them as new again only after this long

FORGET_SEC = {
    "talked": 15 * 60,     # talked with: leave them be for 15 minutes (could be more, CLARIFY with team!)
    "sent away": 30 * 60,   # GO_AWAY: respect it for longer
}


def face_width(face):
    return face.bbox[2] - face.bbox[0]


class PeopleMemory:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.people_processed = {}  # {person_id: ("talked" or "sent away", time (when))}
        self.said = {}              # {person_id: time} who she has greeted this run (and when)

    def say_once(self, person_id):
        """True the first time she greets this person this run (and remembers it); False after
        that. Someone she can't recognize (person_id None) can't be told apart from others, so
        for them it's once per UNKNOWN_REPEAT_SEC."""
        now = self.clock()
        last = self.said.get(person_id)
        if last is not None and (person_id is not None or now - last < UNKNOWN_REPEAT_SEC):
            print(f"Memory: already greeted {person_id or 'this unrecognized person'}")
            return False

        if person_id is None:
            recent = [t for t in self.said.values() if now - t < UNKNOWN_REPEAT_SEC]
            if recent:
                self.said[person_id] = now
                print(f"Memory: greeted someone {now - max(recent):.0f} s ago, probably the same person")
                return False
        self.said[person_id] = now
        return True

    def mark(self, person_id, action="talked"):
        if person_id is None:
            return
        self.people_processed[person_id] = (action, self.clock())
        print(f"Memory: {action} {person_id} ({len(self.people_processed)} people so far)")

    def has_interacted(self, person_id):
        """True if Misty interacted with this person recently enough to still remember it."""
        entry = self.people_processed.get(person_id)
        if entry is None:
            return False
        action, when = entry
        return self.clock() - when < FORGET_SEC.get(action, FORGET_SEC["talked"])

    def last_interaction(self, person_id):
        return self.people_processed[person_id][0] if self.has_interacted(person_id) else None

    def closest_new_person(self, faces):
        """The closest face -> the one with the largest bounding box width"""
        new = [f for f in faces if not self.has_interacted(getattr(f, "person_id", None))]
        return max(new, key=face_width, default=None)
