"""Who Misty has already talked with during this run"""
import time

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
