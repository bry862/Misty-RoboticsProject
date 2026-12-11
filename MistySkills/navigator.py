"""Navigator: lets Misty look for people and go to them

    SEARCH  Turn in SEARCH_STEP_DEG steps, pausing after each so face detection can catch up. 
            If she turns all the way around and sees no one, drive forward a bit and keep searching.
    APPROACH Drive to the closest person she hasn't talked with yet (FaceFollower does
            the driving, through the safety guard) and stop at a safe distance.
    ENGAGE  Greet them, then stay for ENGAGE_SEC so they can use gestures or pet her.
            If nothing happens, turn away and search again

Gestures override it:
STOP stops all of it for STOP_PAUSE_SEC,
GO_AWAY makes her search for someone else, WAVE keeps her engaged, COME is handled
by FaceFollower and ends like an approach. All driving goes through the SafetyGuard.
"""

import threading
import time

import requests

SEARCH_STEP_DEG = 40       # how far each search turn goes (from turn and search)
SEARCH_TURN_SPEED = 30     # angular velocity while searching (% of max)
SEARCH_TURN_MS = 2000      # time allowed for one search turn
LOOK_SEC = 2.5             # pause after each move so face detection catches up with the video
SEARCH_FORWARD_SPEED = 15          # forward speed when moving to a new spot
SEARCH_FORWARD_MS = 2000           # how long to drive to a new spot
SEARCH_FORWARD_CLEAR_CM = 100      # only wander if the way ahead is clear this far (else keep turning)
ENGAGE_SEC = 20.0          # how long she stays with someone if they don't do anything
LEAVE_TURN_DEG = 120       # turn away this far before searching again
STOP_PAUSE_SEC = 15.0      # after a STOP gesture, no autonomous movement for this long
SKIP_UNKNOWN_SEC = 60.0    # after approaching someone she couldn't recognize, ignore unrecognized faces this long
STEP_SEC = 0.2             # how often the navigator makes a decision


class Navigator:
    """Search / approach / engage loop"""

    def __init__(self, person_to_follow, guard, memory, greet, clock=time.monotonic):
        self.follower, self.guard, self.memory, self.greet = person_to_follow, guard, memory, greet
        self.clock = clock
        self.enabled = False # True if the navigator is allowed to make autonomous decisions: search for people, moving and so on (false if she reacts to gestures)
        self.state = "search"
        self.wait_for = 0.0        # no autonomous decisions before this (a gesture reaction is playing)
        self.look_for = 0.0        # searching: wait until then before the next move
        self.moving = False          # searching: a turn/drive was sent and may still be running
        self.turned_deg = 0          # how far she has turned since she last saw anything new
        self.wait_for_gesture = 0.0
        self.skip_unknown_for = 0.0
        self.approach_unknown = False   # is the person she's approaching unrecognized (no ID)?
        self.approach_returning = False # did she already know the person she's approaching?
        self._running = False
        self._thread = None


    def set_enabled(self, enabled):
        self.enabled = enabled
        self.state, self.turned_deg, self.moving = "search", 0, False
        self.follower.face_body = not enabled  # searching does its own turning (see set_state)
        print(f"Navigation {'on' if enabled else 'off'}")

    def hold(self, seconds):
        """Make no autonomous moves for some time"""
        self.wait_for = max(self.wait_for, self.clock() + seconds)

    def on_gesture(self, gesture, reaction_sec, following):
        """Gesture interrupt the navigation"""
        now = self.clock()
        if gesture == "STOP":
            self.hold(STOP_PAUSE_SEC)
            self.set_state("search")
        elif gesture == "GO_AWAY":
            self.hold(reaction_sec)
            self.set_state("search")
            self.turned_deg = 180  # she already turned around as part of GO_AWAY
        elif gesture == "COME" and following:
            self.approach_unknown = self.follower.current_person is None
            self.approach_returning = False  # they called her over; the greeting comes from that
            self.set_state("approach")
        elif gesture == "COME":
            self.hold(reaction_sec)
            self.set_state("search")
        elif gesture == "WAVE":
            self.hold(reaction_sec)
            self.set_state("engage")
            self.wait_for_gesture = now + reaction_sec + ENGAGE_SEC  # they want to interact: stay

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def close(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)

    def _loop(self):
        while self._running:
            time.sleep(STEP_SEC)
            try:
                self.step()
            except requests.RequestException as error:
                print(f"  Misty didn't respond: {error}")


    def pick(self, faces):
        """The person to approach: the closest one she hasn't talked with, or None."""
        if self.clock() < self.skip_unknown_for:
            faces = [f for f in faces if getattr(f, "person_id", None) is not None]
        return self.memory.closest_new_person(faces)

    def step(self):
        """Make one decision (the thread calls this every STEP_SEC)."""
        now = self.clock()
        if not self.enabled or now < self.wait_for:
            return
        if self.state == "approach":
            self.step_approach(now)
        elif self.state == "engage":
            if now >= self.wait_for_gesture:
                print("Navigation: nothing happened for a while, looking for someone else")
                self.guard.drive(0, SEARCH_TURN_SPEED, SEARCH_TURN_MS * 2, degree=LEAVE_TURN_DEG)
                self.set_state("search")
                self.moving = True
        else:
            self.step_search(now)

    def step_approach(self, now):
        if self.follower.following():
            return  # FaceFollower is still driving toward them
        reason = self.follower.last_follow_reason
        if self.approach_unknown:
            # Couldn't tell who it was: don't walk straight back to the same unrecognized face
            self.skip_unknown_for = now + SKIP_UNKNOWN_SEC
        if reason.startswith("reached"):
            self.greet(self.approach_returning)
            self.set_state("engage")
            self.wait_for_gesture = now + ENGAGE_SEC
        else:
            self.set_state("search")

    def step_search(self, now):
        candidate = self.pick(self.follower.recent_faces())
        if candidate is not None and not self.guard.driving():
            person = getattr(candidate, "person_id", None)
            self.approach_unknown = person is None
            self.approach_returning = person in self.memory.people_processed  # met earlier this run, long enough ago to greet again
            print(f"Navigation: approaching {person or 'someone new'}")
            self.follower.start_following(choose=self.pick)
            self.set_state("approach")
            return
        if self.guard.driving():
            return  # still turning or driving
        if self.moving:
            self.moving = False
            self.look_for = now + LOOK_SEC  # the move just finished: look before moving again
        if now < self.look_for:
            return
        front = self.guard.front_cm()
        if self.turned_deg >= 360 and front is not None and front >= SEARCH_FORWARD_CLEAR_CM:
            print("Navigation: nobody new around here, moving to a new spot")
            self.guard.drive(SEARCH_FORWARD_SPEED, 0, SEARCH_FORWARD_MS)
            self.turned_deg = 0
        else:
            self.guard.drive(0, SEARCH_TURN_SPEED, SEARCH_TURN_MS, degree=SEARCH_STEP_DEG)
            self.turned_deg += SEARCH_STEP_DEG
        self.moving = True

    def set_state(self, state):
        if state != self.state:
            print(f"Navigation: {self.state} -> {state}")
        self.state = state
        # Turning the body to face someone fits engaging with them, but would fight the search turns
        self.follower.face_body = state != "search"
        if state == "search":
            self.moving = False
