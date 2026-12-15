"""Navigator: lets Misty look for people and go to them

    SEARCH  Stop and look around with her head (left, ahead, right; up and down). If she sees
            a new face, turn the body toward it and APPROACH. If not, face ahead and drive
            forward a bit with the head still. Then stop, look around again, and repeat.
            Something in the way: stop, back up, look around, then turn left or right (toward
            the side with more room) and drive on.
    APPROACH Drive to the closest person she hasn't talked with yet who is LOOKING AT HER

    ENGAGE  Greet them ("Hi! I'm Misty! ..." the first time she meets someone, "Did you miss
            me?" after that), then stay for ENGAGE_SEC so they can use gestures or pet her.
            If nothing happens, turn away and search again

Gestures override it:
STOP stops all of it for STOP_PAUSE_SEC,
GO_AWAY makes her search for someone else, COME is handled
by FaceFollower and ends like an approach. All driving goes through the SafetyGuard.
"""

import threading
import time

import requests

SEARCH_FORWARD_SPEED = 10  # forward speed while searching (% of max)
SEARCH_FORWARD_MS = 4000   # how long she drives forward before stopping to look around again
OBSTACLE_TURN_CM = 70      # something in front closer than this: stop and turn away (the guard stops at 50)
OBSTACLE_TURN_DEG = 60     # how far to turn away from an obstacle
SEARCH_TURN_SPEED = 30     # angular velocity while turning (% of max; 20 doesn't move her)
SEARCH_TURN_MS = 3000      # time allowed for one turn
LOOK_SEC = 1.0             # after stopping, wait this long before looking around (video catches up)
ENGAGE_SEC = 25.0          # how long she stays with someone if they don't do anything (restarts on a gesture or pat)
LOOK_STAY_SEC = 3.0        # while they keep looking at her, she stays at least this much longer...
ENGAGE_MAX_SEC = 60.0      # ...but looking alone keeps her at most this long in total
LEAVE_TURN_DEG = 120       # turn away this far before searching again
STOP_PAUSE_SEC = 15.0      # after a STOP gesture, no autonomous movement for this long
SKIP_UNKNOWN_SEC = 60.0    # after approaching someone she couldn't recognize, ignore unrecognized faces this long
STEP_SEC = 0.2             # how often the navigator makes a decision
GREET_WAIT_SEC = 4.0       # after reaching someone, wait up to this long for face recognition before saying hi
MIN_FACE_CONFIDENCE = 0.7       # only approach faces the detector is this sure of (det_score, 0-1)
FOLLOW_MIN_FACE_CONFIDENCE = 0.5  # ...but once driving to them, keep following down to this
TURN_CLEAR_CM = 30         # before turning on the spot, back up only if something in front is closer than this
BACKUP_SPEED = 10          # backing-up speed (% of max): slow, she can't see behind her (6 didn't move her)
BACKUP_MS = 3000           # each back-up lasts this long
MAX_BACKUPS = 4            # back up at most this many times in a row, then turn anyway...
SAME_SIDE_SEC = 20.0       # another obstacle this soon after turning away from one: turn the same way again
MAX_TURNS_IN_A_ROW = 6     # turns away from obstacles (60 degrees each = full circle) without getting anywhere: stuck
TURN_STUCK_CM = 25         # ...unless something is still this close: then she's stuck, and navigation stops
SCAN_POSITIONS = ((0, -25), (35, -25), (35, -10), (0, -10), (-35, -10), (-35, -25)) #heads positions in (yawn, degree)
SCAN_DWELL_SEC = 1.5       # how long she looks in each direction
DRIVE_HEAD = (0, -20)      # where the head looks (and stays) while she drives: ahead, a little up

LOOK_MAX_YAW_DEG = 25      # face turned left/right less than this = looking at Misty
LOOK_MAX_PITCH_DEG = 25    # face tilted up/down less than this = looking at Misty
LOOK_MAX_NOSE_OFFSET = 0.25  # backup if there's no head pose: nose this far off the eyes' middle (in eye distances)
LOOK_HOLD_SEC = 0.7        # must look at her this long first (a glance while walking past doesn't count)
LOOK_LOST_SEC = 2.0        # still counts as interested if they looked away for less than this
LOOK_AGAIN_SEC = 3.0       # someone she already talked with: come back if they keep looking at her this long
LOOK_AFTER_GO_AWAY_SEC = 5.0  # someone who sent her away: come back only if they keep looking this long


def face_center(face):
    x1, y1, x2, y2 = face.bbox[:4]
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def width_of_face(face):
    return max(1.0, face.bbox[2] - face.bbox[0])


def looks_at_misty(face):
    """True if the face is turned toward Misty's camera """
    #check head angle
    pose = getattr(face, "pose", None) # pitch, yaw in degrees
    if pose is not None and len(pose) >= 2:
        pitch, yaw = float(pose[0]), float(pose[1])
        return abs(yaw) <= LOOK_MAX_YAW_DEG and abs(pitch) <= LOOK_MAX_PITCH_DEG
    # if head pose isn't available, check the nose position relative to the eyes (if available)
    kps = getattr(face, "kps", None)  # left eye, right eye, nose, mouth left, mouth right
    if kps is not None and len(kps) >= 3:
        left_eye, right_eye, nose = kps[0], kps[1], kps[2]
        eye_dist = abs(right_eye[0] - left_eye[0])
        if eye_dist > 0: #if it's zero, than something is wrong
            return abs(nose[0] - (left_eye[0] + right_eye[0]) / 2) / eye_dist <= LOOK_MAX_NOSE_OFFSET
    return True


class AttentionTracker:
    """Remembers who has been looking at Misty, and since when"""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.lock = threading.Lock()  # used by the navigator's and FaceFollower's threads
        self.watchers = []  # [{"id", "center", "size", "since", "last"}]: people looking at her

    def _match(self, face, watchers):
        person = getattr(face, "person_id", None) #id
        if person is not None:
            for w in watchers:
                if w["id"] == person:
                    return w
        cx, cy = face_center(face)
        # check nearby detections (same person may be detected with different IDs, or no ID at all)
        near = [w for w in watchers if w["id"] in (None, person)
                and ((cx - w["center"][0]) ** 2 + (cy - w["center"][1]) ** 2) ** 0.5 / w["size"] <= 1.5]
        return min(near, key=lambda w: (cx - w["center"][0]) ** 2 + (cy - w["center"][1]) ** 2, default=None)

    def interested(self, faces):
        """Update with the faces in the latest frame; return the ones interested in Misty."""
        now = self.clock()
        with self.lock:
            unmatched, kept, result = list(self.watchers), [], []
            for face in faces:
                w = self._match(face, unmatched)
                if w is not None:
                    unmatched.remove(w)
                looking = looks_at_misty(face)
                if w is None:
                    if not looking:
                        continue
                    w = {"since": now, "last": now}  # just started looking
                elif not looking and now - w["last"] > LOOK_LOST_SEC:
                    continue  # looked away too long: not interested anymore
                if looking:
                    w["last"] = now
                w["id"], w["center"], w["size"] = getattr(face, "person_id", None), face_center(face), width_of_face(face)
                face.looking_sec = now - w["since"]  # how long they've been looking at her (see Navigator.pick)
                kept.append(w)
                if now - w["since"] >= LOOK_HOLD_SEC:
                    result.append(face)
            # Faces missing from this frame (missed by detection for a moment) are kept briefly
            kept += [w for w in unmatched if now - w["last"] <= LOOK_LOST_SEC]
            self.watchers = kept
            return result


class Navigator:
    """Search / approach / engage loop"""

    def __init__(self, person_to_follow, guard, memory, greet, clock=time.monotonic):
        self.follower, self.guard, self.memory, self.greet = person_to_follow, guard, memory, greet
        self.clock = clock
        self.enabled = False # True if the navigator is allowed to make autonomous decisions: search for people, moving and so on (false if she reacts to gestures)
        self.state = "search"
        self.wait_for = 0.0        # no autonomous decisions before this (a gesture reaction is playing)
        self.moving = False          # searching: a turn/drive was sent and may still be running
        self.last_move = None        # searching: "forward", "turn" or "backup"
        self.turn_dir = 0            # turning away from an obstacle: +1 left, -1 right (0 = not turning)
        self.backups = 0             # back-ups in a row to make room for a turn
        self.avoid = None            # getting around an obstacle: "backup", "backing", "look", "turn", "turning"
        self.turns_in_a_row = 0      # turns away from obstacles since she last drove somewhere freely
        self.last_turn_dir, self.last_turn_at = 0, -1e9  # the last turn away from an obstacle, and when
        self.looking = True          # searching: standing still and looking around
        self.scan_index = -1         # where in SCAN_POSITIONS the head is looking
        self.next_scan = 0.0         # when the head looks in the next direction
        self.wait_for_gesture = 0.0
        self.skip_unknown_for = 0.0
        self.approach_unknown = False   # is the person she's approaching unrecognized (no ID)?
        self.approach_person = None     # ID of who she set out to approach (None if unrecognized)
        self.approach_called = False    # approaching because of COME? (then FaceFollower already spoke)
        self.greet_until = 0.0          # reached someone: say hi once recognized, or at this time at the latest
        self.engaged_at = 0.0           # when she reached the person she's with
        self.attention = AttentionTracker(clock)  # who is looking at her (only they get approached)
        self._running = False
        self._thread = None


    def set_enabled(self, enabled):
        self.enabled = enabled
        self.state, self.turn_dir, self.moving = "search", 0, False
        self.last_move, self.backups, self.avoid = None, 0, None
        self.turns_in_a_row = 0
        self.start_looking(self.clock())
        self.follower.face_body = not enabled  # searching does its own turning (see set_state)
        self.follower.set_engaged(False)
        print(f"Navigation {'on' if enabled else 'off'}")

    def hold(self, seconds):
        """Make no autonomous moves for some time"""
        self.wait_for = max(self.wait_for, self.clock() + seconds)

    def on_gesture(self, gesture, reaction_sec, following):
        """Gesture interrupt the navigation"""
        if gesture == "STOP":
            self.hold(STOP_PAUSE_SEC)
            self.set_state("search")
        elif gesture == "GO_AWAY":
            self.hold(reaction_sec)
            self.set_state("search")  # she already turned around as part of GO_AWAY
        elif gesture == "COME" and following:
            self.approach_unknown = self.follower.current_person is None
            self.approach_called = True  # when she gets there she asks "What is it?" instead of greeting
            self.set_state("approach")
        elif gesture == "COME":
            self.hold(reaction_sec)
            self.set_state("search")

    def interacted(self, busy_sec=0.0):
        """The person she's with did something (a pat): stay another ENGAGE_SEC after it."""
        if self.state == "engage":
            self.wait_for_gesture = max(self.wait_for_gesture, self.clock() + busy_sec + ENGAGE_SEC)

    def finish_engagement(self, after_sec=2.0):
        """They've had their turn: move on shortly, even if they're still looking at her."""
        if self.state == "engage":
            self.wait_for_gesture = self.clock() + after_sec
            self.engaged_at = -1e9  # looking at her no longer keeps her here

    def on_pet(self, busy_sec):
        """A pet reaction started: no autonomous moves while it plays, and stay with them after it."""
        self.hold(busy_sec)
        self.interacted(busy_sec)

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


    def pick(self, faces, min_confidence=MIN_FACE_CONFIDENCE):
        """The person to approach: the closest one who is looking at her and she hasn't
        talked with, or None. (Also used while approaching: if they stop looking, she stops.)"""
        # Unsure detections are often not faces at all (a picture, a pattern): don't drive to them
        faces = [f for f in faces if getattr(f, "det_score", 1.0) >= min_confidence]
        faces = self.attention.interested(faces)  # only people looking at her (respecting attention)
        if self.clock() < self.skip_unknown_for:
            faces = [f for f in faces if getattr(f, "person_id", None) is not None]
        return max((f for f in faces if self.wants_her(f)), key=width_of_face, default=None)

    def keep_following(self, faces):
        """While driving to someone: the same choice as pick, but less strict about how sure the
        detector is. Their face is often detected at 0.5-0.7 while she moves, and dropping it made her
        give up ("lost sight of your face") on most approaches."""
        return self.pick(faces, FOLLOW_MIN_FACE_CONFIDENCE)

    def wants_her(self, face):
        """Someone she hasn't talked with yet, or someone she has already been with who keeps looking
        at her (they may still want her, even after sending her away: they changed their mind)."""
        person = getattr(face, "person_id", None)
        last = self.memory.last_interaction(person)
        if last is None:
            return True
        looking = getattr(face, "looking_sec", 0.0)
        if last == "sent away":
            return looking >= LOOK_AFTER_GO_AWAY_SEC
        return looking >= LOOK_AGAIN_SEC

    def step(self):
        """Make one decision (the thread calls this every STEP_SEC)."""
        now = self.clock()
        if not self.enabled or now < self.wait_for:
            return
        if self.state == "approach":
            self.step_approach(now)
        elif self.state == "engage":
            if self.greet_until:
                self.step_greet(now)
            if (now - self.engaged_at < ENGAGE_MAX_SEC
                    and self.attention.interested(self.follower.recent_faces())):
                # Someone is still looking at her: they may still want her, stay a bit longer
                self.wait_for_gesture = max(self.wait_for_gesture, now + LOOK_STAY_SEC)
            if now >= self.wait_for_gesture and not self.guard.driving():
                if self.room_to_turn():
                    print("Navigation: nothing happened for a while, looking for someone else")
                    self.guard.drive(0, SEARCH_TURN_SPEED, SEARCH_TURN_MS * 2, degree=LEAVE_TURN_DEG)
                    self.set_state("search")
                    self.moving = True
        else:
            self.step_search(now)

    def step_greet(self, now):
        """She reached someone: say hi as soon as face recognition knows who they are (hi is once
        per person, so it must go to the right one). If it can't tell within GREET_WAIT_SEC, greet
        anyway, as the person she set out to approach (or as someone unrecognized)."""
        person = self.follower.current_person
        if person is None and now < self.greet_until:
            return  # give recognition a moment: the face is close and clear now
        self.greet_until = 0.0
        self.greet(person or self.approach_person)

    def step_approach(self, now):
        if self.follower.following():
            return  # FaceFollower is still driving toward them
        reason = self.follower.last_follow_reason
        if self.approach_unknown:
            # Couldn't tell who it was: don't walk straight back to the same unrecognized face
            self.skip_unknown_for = now + SKIP_UNKNOWN_SEC
        if reason.startswith("reached"):
            if not self.approach_called:
                # Say hi once she knows who this is (see step_greet), so it counts for the right person
                self.greet_until = now + GREET_WAIT_SEC
            # (after COME, FaceFollower already asked "What is it?": no second greeting)
            self.set_state("engage")
            self.wait_for_gesture, self.engaged_at = now + ENGAGE_SEC, now
        else:
            self.set_state("search")

    def step_search(self, now):
        """Stop and look around; if nobody's there, drive forward (or turn away from what's in
        front), then stop and look around again."""
        candidate = self.pick(self.follower.recent_faces())
        if candidate is not None and (not self.guard.driving() or self.last_move == "forward"):
            if self.guard.driving():
                self.guard.cancel()  # stop driving on: she has seen someone
            if self.follower.face_head_direction():
                # She saw them with her head turned: turn the body that way first, then approach
                self.last_move, self.moving = "turn", True
                return
            person = getattr(candidate, "person_id", None)
            self.approach_unknown = person is None
            self.approach_person = person
            self.approach_called = False  # her own approach: she greets when she gets there
            print(f"Navigation: approaching {person or 'someone new'}")
            self.follower.start_following(choose=self.keep_following)
            self.set_state("approach")
            return
        front = self.guard.front_cm()
        if self.guard.driving():
            if self.last_move == "forward" and front is not None and front < OBSTACLE_TURN_CM:
                self.guard.cancel()  # something ahead: stop now
                self.begin_avoiding(front)
            else:
                return  # still driving, backing up or turning
        if self.moving:
            self.moving = False
            if self.avoid == "backing" and self.backups:
                self.avoid = "turn"  # backed away after a blocked turn: try the turn again
            elif self.avoid == "backing":
                self.avoid = "look"  # backed away from it: now look around
                self.start_looking(now)
            elif self.avoid == "turning" and self.guard.last_end_reason.startswith("stopped turning"):
                # Too close to turn (her front corners would hit it): back up again, then retry
                self.backups += 1
                if self.backups > MAX_BACKUPS:
                    print("Navigation: stuck, she can't turn away from what's in front even after backing up. "
                          "Navigation is off: move her (or the obstacle) and press n to start again.")
                    self.set_enabled(False)
                    return
                self.avoid = "backup"
            elif self.avoid == "turning":
                self.avoid, self.backups = None, 0  # turned away from it: carry on
            elif self.avoid is None and self.last_move == "forward":
                self.turns_in_a_row = 0  # drove the whole way without an obstacle: she's getting somewhere
                self.start_looking(now)  # she stopped somewhere new: look around before moving on
        if self.looking:
            self.step_look(now)
            if self.looking:
                return
            if self.avoid == "look":
                self.avoid = "turn"
        if self.avoid == "backup":
            if self.guard.rear_bumped():
                print("Navigation: something is behind her too, not backing up")
                self.avoid = "look"
                self.start_looking(now)
                return
            print("Navigation: backing up from the obstacle")
            self.guard.drive(-BACKUP_SPEED, 0, BACKUP_MS)
            self.avoid, self.last_move, self.moving = "backing", "backup", True
            return
        if self.avoid == "turn":
            if self.turns_in_a_row >= MAX_TURNS_IN_A_ROW:
                # Turned all the way round without getting anywhere: obstacles everywhere
                print("Navigation: stuck, obstacles all around (turned a full circle without finding a way). "
                      "Navigation is off: move her and press n to start again.")
                self.set_enabled(False)
                return
            self.turns_in_a_row += 1
            self.last_turn_dir, self.last_turn_at = self.turn_dir, now
            print(f"Navigation: turning {'left' if self.turn_dir > 0 else 'right'} to get around the obstacle")
            self.guard.drive(0, self.turn_dir * SEARCH_TURN_SPEED, SEARCH_TURN_MS,
                             degree=self.turn_dir * OBSTACLE_TURN_DEG)
            self.avoid, self.last_move, self.moving = "turning", "turn", True
            return
        if front is None:
            return  # no distance readings (the guard won't drive without them)
        if front < OBSTACLE_TURN_CM:
            if self.last_move == "turn" and self.turn_dir:
                self.avoid = "turn"  # just turned and it's still in the way: keep turning the same way
            else:
                self.begin_avoiding(front)
            return
        self.turn_dir = 0
        print("Navigation: nobody here, driving forward")
        self.guard.drive(SEARCH_FORWARD_SPEED, 0, SEARCH_FORWARD_MS, steer=False)  # straight: obstacles are handled here
        self.last_move, self.moving = "forward", True

    def begin_avoiding(self, front):
        """Something is in the way: stop, back up, look around, then turn left or right."""
        if self.last_turn_dir and self.clock() - self.last_turn_at < SAME_SIDE_SEC:
            # Just turned away from another obstacle: turn the same way again. Choosing afresh made her
            # go left-right-left-right between two walls (e.g. in a corner)
            self.turn_dir = self.last_turn_dir
        else:
            left, right = self.guard.sensor_cm("front_left"), self.guard.sensor_cm("front_right")
            self.turn_dir = 1 if (left or 0) >= (right or 0) else -1
        print(f"Navigation: obstacle {front:.0f} cm ahead, stopping; will turn {'left' if self.turn_dir > 0 else 'right'}")
        self.avoid, self.backups = "backup", 0

    def start_looking(self, now):
        """Begin looking around from where she stands (she isn't moving)."""
        self.looking, self.scan_index = True, -1
        self.next_scan = now + LOOK_SEC  # let the video catch up after the move first

    def step_look(self, now):
        """Look in each of SCAN_POSITIONS in turn (left, ahead, right; up and down), then face
        ahead again so the head stays still while she drives. Sets self.looking = False when done."""
        if now < self.next_scan:
            return
        self.scan_index += 1
        if self.scan_index < len(SCAN_POSITIONS):
            self.follower.look_to(*SCAN_POSITIONS[self.scan_index])
            self.next_scan = now + SCAN_DWELL_SEC
        else:
            self.follower.look_to(*DRIVE_HEAD)
            self.looking = False

    def room_to_turn(self):
        """Turning on the spot swings her front corners out, and the distance sensors aren't
        checked during turns. If something is close in front, back up a little first.
        Returns True if she can turn now, False if she started backing up instead."""
        front = self.guard.front_cm()
        if front is not None and front < TURN_CLEAR_CM and self.guard.rear_bumped():
            print(f"Navigation: stuck, something {front:.0f} cm in front and she just bumped into something "
                  "behind her. Navigation is off: move her and press n to start again.")
            self.backups = 0
            self.set_enabled(False)
            return False
        if front is not None and front < TURN_STUCK_CM and self.backups >= MAX_BACKUPS:
            # Backing up didn't get her away from it, and turning this close would hit it
            print(f"Navigation: stuck, something stays {front:.0f} cm in front even after backing up. "
                  "Navigation is off: move her (or the obstacle) and press n to start again.")
            self.backups = 0
            self.set_enabled(False)
            return False
        if front is None or front >= TURN_CLEAR_CM or self.backups >= MAX_BACKUPS:
            self.backups = 0
            return True
        self.backups += 1
        print(f"Navigation: something {front:.0f} cm in front, backing up before turning")
        self.guard.drive(-BACKUP_SPEED, 0, BACKUP_MS)
        return False

    def set_state(self, state):
        if state != self.state:
            print(f"Navigation: {self.state} -> {state}")
        self.state = state
        if state != "engage":
            self.greet_until = 0.0  # left before saying hi (e.g. GO_AWAY): don't say it later
        # Turning the body to face someone fits engaging with them, but would fight the search turns
        self.follower.face_body = state != "search" or not self.enabled  # navigation off: always allowed
        self.follower.set_engaged(state == "engage")  # eye contact with the person she's with, only them
        if state == "search":
            self.moving = False
            self.avoid = None
            self.last_move = None  # so a gesture's own drive (e.g. GO_AWAY's turn) isn't cancelled
            self.start_looking(self.clock())
