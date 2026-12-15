"""Checkpoint 2 demo: 
Misty reacts to hand gestures and to being petted.

Hand gestures (seen by the camera):
    STOP    -> Misty stops driving and freezes her head (also cuts a COME short, but not a GO_AWAY)
    COME    -> Misty drives toward the face of the person who called (the face closest to
               the beckoning hand), turning to keep it ahead of her, and stops 50 cm away
               (or, if she can't see a face, drives forward until something is 50 cm ahead,
               slowly lifting her head to look up at you)
    GO_AWAY -> Misty backs up for 1.5 seconds, says goodbye and turns around (180 degrees)

Face tracking (see ./Greeting/face_tracking.py):
    Misty turns her head toward the closest face within 3 m, and remembers new faces.
    During COME she follows your face at any distance. It pauses after STOP and during
    GO_AWAY. Needs insightface; turn off with --no-faces.

Pet interactions (Misty's touch sensors, see ./PetInteractions):
    Head pat -> happy/playful reaction (says something, plays an action like "hug" or "love")
    Chin pat -> curious/playful reaction ("surprise", "admire", ...)
    Every 3rd head pat -> excited: "walk-happy" dance, then back to neutral
    Misty ignores touches for 3 s after reacting.
    With --llm, Gemini writes the reactions (needs GEMINI_API_KEY in .env); presets are the fallback.

"""
import argparse
import os
import sys
import threading
import time
import random
import traceback
from pathlib import Path
import queue

import cv2
import mistyPy.RobotCommands
import requests
from mistyPy.Events import Events
from mistyPy.Robot import Robot

# Reuse the gesture code from ./GesturePreception, the pet logic from ./PetInteractions and the face tracking from ./Greeting
SKILLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SKILLS_DIR / "GesturePreception"))
sys.path.insert(0, str(SKILLS_DIR / "PetInteractions"))
sys.path.insert(0, str(SKILLS_DIR / "Greeting"))
from gesture_tracking.perception import GesturePerception
from llm_responder import LLMResponder
from navigator import Navigator
from people_memory import PeopleMemory
from pet_personality import PetPersonality
from safety_guard import SafetyGuard
from touch_listener import TouchListener

# --- Reaction settings ---> we can change these ones
VIDEO_PORT = 1936
VIDEO_WIDTH, VIDEO_HEIGHT = 640, 480
NO_VIDEO_WARN_SEC = 10  # warn if no camera frames arrive for this long
VIDEO_LOST_SEC = 3      # navigating and no camera frames for this long: pause navigation
CAMERA_ROTATION = cv2.ROTATE_90_CLOCKWISE
COME_SPEED = 12
COME_TIME_MS = 5000
COME_ARRIVE_LINES = (   # after COME, when she gets to the person, she says one of these (picked at random)
    "What is it?",
    "Okay, what do you need now?",
    "I'm here! What's up?",
)
GO_AWAY_SPEED = 10       # backing up: slow, she can't see behind her (6 didn't move her, 15 was too fast)
GO_AWAY_BACKUP_MS = 1500
TURN_DEGREES = 180
TURN_SPEED = 30          # angular velocity, % of Misty's top turning speed
TURN_TIME_MS = 6000      # how long the turn may take (the guard won't turn faster than 30 degrees/s anyway)
GOODBYE_SEC = 2.5        # how long saying GOODBYE takes; the turn starts after it
GO_AWAY_TIME_MS = GO_AWAY_BACKUP_MS + GOODBYE_SEC * 1000 + TURN_TIME_MS
ARM_UP, ARM_DOWN = -80, 90
DEFAULT_EYES = "e_DefaultContent.jpg"  # Misty's default face
GREET_MIN_SEC = 2.0           # the greeting pose stays at least this long...
SPEAK_SEC_PER_CHAR = 0.08     # ...or as long as she talks (estimated), then reset_pose

HEAD_LEVEL = 0 
HEAD_UP = -25 
STOP_FREEZE_SEC = 3.0   # after STOP, face tracking leaves the head still this long
FACE_CHECK_SEC = 0.2    # pause between face checks, so gesture detection keeps enough CPU
REFIND_AFTER_SEC = 1.0  # with someone and their face out of view this long: look for it again
REFIND_EVERY_SEC = 1.2  # ...trying a new head position this often
REFIND_UP_DEG = 15      # ...the second try looks this much higher than where she last saw them
GESTURE_FACE_RECENT_SEC = 15.0  # with someone: GO_AWAY counts if she saw their face this recently
FACE_SEEN_SEC = 1.5     # COME follows the face if it was seen this recently, else uses the fixed drive and head lift

# --- Following the person during COME ---
SAFE_DISTANCE_CM = 60   # Misty stops this far from the person's face (by face size: works for people sitting)
PERSON_ARRIVE_CM = 60   # ...or when the distance sensors see them this close (standing people: the face is
                        # too high above her to measure that way). Far enough that their face stays in view.
                        # Keep it above safety_guard's PERSON_STOP_CM (40), or the guard pauses her before
                        # she counts as arrived and she never greets
SLOW_DOWN_CM = 50       # she starts slowing down this much before the safe distance
FOLLOW_MIN_SPEED = 5    # slowest she drives while still approaching
FOLLOW_MAX_SEC = 20     # she gives up following after this long
FOLLOW_DRIVE_MS = 1500  # each drive command lasts this long, so she stops by herself if updates stop coming
FOLLOW_TURN_GAIN = 1.0  # turning speed (% of max) per degree the face is off to the side
FOLLOW_MAX_TURN = 20    # fastest she turns toward the face (% of max)

# --- Turning the body to face a person (head turns first, body follows) ---
BODY_TURN_START_DEG = 15    # turn the body if the person is more than this far to one side...
BODY_TURN_START_CLOSE_DEG = 35  # ...or this far if they're close (the head alone can follow them up to ~40)
BODY_CLOSE_CM = 100         # "close": within this distance (face size or distance sensors)
PET_BODY_HOLD_SEC = 6.0     # after a pat, no body turns for this long (the reaction, then back to default)
BODY_TURN_HOLD_SEC = 0.6    # ...for this long (so she doesn't spin toward everyone walking past)
BODY_TURN_HOLD_CLOSE_SEC = 1.5  # ...or this long if they're close (no swinging at every small move)
BODY_FACE_MAX_CM = 200      # only for people within this distance
BODY_TURN_SPEED = 30        # angular velocity while turning to face someone (% of max; 20 doesn't move her)
BODY_TURN_DEG_PER_SEC = 45  # how fast she turns, to time the head moving back to center
BODY_TURN_SIGN = 1          # if she turns AWAY from the person, change this to -1
BODY_SETTLE_SEC = 0.8       # after a turn, wait this long before looking again (video catches up)
BODY_STOP_SEC = 15.0        # after STOP, no body turns for this long
ARRIVE_MATCH_CM = 250   # the face may be this much farther than the sensor reading (a standing person's face
                        # is high above her camera: at 30 cm it measured ~2 m, and with 120 she never "arrived",
                        # paused, lost sight of the face and gave up); much more means something else is in between
REQUEST_TIMEOUT_SEC = 3

# --- Who made the gesture (matching the hand to a face) ---
CALLER_MAX_FACE_WIDTHS = 4.0  # the hand must be within this many face widths of a face to be that person's
KEEP_TRACK_FACE_WIDTHS = 3.0  # following someone unrecognized: the face may move this far between checks


# --- Idle behavior settings (only while navigation is off and she sees no face) ---
IDLE_AFTER_SEC = 6.0           # quiet time after any reaction before idling starts
IDLE_MIN_GAP_SEC = 3.0         # random pause between idle moves
IDLE_MAX_GAP_SEC = 7.0
IDLE_YAW_RANGE = 40            # how far Misty looks left/right, degrees
IDLE_PITCH_RANGE = (-12, 8)    # up/down glance range, degrees
IDLE_LED = (80, 80, 255)       # calm idle color

BUSY_SEC = {
    "STOP": 0.5,
    "COME": COME_TIME_MS / 1000 + 0.5,
    "GO_AWAY": GO_AWAY_TIME_MS / 1000 + 1.0,
    "PET": 3.0,
}


# --- Pet reaction settings ---
PET_LED_COLORS = {          # LED color per emotion, (red, green, blue)
    "happy": (255, 105, 180),
    "playful": (255, 140, 0),
    "curious": (255, 255, 0),
    "excited": (160, 32, 240),
}
EXCITED_DANCE_SEC = 2.0     # how long "walk-happy" plays before Misty resets to neutral
PET_RESET_SEC = 4.0         # other pet reactions: back to the default look after this long
PET_HOLD_SEC = 4.0          # navigation waits this long after a pet reaction starts

# How long each gesture reaction takes, so navigation waits for it to finish
REACTION_SEC = {"STOP": STOP_FREEZE_SEC, "COME": COME_TIME_MS / 1000, "GO_AWAY": GO_AWAY_TIME_MS / 1000}


def request_with_timeout(verb, url, **kwargs):
    kwargs.setdefault("timeout", REQUEST_TIMEOUT_SEC)
    return requests.request(verb, url, **kwargs)


# The SDK sends commands with no timeout, so an unreachable Misty would freeze
# gesture detection (including STOP) for ~20 s per command. Give it a limit.
mistyPy.RobotCommands.request = request_with_timeout

# Ask OpenCV's video decoder not to buffer Misty's stream, to cut delay.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "fflags;nobuffer|flags;low_delay")


def check(response):
    """Warn if Misty answered a command with an error (the SDK doesn't raise)."""
    if not response.ok:
        print(f"  Misty returned an error: {response.status_code} {response.text[:100]}")


def greet(misty, text="Hi! I'm Misty! How are you doing today?"):
    """Greeting when she reaches someone: green LED, raise the right arm and say text.
    When she's done talking, everything goes back to her default look (see reset_pose)."""
    check(misty.change_led(red=0, green=255, blue=0))
    check(misty.move_arms(rightArmPosition=ARM_UP, rightArmVelocity=80))
    if text:
        check(misty.speak(text=text))
    # Speaking doesn't block, so estimate how long it takes, then reset
    done_sec = max(GREET_MIN_SEC, len(text or "") * SPEAK_SEC_PER_CHAR + 1.0)
    threading.Timer(done_sec, lambda: reset_pose(misty)).start()


def reset_pose(misty):
    """Back to her default look: both arms down, default eyes, calm LED."""
    try:
        check(misty.move_arms(leftArmPosition=ARM_DOWN, rightArmPosition=ARM_DOWN,
                              leftArmVelocity=50, rightArmVelocity=50))
        check(misty.display_image(fileName=DEFAULT_EYES))
        check(misty.change_led(*IDLE_LED))
    except requests.RequestException as error:
        print(f"  Misty didn't respond: {error}")


def move_head(misty, pitch, seconds):
    """Tilt Misty's head to pitch (degrees), taking the given number of seconds."""
    check(misty.move_head(pitch=pitch, roll=0, yaw=0, duration=seconds, units="degrees"))


turn_timer = None  # pending timer for GO_AWAY's next step (goodbye, then turn)


def cancel_turn():
    """Forget GO_AWAY's pending steps, so they can't start during a newer reaction (or after STOP)."""
    global turn_timer
    if turn_timer:
        turn_timer.cancel()
        turn_timer = None


def come_forward(misty, guard):
    """COME when Misty can't see a face: drive forward, slowly lifting her head, and stop
    SAFE_DISTANCE_CM from whatever is in front (her distance sensors), or after COME_TIME_MS.
    When she gets there, she asks what they want."""
    check(misty.change_led(red=0, green=0, blue=255))
    move_head(misty, HEAD_UP, COME_TIME_MS / 1000)

    def on_arrive(reason):
        guard.on_finish = None  # only for this drive
        if reason.startswith("arrived"):
            text = random.choice(COME_ARRIVE_LINES)
            threading.Thread(target=lambda: check(misty.speak(text=text)), daemon=True).start()
    guard.on_finish = on_arrive

    guard.drive(COME_SPEED, 0, COME_TIME_MS, arrive_cm=SAFE_DISTANCE_CM)


def go_away(misty, guard):
    """Back up for a second, then say goodbye, then turn around. Each step waits for the one before."""
    global turn_timer
    check(misty.change_led(red=255, green=80, blue=0))
    guard.drive(-GO_AWAY_SPEED, 0, GO_AWAY_BACKUP_MS)
    turn_timer = threading.Timer(GO_AWAY_BACKUP_MS / 1000, lambda: say_bye(misty, guard))
    turn_timer.start()


def say_bye(misty, guard):
    global turn_timer
    try:
        check(misty.speak(text="Bye! Have a wonderful day!"))
    except requests.RequestException as error:
        print(f"  Misty didn't respond: {error}")
    turn_timer = threading.Timer(GOODBYE_SEC, lambda: turn_around(guard))
    turn_timer.start()


def turn_around(guard):
    try:
        guard.drive(0, TURN_SPEED, TURN_TIME_MS, degree=TURN_DEGREES)
    except requests.RequestException as error:
        print(f"  Misty didn't respond: {error}")


def load_face_tracking():
    """Import Greeting/face_tracking.py, or return None if it can't load"""
    try:
        import face_tracking
    except ImportError as error:
        print(f"Face tracking is off, it couldn't load: {error}")
        return None
    return face_tracking


def face_center(face):
    x1, y1, x2, y2 = face.bbox[:4]
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def face_size(face):
    return max(1.0, face.bbox[2] - face.bbox[0])


def gesturer_face(faces, hand):
    """The face of the person who made the gesture: the face closest to the hand, or None.

    hand: (x, y) of the palm in the same picture as the faces.
    Distance is counted in face widths, so it works for people near and far: a hand raised
    next to someone's head is about 1-3 face widths away from their face.
    """
    if hand is None:
        return None
    best, best_dist = None, CALLER_MAX_FACE_WIDTHS
    for face in faces:
        cx, cy = face_center(face)
        dist = ((cx - hand[0]) ** 2 + (cy - hand[1]) ** 2) ** 0.5 / face_size(face)
        if dist <= best_dist:
            best, best_dist = face, dist
    return best


class SamePerson:
    """A choose function for FaceFollower: keep following one person, not just whoever is closest.

    Finds them by their ID if they're recognized; otherwise (or if the ID is missing in this
    frame) by position: the face nearest to where they were last time.
    """

    def __init__(self, face):
        self.person_id = getattr(face, "person_id", None)
        self.center, self.size = face_center(face), face_size(face)

    def __call__(self, faces):
        found = None
        if self.person_id is not None:
            found = next((f for f in faces if getattr(f, "person_id", None) == self.person_id), None)
        if found is None:
            def moved(f):
                cx, cy = face_center(f)
                return ((cx - self.center[0]) ** 2 + (cy - self.center[1]) ** 2) ** 0.5 / self.size
            # (never someone else she recognizes as a different person)
            near = [f for f in faces if moved(f) <= KEEP_TRACK_FACE_WIDTHS
                    and getattr(f, "person_id", None) in (None, self.person_id)]
            found = min(near, key=moved, default=None)
        if found is not None:
            self.center, self.size = face_center(found), face_size(found)
        return found


class FaceFollower:
    """Turns Misty's head toward the closest face (Greeting/face_tracking.py), and
    during COME drives her toward that face, stopping SAFE_DISTANCE_CM away.

    Uses the same camera frames as gesture detection, because Misty can't stream
    video and take pictures at the same time
    """

    def __init__(self, misty, guard, memory, perception, face_tracking):
        self.misty = misty
        self.guard = guard             # all driving goes through the safety guard
        self.memory = memory           # who Misty has talked with this run
        self.current_person = None     # ID of the face she's looking at (None if not recognized yet)
        self.perception = perception
        self.face_tracking = face_tracking
        self.recognizer = face_tracking.FaceRecognizer()
        self.head = face_tracking.HeadController()
        self.lock = threading.Lock()   # held while sending drive commands, so STOP always comes after them
        self.paused_until = 0.0
        self.following_until = 0.0     # during COME: drive toward the face until then
        self.follow_finished = False   # set when following ends by itself (reached the person, lost them, too long)
        self.last_follow_reason = ""   # why the last following ended ("reached you ...", "lost sight ...")
        self.choose = None             # while following: picks which face to follow (default: the closest)
        self.last_face_time = 0.0      # when a face was last seen, at any distance
        self.faces, self.faces_time = [], 0.0  # every face in the latest checked frame, and when
        self.face_body = True          # may she turn her body to face people? (off while the navigator searches)
        self.engaged = False           # with someone (ENGAGE): keep looking at them whatever the distance
        self.engage_choose = None      # ...and only at them: finds that person among the faces (SamePerson)
        self.last_target = None        # the last face she looked at
        self.last_seen_head = (0.0, HEAD_UP)  # head position when she last saw the person (to find them again)
        self.refind_step, self.next_refind = 0, 0.0
        self.body_hold_until = 0.0     # no body turns before this (after STOP)
        self.off_side_since = None     # when the person first was well off to one side
        self.head_at_limit = False     # face_tracking said the head can't turn further (its body_turn > 0)
        self.running = True
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def pause(self, seconds, yaw=None, pitch=None):
        """Leave the head to a gesture reaction for a while (also ends following).

        yaw/pitch: where the reaction leaves the head, so tracking continues from there.
        """
        with self.lock:
            self.paused_until = time.monotonic() + seconds
            self.following_until = 0.0
            self.choose = None
            if pitch is not None:
                self.head.reset(yaw=yaw, pitch=pitch)

    def sees_face(self):
        """True if a face was seen in the last FACE_SEEN_SEC seconds."""
        return time.monotonic() - self.last_face_time < FACE_SEEN_SEC

    def recent_faces(self, max_age_sec=FACE_SEEN_SEC):
        """Every face from the latest checked frame, if it's recent enough (else [])."""
        with self.lock:
            return list(self.faces) if time.monotonic() - self.faces_time < max_age_sec else []

    def gesturer(self):
        """The face of whoever made the last gesture (matched by where their hand was), or None."""
        return gesturer_face(self.recent_faces(), self.perception.last_event_hand)

    def gesturer_id(self):
        """ID of whoever made the last gesture; if that can't be told, the face she's looking at."""
        face = self.gesturer()
        return getattr(face, "person_id", None) if face else self.current_person

    def follow_gesturer(self):
        """COME: follow the person who called, not just the closest face."""
        caller = self.gesturer()
        if caller is None:
            print("COME: couldn't tell whose hand it was, following the closest face")
            self.start_following()
            return
        person = getattr(caller, "person_id", None)
        print(f"COME: {person or 'someone'} called, going to them")
        self.start_following(choose=SamePerson(caller))
        with self.lock:
            self.current_person = person  # so the navigator knows who she's approaching right away

    def following(self):
        return time.monotonic() < self.following_until

    def hold_body(self, seconds):
        """Don't turn the body toward anyone for a while (e.g. after STOP)."""
        with self.lock:
            self.body_hold_until = time.monotonic() + seconds
            self.off_side_since = None

    def face_with_body(self, target, distance_cm, frame_w, now):
        """If the person has been well off to one side for a moment, turn the body to face
        them while the head turns back to center, so her eyes stay on them the whole time.
        Returns True if a turn started. Call with self.lock held."""
        person = getattr(target, "person_id", None)
        if (not self.face_body or now < self.body_hold_until or self.guard.driving()
                or not 0 < distance_cm <= BODY_FACE_MAX_CM
                or self.memory.last_interaction(person) == "sent away"):
            self.off_side_since = None
            return False
        error_x = (target.bbox[0] + target.bbox[2]) / 2 - frame_w / 2
        # Where the person is compared with where her body points: the head's yaw plus
        # how far off center they are in the picture (+ = to her left)
        side_deg = self.head.yaw + self.face_tracking.YAW_SIGN * error_x * self.face_tracking.DEG_PER_PIXEL
        # Someone close (e.g. petting her): let the head follow them and turn the body only if they're
        # well off to the side, so she doesn't swing around next to their hands and legs
        front_cm = self.guard.front_cm()
        close = distance_cm <= BODY_CLOSE_CM or (front_cm is not None and front_cm <= BODY_CLOSE_CM)
        if abs(side_deg) < (BODY_TURN_START_CLOSE_DEG if close else BODY_TURN_START_DEG):
            self.off_side_since = None
            return False
        if self.off_side_since is None:
            self.off_side_since = now
        hold_sec = BODY_TURN_HOLD_CLOSE_SEC if close else BODY_TURN_HOLD_SEC
        if now - self.off_side_since < hold_sec and not self.head_at_limit:
            return False  # wait a moment, unless the head is already at its limit: then turn right away
        self.off_side_since = None

        print(f"Turning to face {person or 'you'} ({abs(side_deg):.0f} degrees {'left' if side_deg > 0 else 'right'})")
        self.turn_body(side_deg, now)
        return True

    def turn_body(self, side_deg, now):
        """Turn the body side_deg degrees (+ = left) while the head turns back to center,
        so her eyes stay on what she was looking at. Call with self.lock held."""
        side_deg = float(side_deg)  # from numpy face data: plain float so it can be sent as JSON
        turn_sec = max(0.8, abs(side_deg) / BODY_TURN_DEG_PER_SEC)
        direction = BODY_TURN_SIGN * (1 if side_deg > 0 else -1)
        self.guard.drive(0, direction * BODY_TURN_SPEED, round(turn_sec * 1000), degree=direction * round(abs(side_deg)))
        self.head.reset(yaw=0, pitch=self.head.pitch)
        self.head_at_limit = False
        check(self.misty.move_head(pitch=float(self.head.pitch), roll=0, yaw=0, duration=turn_sec, units="degrees"))
        self.paused_until = now + turn_sec + BODY_SETTLE_SEC  # frames during the turn are blurred and late

    def head_yaw(self):
        with self.lock:
            return self.head.yaw

    def look_to(self, yaw, pitch):
        """Turn the head to this yaw (+ = left) and pitch (- = up), e.g. to look around while searching."""
        with self.lock:
            self.head.reset(yaw=yaw, pitch=pitch)
            check(self.misty.move_head(pitch=float(pitch), roll=0, yaw=float(yaw),
                                       velocity=self.face_tracking.HEAD_VELOCITY, units="degrees"))

    def face_head_direction(self):
        """Turn the body to where the head is looking (the head comes back to center)."""
        with self.lock:
            yaw = self.head.yaw
            if abs(yaw) >= BODY_TURN_START_DEG:
                print(f"Turning toward the face she saw ({abs(yaw):.0f} degrees {'left' if yaw > 0 else 'right'})")
                self.turn_body(yaw, time.monotonic())
            return abs(yaw) >= BODY_TURN_START_DEG

    def start_following(self, choose=None):
        """COME: drive toward the face and stop SAFE_DISTANCE_CM away from it.
        The body turns toward the face, so the head looks straight ahead (yaw 0) and only tilts.

        choose: optional function(faces) -> the face to follow, or None. The navigator uses it
        to approach the closest person Misty hasn't talked with yet; by default it's the closest face.
        """
        with self.lock:
            self.paused_until = 0.0
            self.follow_finished = False
            self.last_follow_reason = ""  # so an old result can't be mistaken for this one's
            self.choose = choose
            self.following_until = time.monotonic() + FOLLOW_MAX_SEC
            self.head.reset(yaw=0, pitch=self.head.pitch)
            check(self.misty.move_head(pitch=float(self.head.pitch), roll=0, yaw=0,
                                       velocity=self.face_tracking.HEAD_VELOCITY, units="degrees"))

    def stop_following(self, reason):
        """End COME and stop driving. Call with self.lock held."""
        self.following_until = 0.0
        self.follow_finished = True
        self.last_follow_reason = reason
        self.choose = None
        print(f"COME finished: {reason}")
        self.guard.cancel()
        if reason.startswith("reached"):
            self.memory.mark(self.current_person, "talked")

    def drive_toward(self, target, distance_cm, frame_w):
        """One step of following: steer toward the face, slow down near it. Call with self.lock held."""
        if distance_cm <= SAFE_DISTANCE_CM:
            self.stop_following(f"reached you ({distance_cm:.0f} cm away)")
            return
        # The distance sensors measure for real, but they can't tell the person from something
        # (or someone) in between. If they roughly agree with the face's distance, we've arrived;
        # if they say much closer, something is in the way and the guard pauses for it instead.
        front_cm = self.guard.front_cm()
        if front_cm is not None and front_cm <= PERSON_ARRIVE_CM and distance_cm <= front_cm + ARRIVE_MATCH_CM:
            self.stop_following(f"reached you ({front_cm:.0f} cm away, by distance sensor)")
            return
        error_x = (target.bbox[0] + target.bbox[2]) / 2 - frame_w / 2
        side_deg = self.face_tracking.YAW_SIGN * error_x * self.face_tracking.DEG_PER_PIXEL  # + = face is to her left
        turn = max(-FOLLOW_MAX_TURN, min(FOLLOW_MAX_TURN, FOLLOW_TURN_GAIN * float(side_deg)))
        speed = COME_SPEED * min(1.0, (distance_cm - SAFE_DISTANCE_CM) / SLOW_DOWN_CM)
        speed = max(FOLLOW_MIN_SPEED, speed)
        self.guard.drive(round(speed), round(turn), FOLLOW_DRIVE_MS, target_cm=distance_cm, steer=False)

    def loop(self):
        face_tracking = self.face_tracking
        while self.running:
            time.sleep(FACE_CHECK_SEC)
            frame = self.perception.last_frame
            if frame is None or time.monotonic() < self.paused_until:
                continue
            try:
                faces, target, distance_cm = self.recognizer.find_closest(frame)
            except Exception as error:
                print(f"  Face tracking error: {error}")
                continue
            command = None
            try:
                with self.lock:
                    now = time.monotonic()
                    if now < self.paused_until:
                        continue  # a gesture reaction started while we were looking
                    self.faces, self.faces_time = faces, now
                    if self.following() and self.choose:
                        target = self.choose(faces)  # e.g. the closest person she hasn't met yet
                        distance_cm = (face_tracking.estimate_distance_cm(target.bbox, frame.shape[1])
                                       if target else 0.0)
                    if self.engaged and not self.following():
                        # With someone: look at (and turn toward) only them, not whoever is biggest in the picture
                        target = self.engaged_face(faces)
                        distance_cm = (face_tracking.estimate_distance_cm(target.bbox, frame.shape[1])
                                       if target else 0.0)
                    if target:
                        self.last_face_time = now
                        self.last_target = target
                        self.current_person = getattr(target, "person_id", None)
                    if 0 < self.following_until <= now:
                        self.stop_following(f"gave up after {FOLLOW_MAX_SEC} s")
                    elif self.following() and not self.sees_face():
                        self.stop_following("lost sight of your face")
                    following = self.following()
                    if target and not following and self.face_with_body(target, distance_cm, frame.shape[1], now):
                        continue  # the body is turning toward them; the head is already moving back to center
                    # While she's with someone (ENGAGE), keep eye contact at any distance: a standing person's
                    # face measures 1.2-2 m from her camera even right next to her, beyond the 1 m tracking limit
                    close_enough = (0 < distance_cm <= face_tracking.TRACKING_DISTANCE_THRESHOLD_CM
                                    or self.engaged)
                    if target and (following or close_enough):
                        if following:
                            self.drive_toward(target, distance_cm, frame.shape[1])
                        command = self.head.compute(target.bbox, frame.shape[1], frame.shape[0])
                        self.head_at_limit = bool(command and command[2])
                        if command and self.following():
                            self.head.yaw = 0  # the body does the turning; the head only tilts
                            command = (0, command[1])
                    if target and (following or close_enough):
                        self.last_seen_head = (self.head.yaw, self.head.pitch)  # where her eyes found them
                        self.refind_step = 0
                    elif self.engaged and not following:
                        command = self.refind_command(now)
            except requests.RequestException as error:
                print(f"  Misty didn't respond: {error}")
            except Exception:
                # Don't let one bad step kill face tracking for the rest of the run: print it and go on
                print("  Face following error:")
                traceback.print_exc()
                with self.lock:
                    self.guard.cancel()
                continue
            if command is None:
                continue
            yaw, pitch = float(command[0]), float(command[1])  # numpy float32 can't be sent as JSON
            try:
                check(self.misty.move_head(pitch=pitch, roll=0, yaw=yaw,
                                           velocity=face_tracking.HEAD_VELOCITY, units="degrees"))
            except requests.RequestException as error:
                print(f"  Misty didn't respond: {error}")
            except Exception:
                print("  Head command error:")  # never let it stop face tracking
                traceback.print_exc()
            time.sleep(face_tracking.SETTLE_SECONDS)  # let the head stop before looking again

    def set_engaged(self, engaged):
        """The navigator reached someone (True) or left them (False). While engaged she keeps eye contact
        with that one person (found by ID, or by position if unrecognized), whatever the distance."""
        with self.lock:
            if engaged and not self.engaged:
                self.engage_choose = SamePerson(self.last_target) if self.last_target is not None else None
            elif not engaged:
                self.engage_choose = None
            self.engaged = engaged

    def engaged_face(self, faces):
        """The face of the person she's with, or None. Call with self.lock held."""
        if self.engage_choose is None:
            if not faces:
                return None
            self.engage_choose = SamePerson(max(faces, key=face_size))
        found = self.engage_choose(faces)
        if (found is None and len(faces) == 1
                and getattr(faces[0], "person_id", None) in (None, self.engage_choose.person_id)):
            # Lost track of them (e.g. the head moved), but only one face in view, and not someone she
            # knows as a different person: that's them
            found = faces[0]
            self.engage_choose = SamePerson(found)
        return found

    def refind_command(self, now):
        """With someone (ENGAGE) but their face is out of view (a pet reaction or a gesture moved her head,
        or the reset leveled it): look where she last saw them, then a bit higher, then up ahead, and
        repeat, so she gets eye contact back. Returns a (yaw, pitch) to move the head to, or None.
        Call with self.lock held."""
        if now - self.last_face_time < REFIND_AFTER_SEC or now < self.next_refind:
            return None
        if now < self.body_hold_until:
            return None  # a pet reaction (or STOP) is still playing: don't fight it for the head
        yaw, pitch = self.last_seen_head
        up = -self.face_tracking.PITCH_UP_LIMIT
        tries = [(yaw, pitch), (yaw, max(up, pitch - REFIND_UP_DEG)), (0.0, up + 5)]
        yaw, pitch = tries[self.refind_step % len(tries)]
        self.refind_step += 1
        self.next_refind = now + REFIND_EVERY_SEC
        self.head.reset(yaw=yaw, pitch=pitch)
        return yaw, pitch

    def close(self):
        self.running = False
        self.thread.join(timeout=2.0)


class MoveInProgress:
    """Remembers the STOP / COME / GO_AWAY Misty is still doing.
    GO_AWAY always finishes: a STOP or COME during it is ignored (the hand moving away
    after GO_AWAY can look like COME, which used to cut the turn-around short)."""

    MOVE_SEC = {"STOP": STOP_FREEZE_SEC, "COME": FOLLOW_MAX_SEC, "GO_AWAY": GO_AWAY_TIME_MS / 1000}

    def __init__(self):
        self.move = None
        self.until = 0.0

    def end(self, move, now, after=0.0):
        """The move turned out shorter (e.g. COME reached the person): it ends `after` seconds from now."""
        if self.move == move:
            self.until = now + after

    def allows(self, event, now):
        """Return False if this gesture must be ignored right now.
        Also notes when STOP, COME or GO_AWAY starts (a new one replaces the old one,
        so STOP cuts a COME short)."""
        busy = now < self.until
        if event in ("STOP", "COME") and busy and self.move == "GO_AWAY":
            return False
        if event in self.MOVE_SEC:
            self.move, self.until = event, now + self.MOVE_SEC[event]
        return True


def react(misty, guard, event, follower=None):
    """Send Misty the reaction for one gesture. Returns True if COME is following the person's face.
    All driving goes through the safety guard, which pauses it while something is in the way."""
    if event in ("STOP", "COME", "GO_AWAY"):
        cancel_turn()
    follow = event == "COME" and follower is not None and follower.sees_face()
    if follower:
        # Gesture reactions move the head, so face tracking waits until they're done.
        # Except COME: if Misty sees the person's face, she drives toward it, stopping at a safe distance.
        if event == "STOP":
            follower.pause(STOP_FREEZE_SEC)
            follower.hold_body(BODY_STOP_SEC)  # STOP means stop: no turning to face people for a while either
        elif follow:
            follower.follow_gesturer()  # the person whose hand made the gesture
        elif event == "COME":
            follower.pause(COME_TIME_MS / 1000, yaw=0, pitch=HEAD_UP)
        elif event == "GO_AWAY":
            follower.pause(GO_AWAY_TIME_MS / 1000)  # she turns away, so there's no face to follow
    if event == "STOP":
        guard.cancel()       # stops driving, and a paused drive can't resume later
        check(misty.halt())  # also stops the head mid-tilt
    elif event == "COME" and follow:
        check(misty.change_led(red=0, green=0, blue=255))  # the follower does the driving
    elif event == "COME":
        come_forward(misty, guard)
    elif event == "GO_AWAY":
        go_away(misty, guard)
    return follow


class IdleBehavior:
    """When nothing has happened for a while, Misty looks around and fidgets."""

    def __init__(self, misty):
        self.misty = misty
        self.quiet_until = time.monotonic() + IDLE_AFTER_SEC
        self.next_move = 0.0
        self.idling = False
        self.head_off_center = False

    def notify_activity(self, busy_sec):
        """Call whenever a gesture or pet reaction starts; pauses idle for a while."""
        self.quiet_until = time.monotonic() + busy_sec + IDLE_AFTER_SEC
        if self.idling:
            self.idling = False
            if self.head_off_center:
                self.head_off_center = False
                move_head(self.misty, HEAD_LEVEL, 0.8)  # don't start a reaction while looking sideways

    def tick(self):
        """Call once per main-loop pass. Does one small movement every few seconds."""
        now = time.monotonic()
        if now < self.quiet_until:
            return
        if not self.idling:
            self.idling = True
            self.next_move = now
            check(self.misty.change_led(*IDLE_LED))
        if now < self.next_move:
            return
        self.next_move = now + random.uniform(IDLE_MIN_GAP_SEC, IDLE_MAX_GAP_SEC)
        random.choice([self.look_around, self.look_around, self.glance_up, self.fidget_arm])()

    def look_around(self):
        yaw = random.uniform(-IDLE_YAW_RANGE, IDLE_YAW_RANGE)
        pitch = random.uniform(*IDLE_PITCH_RANGE)
        self.head_off_center = True
        check(self.misty.move_head(pitch=pitch, roll=0, yaw=yaw,
                                   duration=random.uniform(2.5, 4.0), units="degrees"))

    def glance_up(self):
        self.head_off_center = True
        check(self.misty.move_head(pitch=HEAD_UP, roll=random.uniform(-10, 10), yaw=0,
                                   duration=1.5, units="degrees"))

    def fidget_arm(self):
        check(self.misty.move_arms(rightArmPosition=12, rightArmVelocity=30))
        threading.Timer(1.2, lambda: self.misty.move_arms(
            rightArmPosition=60, rightArmVelocity=30)).start()


class PetReactions:
    """Pet interactions: picks a reaction with PetPersonality and plays it on Misty.

    Has a handle_touch(location) method so TouchListener can drive it directly.
    """

    def __init__(self, misty, idle=None, use_llm=False):
        self.misty = misty                # None = only print reactions
        self.idle = idle
        responder = LLMResponder() if use_llm else None
        if responder:
            responder.warm_up()
        self.personality = PetPersonality(responder=responder)
        self.busy = threading.Lock()      # held while a reaction is being picked and played
        self.on_reaction = None           # optional function() called when a reaction starts (pauses navigation)
        self.reset_timer = None           # pending return to the default look after a reaction
        self.on_speak = None              # optional function(text) called just before she says a reaction

    def handle_touch(self, location):
        # A reply from Gemini takes a while: ignore touches that arrive in the meantime
        if not self.busy.acquire(blocking=False):
            return
        try:
            self._react(location)
        finally:
            self.busy.release()

    def _react(self, location):
        reaction = self.personality.react_to_touch(location)
        if reaction is None:
            return  # still cooling down from the last reaction
        if self.on_reaction:
            self.on_reaction()
        if self.idle:
            self.idle.notify_activity(BUSY_SEC["PET"])
        print(f"PET {location}: {reaction['emotion']} -> \"{reaction['message']}\" ({reaction['action']})")
        if self.misty:
            try:
                self.play(reaction)
            except requests.RequestException as error:
                print(f"  Misty didn't respond: {error}")

    def play(self, reaction):
        check(self.misty.change_led(*PET_LED_COLORS.get(reaction["emotion"], (255, 255, 255))))
        if self.on_speak:
            self.on_speak(reaction["message"])
        check(self.misty.speak(text=reaction["message"]))
        check(self.misty.start_action(name=reaction["action"]))
        # After the reaction, back to her default look (arms, face, LED). A newer pat restarts the wait,
        # so the reset doesn't cut that reaction short.
        if self.reset_timer:
            self.reset_timer.cancel()
        reset_sec = EXCITED_DANCE_SEC if reaction["emotion"] == "excited" else PET_RESET_SEC
        self.reset_timer = threading.Timer(reset_sec, self.back_to_default)
        self.reset_timer.start()

    def back_to_default(self):
        try:
            check(self.misty.start_action(name="body-reset"))  # Misty's built-in neutral pose
        except requests.RequestException as error:
            print(f"  Misty didn't respond: {error}")
        reset_pose(self.misty)


def start_touch_sensors(misty, pet):
    """Listen to Misty's touch sensors and send head/chin pats to the pet reactions."""
    listener = TouchListener(pet)

    def on_touch(data):
        event = data.get("message", {})
        if isinstance(event, dict):
            listener.handle_sensor(event.get("sensorPosition", ""), event.get("isContacted", False))

    misty.register_event(event_type=Events.TouchSensor, event_name="PetTouch", debounce=200, keep_alive=True, callback_function=on_touch)


def start_video_stream(misty):
    """Start streaming Misty's camera and return the address to read it from"""
    # A run that was killed (Ctrl+C) can leave an old stream running that sends no frames: restart it
    misty.stop_av_streaming()
    time.sleep(1.0)
    check(misty.enable_av_streaming_service())
    check(misty.start_av_streaming(url=f"rtspd:{VIDEO_PORT}", width=VIDEO_WIDTH, height=VIDEO_HEIGHT))
    return f"rtsp://{misty.ip}:{VIDEO_PORT}"


def stop_video_stream(misty):
    """Stop streaming and give Misty her normal camera back."""
    misty.stop_av_streaming()
    misty.disable_av_streaming_service()
    misty.enable_camera_service()


def open_perception(source, rotate=None, attempts=5):
    """Open the video source, retrying while Misty's stream starts up."""
    for attempt in range(1, attempts + 1):
        try:
            return GesturePerception(source=source, show=True, rotate=rotate)
        except RuntimeError:
            if attempt == attempts:
                raise
            print(f"Waiting for video stream... ({attempt}/{attempts})")
            time.sleep(2)


def main():
    parser = argparse.ArgumentParser(description="Misty reacts to STOP, COME and GO_AWAY gestures.")
    parser.add_argument("--ip", help="Misty's IP address")
    parser.add_argument("--webcam", action="store_true", help="use this computer's webcam, not Misty's camera")
    parser.add_argument("--no-robot", action="store_true", help="only print gestures, don't send commands")
    parser.add_argument("--no-faces", action="store_true", help="don't turn Misty's head toward faces")
    parser.add_argument("--navigate", action="store_true",
                        help="Misty looks for people and goes to them by herself (toggle with n)")
    parser.add_argument("--llm", action="store_true", help="use Gemini for pet reactions")
    parser.add_argument(
        "--voice",
        action="store_true",
        help="Enable the AI voice assistant"
    )
    parser.add_argument("--misty-mic", action="store_true", help="with --voice, listen through Misty's microphones")
    args = parser.parse_args()
    if args.misty_mic and (not args.voice or args.no_robot):
        parser.error("--misty-mic needs --voice and the robot")
    if not args.no_robot and not args.ip:
        parser.error("--ip is required unless you use --no-robot")
    if args.no_robot and not args.webcam:
        parser.error("--no-robot needs --webcam (there's no Misty camera without the robot)")
    if args.navigate and (args.no_robot or args.no_faces):
        parser.error("--navigate needs the robot and face tracking (drop --no-robot / --no-faces)")

    misty = None if args.no_robot else Robot(args.ip)
    guard = None
    if misty:
        guard = SafetyGuard(misty)
        guard.start()  # from here on, all driving goes through the guard
        move_head(misty, HEAD_LEVEL, 1.0)  # so COME's head lift starts from level
    if args.webcam:
        source = 0
    else:
        print("Starting Misty's camera stream...")
        source = start_video_stream(misty)

    memory = PeopleMemory()  # who Misty has talked with; kept in memory only, gone when the program stops
    idle = IdleBehavior(misty) if misty else None
    pet = PetReactions(misty, idle, use_llm=args.llm)
    if misty:
        start_touch_sensors(misty, pet)

    perception = open_perception(source, rotate=None if args.webcam else CAMERA_ROTATION)
    follower = None
    if misty and not args.no_faces:
        print("Loading face recognition...")
        face_tracking = load_face_tracking()
        if face_tracking:
            follower = FaceFollower(misty, guard, memory, perception, face_tracking)
    navigator = None
    invitation = None
    if args.voice:
        sys.path.insert(0, str(SKILLS_DIR / "VoiceAssistant"))
        from invitation import Invitation
        import speech_listener
        from native_speaker import speak_native
        invitation = Invitation()
    if follower:
        def say_hello(person):
            # She reached someone: the full greeting the first time she meets them, after that a shorter one
            text = ("Hi! I'm Misty! How are you doing today?" if memory.say_once(person)
                    else "Did you miss me?")
            if not invitation:
                greet(misty, text)
                return
            greet(misty, "")  # the light and the wave
            try:
                speak_native(args.ip, text)  # waits until she has finished talking
            except Exception as error:
                print(f"  Greeting failed: {error}")
                return
            speech_listener.start_over.set()  # don't take her own greeting for an answer
            invitation.open()
            print("Your turn: answer her, no need to say 'Hey Misty'")
        navigator = Navigator(follower, guard, memory, say_hello)
        def on_pet():
            navigator.on_pet(PET_HOLD_SEC)        # pause for the reaction, then stay with them
            follower.hold_body(PET_BODY_HOLD_SEC)  # and don't swing the body around under their hand
        pet.on_reaction = on_pet
        navigator.start()
        if args.navigate:
            navigator.set_enabled(True)
    elif args.navigate:
        print("Navigation is off: it needs face tracking, which couldn't load")
    print("Ready. Show a gesture (STOP, COME, GO_AWAY) or pet Misty's head/chin.")
    print("Keys in the video window: h = head pat, c = chin pat, n = navigation on/off, q = quit.")
    in_progress = MoveInProgress()
    voice_events = queue.Queue()
    voice_stop = threading.Event()
    conversation = threading.Event()  # set during a voice conversation

    if args.voice:
        sys.path.insert(0, str(SKILLS_DIR / "VoiceAssistant"))
        from main import run_conversation

        if args.misty_mic:
            # Her wake word feature gets no audio while she streams video, so listen to the stream
            import speech_listener
            from stream_mic import StreamMic
            mic = StreamMic(source if not args.webcam else start_video_stream(misty))


            def open_misty_mic(block_size):
                try:
                    misty.change_led(red=0, green=0, blue=255)  # blue: her mic is being listened to
                except requests.RequestException:
                    pass  # the light is only a hint, keep listening
                return mic

            speech_listener.open_microphone = open_misty_mic
            print("Voice input: MISTY'S microphone (from her video stream)")
        else:
            print("Voice input: THIS COMPUTER'S microphone (add --misty-mic to use Misty's)")

        # Don't let her mistake her own pet reaction for someone talking to her
        def stop_listening_while_saying(text):
            speech_listener.deaf_until = time.monotonic() + len(text) * SPEAK_SEC_PER_CHAR + 1.0

        pet.on_speak = stop_listening_while_saying

        def voice_loop():
            while not voice_stop.is_set():
                try:
                    run_conversation(
                        misty,
                        ip=args.ip,
                        use_misty_mic=False,  # --misty-mic is handled above
                        on_command=voice_events.put,
                        on_start=conversation.set,
                        invited=lambda: invitation.accepts(speech_listener.speech_started_at)
                    )
                    if conversation.is_set():
                        invitation.clear()
                        if navigator:
                            navigator.finish_engagement()  # conversation over: on to someone else
                    conversation.clear()

                    if voice_stop.wait(GO_AWAY_TIME_MS / 1000):
                        break

                except Exception as error:
                    conversation.clear()
                    print(f"Voice assistant error: {error}")
                    voice_stop.wait(1)

        threading.Thread(
            target=voice_loop,
            daemon=True
        ).start()

        print("Voice assistant enabled. Say 'Hey Misty'.")
    try:
        last_frame, frame_seen_at, warned_no_video = None, time.monotonic(), False
        video_lost = False
        was_talking = False
        while perception.last_key != "q":
            event = perception.poll()
            from_voice = False

            if event != "STOP":
                try:
                    event = voice_events.get_nowait()
                    from_voice = True
                    print(f"Voice event: {event}")
                except queue.Empty:
                    pass

            # During a conversation she stays put, so she can be heard and isn't driving off
            talking = conversation.is_set()
            if talking:
                if not was_talking:
                    if follower:
                        follower.pause(0.1)  # ends an approach in progress
                    cancel_turn()
                    if guard:
                        guard.cancel()       # and stops whatever she was driving
                if follower:
                    follower.hold_body(1.0)  # both renewed every frame until the conversation ends
                if navigator:
                    navigator.hold(1.0)
                if idle:
                    idle.notify_activity(1.0)
            was_talking = talking

            # She greeted someone and is waiting for their answer
            if invitation and invitation.pending() and navigator and not talking:
                if navigator.state != "engage":
                    invitation.clear()
                elif invitation.expired(speech_listener.speech_started_at):
                    print("No answer, moving on")
                    invitation.clear()
                    navigator.finish_engagement(0)
                else:
                    navigator.interacted()  # stay until they've had their chance

            if idle and not (navigator and navigator.enabled) and not (follower and follower.sees_face()):
                try:
                    idle.tick()  # look around / fidget, but not while navigating or looking at someone
                except requests.RequestException as error:
                    print(f"  Misty didn't respond: {error}")
            elif idle:
                idle.notify_activity(0)  # navigating or looking at someone: no idling for a while
            if perception.last_frame is not last_frame:
                if video_lost:
                    print("Video is back, navigation continues")
                    video_lost = False
                last_frame, frame_seen_at, warned_no_video = perception.last_frame, time.monotonic(), False
            elif navigator and navigator.enabled and time.monotonic() - frame_seen_at > VIDEO_LOST_SEC:
                # No video (usually the Wi-Fi dropped): she can't see people or obstacles well, so don't
                # let navigation move her until it's back
                navigator.hold(VIDEO_LOST_SEC)
                if not video_lost:
                    video_lost = True
                    print(f"No video for {VIDEO_LOST_SEC:.0f} s: navigation paused until it's back")
                    try:
                        guard.cancel()
                    except requests.RequestException:
                        pass  # can't reach her; her current drive piece runs out by itself
            elif not warned_no_video and time.monotonic() - frame_seen_at > NO_VIDEO_WARN_SEC:
                print(f"No video from the camera for {NO_VIDEO_WARN_SEC:.0f} s (the video window opens once frames arrive). Quit with Ctrl+C and run again; if it keeps happening, restart Misty.")
                warned_no_video = True
            if follower and follower.follow_finished:
                follower.follow_finished = False
                # Following for COME (not the navigator's own approach) reached the person: ask what they want
                if not talking and in_progress.move == "COME" and time.monotonic() < in_progress.until and \
                        follower.last_follow_reason.startswith("reached"):
                    check(misty.speak(text=random.choice(COME_ARRIVE_LINES)))
                in_progress.end("COME", time.monotonic())  # she reached you early
            if perception.last_key == "h":
                # In the background, so the video doesn't freeze while Gemini answers
                threading.Thread(target=pet.handle_touch, args=("head",), daemon=True).start()
            elif perception.last_key == "c":
                # In the background, so the video doesn't freeze while Gemini answers
                threading.Thread(target=pet.handle_touch, args=("chin",), daemon=True).start()
            elif perception.last_key == "n" and navigator:
                navigator.set_enabled(not navigator.enabled)
                if not navigator.enabled:
                    follower.pause(0.1)  # ends an approach in progress
                    guard.cancel()       # and stops whatever she was driving
            if not event:
                continue
            if talking and event != "STOP" and not from_voice:
                print(f"{event} ignored: Misty is in a conversation")
                continue
            if (event == "GO_AWAY" and not from_voice and follower and follower.gesturer() is None
                    and not (follower.engaged
                             and time.monotonic() - follower.last_face_time < GESTURE_FACE_RECENT_SEC)):
                # A hand GO_AWAY needs a face next to the hand (from the person she's with, it counts even if
                # their face is out of view right now). A spoken one ("go away") always counts.
                print("GO_AWAY ignored: no face next to the hand, so probably not a gesture")
                continue
            if not in_progress.allows(event, time.monotonic()):
                print(f"{event} ignored: {in_progress.move} is still in progress")
                continue
            print(event)
            if misty:
                try:
                    if idle:
                        idle.notify_activity(BUSY_SEC.get(event, 2.0))
                    following = react(misty, guard, event, follower)
                    if follower and follower.sees_face() and event == "GO_AWAY" and not from_voice:
                        # remember the person who made the gesture, not just whoever she's looking at
                        memory.mark(follower.gesturer_id(), "sent away")
                    if navigator:
                        navigator.on_gesture(event, REACTION_SEC[event], following)
                    if event == "COME" and not following:
                        in_progress.end("COME", time.monotonic(), COME_TIME_MS / 1000)  # the fixed drive is shorter
                except requests.RequestException as error:
                    print(f"  Misty didn't respond: {error}")  # keep going, don't crash the demo
    finally:
        voice_stop.set()
        if navigator:
            navigator.close()
        if follower:
            follower.close()
        perception.close()
        cancel_turn()
        if misty:
            try:
                if args.misty_mic:
                    misty.change_led(red=0, green=0, blue=0)
                guard.close()  # cancels any drive, paused or not, and stops Misty
                misty.unregister_event("PetTouch")
                misty.stop()  # never leave Misty driving
                if not args.webcam or args.misty_mic:
                    stop_video_stream(misty)
            except requests.RequestException:
                pass


if __name__ == "__main__":
    main()
