"""Safety guard for Misty"""
import threading
import time

import requests
from mistyPy.EventFilters import EventFilters
from mistyPy.Events import Events

STOP_CM = 50            # stop if something is closer than this (front or back)
PERSON_STOP_CM = 40     # driving to a person: the guard pauses her only this close (she arrives at 45, close enough to pet)
CLEAR_CM = 70           # ...and only resume once it's farther than this (so it doesn't stutter at the edge)
CLEAR_SEC = 1.0         # how long the way must stay clear before resuming
MAX_PAUSE_SEC = 10.0    # give up a paused drive after this long
MAX_PAUSE_REVERSE_SEC = 3.0  # ...but a back-up gives up sooner: waiting 10 s to back up just stalls her
STALE_SEC = 1.5         # a sensor with no reading for this long counts as blocked
SENSOR_DEBOUNCE_MS = 50 # how often Misty sends each sensor's reading
CHECK_SEC = 0.05        # how often the guard checks the sensors while driving
MIN_DRIVE_MS = 100      # Misty refuses drive commands shorter than this
# A long drive is sent in short pieces, renewed while it lasts: if the Wi-Fi drops, Misty stops by herself
# within DRIVE_PIECE_SEC instead of finishing a 4 s drive blind (she bumped into things that way)
DRIVE_PIECE_SEC = 1.0
RENEW_BEFORE_SEC = 0.4  # send the next piece this long before the current one runs out
# Speed limits for every drive, whoever asks for it (% of max)
MAX_FORWARD_SPEED = 15
MAX_REVERSE_SPEED = 10  # she can't see behind her (the back distance sensor is unreliable)
MAX_TURN_SPEED = 30
TURN_STOP_CM = 20       # turning on the spot: stop the turn if something in front gets this close
IMU_DEBOUNCE_MS = 50
HAZARD_PRINT_SEC = 5.0  # print Misty's hazard reports at most this often
TURN_TOLERANCE_DEG = 5  # stop this short of the angle (she keeps turning a little after the stop)
TURN_MIN_DEG_PER_SEC = 10  # a turn may take at most as long as turning this slowly would
TURN_NO_IMU_DEG_PER_SEC = 12  # no IMU: how fast she turns at turning speed 30 (measured: ~50 degrees in 4 s)

AVOID_CM = 90           # start steering away from things closer than this
AVOID_MAX_TURN = 40     # strongest steering, as angular velocity (% of max). + = left
AVOID_TARGET_MARGIN_CM = 30  # a reading this close to the target's distance is the target, not an obstacle
AVOID_RESEND_DELTA = 8  # only re-send the drive when the steering changed at least this much...
AVOID_RESEND_SEC = 0.3  # ...and not more often than this

FRONT_SENSORS = ("front_left", "front_center", "front_right")
BACK_SENSORS = ("back",)
_SENSOR_FILTERS = {
    "front_left": EventFilters.TimeOfFlightPosition.FrontLeft,
    "front_center": EventFilters.TimeOfFlightPosition.FrontCenter,
    "front_right": EventFilters.TimeOfFlightPosition.FrontRight,
    "back": EventFilters.TimeOfFlightPosition.Back,
}
FAR_CM = 999.0          # what we store when a sensor sees nothing in range
_NO_VALID_READING = {101, 102, 103, 104}  # status codes meaning "no usable measurement"
_OUT_OF_RANGE = 104         # nothing within range: the way really is clear, no need to keep anything
HOLD_VALID_SEC = 2.0        # keep the last real reading this long when only unusable ones follow


class Drive:
    """One drive command the guard is looking after."""

    def __init__(self, linear, angular, time_ms, degree, arrive_cm, now, target_cm=None, steer=True):
        self.linear, self.angular, self.degree = linear, angular, degree
        self.steer = steer          # may the guard steer around obstacles? (False = straight, just pause)
        self.arrive_cm = arrive_cm
        self.target_cm = target_cm  # how far away the person she's driving to is (not avoided)
        self.end = now + time_ms / 1000
        self.state = "running"     # "running", "paused" or "done"
        self.sent = False          # has the current part of the drive been sent to Misty?
        self.sent_angular = angular  # the turn actually sent (requested turn + steering)
        self.sent_at = 0.0
        self.reason = ""           # why it finished (for printing)
        self.remaining_sec = 0.0   # time left when it was paused
        self.paused_at = 0.0
        self.clear_since = None    # while paused: when the way became clear
        self.start_yaw = None      # heading when the turn started (if the IMU is working)
        self.last_yaw = None       # heading at the last check, and the total turned since the start
        self.turned_total = 0.0
        self.sent_until = 0.0      # when the piece of the drive Misty has runs out

    @property
    def sensors(self):
        """The sensors that watch the direction this drive moves in."""
        if self.linear > 0:
            return FRONT_SENSORS
        if self.linear < 0:
            return BACK_SENSORS
        return ()  # turning in place


class SafetyGuard:
    """Misty's driving"""

    def __init__(self, misty, clock=time.monotonic):
        self.misty = misty
        self.clock = clock
        self.lock = threading.RLock()
        self.distances = {}         # sensor -> (distance_cm, time of reading)
        self.last_valid = {}        # sensor -> (distance_cm, time) of its last real (status 0) reading
        self.drive_cmd = None       # the Drive in progress, or None
        self.on_finish = None       # optional callback(reason) when a drive ends early (arrived, bump, gave up)
        self._warned_stale = False
        self._steering = 0          # last steering printed, so it's only printed when it starts/ends
        self.yaw = None             # (heading in degrees, time) from the IMU, or None
        self.last_end_reason = ""   # why the last drive ended early ("stopped turning, ...", "bumped ...")
        self.rear_blocked = False   # a rear bump sensor was pressed: no backing up until she has moved away
        self._hazard_printed, self._hazard_changes, self._hazard_seen = 0.0, 0, set()
        self._warned_no_imu = False
        self._hazards = None        # sensors Misty's hazard system last reported (for printing changes)
        self._running = False
        self._thread = None


    def start(self):
        """Subscribe to the distance and bump sensors and start watching."""
        def distance_callback(name):
            return lambda data: self.unpack_distance_message(name, data)

        for name, condition in _SENSOR_FILTERS.items():
            self.misty.register_event(
                event_type=Events.TimeOfFlight, event_name=f"Guard_{name}", condition=[condition],
                debounce=SENSOR_DEBOUNCE_MS, keep_alive=True,
                callback_function=distance_callback(name))
        self.misty.register_event(
            event_type=Events.BumpSensor, event_name="Guard_bump", debounce=0, keep_alive=True,
            callback_function=lambda data: self.unpack_bump_message(data))
        self.misty.register_event(
            event_type=Events.HazardNotification, event_name="Guard_hazard", debounce=0, keep_alive=True,
            callback_function=lambda data: self.unpack_hazard_message(data))
        self.misty.register_event(
            event_type=Events.IMU, event_name="Guard_imu", debounce=IMU_DEBOUNCE_MS, keep_alive=True,
            callback_function=lambda data: self.unpack_imu_message(data))
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def close(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
        self.cancel("shutting down")
        for name in list(_SENSOR_FILTERS) + ["bump", "imu", "hazard"]:
            try:
                self.misty.unregister_event(f"Guard_{name}")
            except Exception:
                pass  # already gone; nothing to clean up

    

    def unpack_hazard_message(self, data):
        message = data.get("message", {})
        if not isinstance(message, dict):
            return
        names = sorted(
            str(item.get("sensorName", "?"))
            for key, items in message.items() if isinstance(items, list)
            for item in items if isinstance(item, dict) and item.get("inHazard"))
        with self.lock:
            now = self.clock()
            if names:
                self._hazard_seen.update(names)
            if names == self._hazards:
                return
            self._hazards = names
            self._hazard_changes += 1
            if now - self._hazard_printed < HAZARD_PRINT_SEC:
                return  # it flickers: summarize at most every HAZARD_PRINT_SEC instead of every change
            flicker = (f", changed {self._hazard_changes} times in the last {now - self._hazard_printed:.0f} s"
                       if self._hazard_changes > 2 and self._hazard_printed else "")
            seen = ", ".join(sorted(self._hazard_seen)) or "all clear"
            print(f"  Misty's hazard system: {seen}{flicker}"
                  + (" (her firmware won't drive toward these)" if self._hazard_seen else ""))
            self._hazard_printed, self._hazard_changes, self._hazard_seen = now, 0, set(names)

    def unpack_imu_message(self, data):
        """Called by Misty for each IMU reading: keep her heading."""
        message = data.get("message", {})
        if isinstance(message, dict) and message.get("yaw") is not None:
            with self.lock:
                self.yaw = (float(message["yaw"]), self.clock())

    def heading(self):
        """Misty's heading in degrees, or None if the IMU hasn't reported recently."""
        with self.lock:
            if self.yaw is None or self.clock() - self.yaw[1] > STALE_SEC:
                return None
            return self.yaw[0]

    def turned_deg(self, d):
        """How far she has turned since drive d started, or None. Adds up the heading change step by
        step, so it measures more than 180 degrees too (a full 360 turn ends back at the start heading)."""
        yaw = self.heading()
        if yaw is None or d.start_yaw is None:
            return None
        if d.last_yaw is None:
            d.last_yaw = d.start_yaw
        d.turned_total += (yaw - d.last_yaw + 180) % 360 - 180
        d.last_yaw = yaw
        return abs(d.turned_total)

    def unpack_distance_message(self, name, data):
        """Called by Misty for each distance reading: take out the distance and status."""
        message = data.get("message", {})
        if isinstance(message, dict):
            self.update_distance(name, message.get("distanceInMeters"), message.get("status"))

    def update_distance(self, name, meters, status):
        """take distance reading from Misty and store it, or ignore it if it's stale or unreliable"""
        with self.lock:
            now = self.clock()
            if status == 0 and meters is not None:
                cm = meters * 100
                self.last_valid[name] = (cm, now)
            elif status == _OUT_OF_RANGE:
                cm = FAR_CM
                self.last_valid.pop(name, None)
            elif status in _NO_VALID_READING:
                valid = self.last_valid.get(name)
                cm = valid[0] if valid and now - valid[1] < HOLD_VALID_SEC else FAR_CM
            else:
                return  # unknown status: keep the last reading (it goes stale if this continues)
            self.distances[name] = (cm, now)

    def unpack_bump_message(self, data):
        """Called by Misty for each bump event: react only when a bump sensor is pressed."""
        message = data.get("message", {})
        if isinstance(message, dict) and message.get("isContacted"):
            self.bumped(message.get("sensorName", "bump sensor"))

    def bumped(self, sensor_name="bump sensor"):
        """A bump sensor was pressed: stop and cancel the drive, don't resume (also used by tests)."""
        with self.lock:
            if "rear" in sensor_name.lower() or "back" in sensor_name.lower():
                self.rear_blocked = True  # no backing up until she has moved away (see rear_bumped)
            if self.drive_cmd and self.drive_cmd.state != "done":
                self._finish(f"bumped into something ({sensor_name})", stop=True)

    def rear_bumped(self):
        """True if she bumped into something behind her -> she must not back up into it again"""
        with self.lock:
            return self.rear_blocked

    def _moved_away(self, d):
        """Drive d finished normally: if it took her forward or turned her, what she bumped
        into behind her is no longer right behind her, so backing up is allowed again."""
        if self.rear_blocked and d.sent and (d.linear > 0 or (d.linear == 0 and d.angular != 0)):
            self.rear_blocked = False

    def nearest_cm(self, sensors):
        """Closest reading among these sensors, or None if any of them has gone quiet."""
        now = self.clock()
        readings = [self.distances.get(name) for name in sensors]
        if any(r is None or now - r[1] > STALE_SEC for r in readings):
            return None
        return min(cm for cm, _ in readings)

    def front_cm(self):
        """Closest thing in front of Misty in cm (FAR_CM if nothing), or None if there's no data."""
        with self.lock:
            return self.nearest_cm(FRONT_SENSORS)

    def sensor_cm(self, name):
        """One sensor's reading in cm (FAR_CM if nothing), or None if there's no recent data."""
        with self.lock:
            return self.nearest_cm((name,))

    def blocked(self, sensors, limit_cm):
        #check if there is an obstacle in front of Misty, if there is, return True, else return False
        if not sensors:
            return False
        if sensors == BACK_SENSORS and self.rear_bumped():
            return True  # she just bumped into something behind her
        cm = self.nearest_cm(sensors)
        if cm is None:
            if not self._warned_stale:
                print("  Safety: no distance readings from Misty, so she won't drive until they come back")
                self._warned_stale = True
            return True
        self._warned_stale = False
        return cm < limit_cm

    def avoid_turn(self, d):
        """pick a turn to steer around obstacles while driving forward or backward, or 0 if the way is clear.
        0 - straight
        positive - left
        negative - right"""
        
        if not d.steer or d.linear <= 0 or d.degree is not None or d.arrive_cm is not None:
            return 0  # only for driving forward; COME with no face drives straight at what's ahead
        now = self.clock()
        cm, push = {}, {}
        for name in FRONT_SENSORS:
            reading = self.distances.get(name)
            if reading is None or now - reading[1] > STALE_SEC:
                return 0  # no data: the pause check handles it
            cm[name] = reading[0]
            if d.target_cm is not None and cm[name] >= d.target_cm - AVOID_TARGET_MARGIN_CM:
                cm[name] = FAR_CM  # that's the person she's driving to, not an obstacle
            # 0 at AVOID_CM or farther, 1 at STOP_CM or closer
            push[name] = max(0.0, min(1.0, (AVOID_CM - cm[name]) / (AVOID_CM - STOP_CM)))
        steer = push["front_right"] - push["front_left"]  # obstacle on the right -> turn left
        if push["front_center"] > 0:
            # Something straight ahead: go around it on the side with more room
            steer += push["front_center"] if cm["front_left"] >= cm["front_right"] else -push["front_center"]
        steer = max(-1.0, min(1.0, steer))
        return round(steer * AVOID_MAX_TURN)

    # --- Driving ---

    def drive(self, linear, angular, time_ms, degree=None, arrive_cm=None, target_cm=None, steer=True):
        linear = max(-MAX_REVERSE_SPEED, min(MAX_FORWARD_SPEED, linear))
        angular = max(-MAX_TURN_SPEED, min(MAX_TURN_SPEED, angular))
        with self.lock:
            now = self.clock()
            old = self.drive_cmd
            if degree is not None and self.heading() is not None:
                # The IMU will end the turn: allow enough time for even a slow turn to get there
                time_ms = max(time_ms, abs(degree) / TURN_MIN_DEG_PER_SEC * 1000)
            elif degree is not None:
                # No IMU: turn at the (capped) speed asked for, for as long as that angle usually takes.
                # (Leaving the angle to Misty made her pick her own speed: fast, sudden turns.)
                time_ms = abs(degree) / (TURN_NO_IMU_DEG_PER_SEC * max(1, abs(angular)) / 30) * 1000
                if not self._warned_no_imu:
                    print("  Safety: no heading (IMU) readings from Misty, so turn angles are estimated "
                          "(restarting Misty usually brings them back)")
                    self._warned_no_imu = True
            new = Drive(linear, angular, time_ms, degree, arrive_cm, now, target_cm, steer)
            self.last_end_reason = ""
            if old and old.state == "paused" and new.sensors and new.sensors == old.sensors:
                # Still blocked -> pause
                new.state, new.paused_at, new.clear_since = "paused", old.paused_at, old.clear_since
                new.remaining_sec = time_ms / 1000
            was_moving = old is not None and old.state == "running" and old.sent
            self.drive_cmd = new
            self._step()  # checks the way before anything is sent
            if was_moving and not new.sent and new.state != "done":
                self._send_stop()  # the new drive is blocked: don't let Misty carry on with the old one

    def cancel(self, reason="cancelled"):
        """Stop driving and forget the drive, paused or not, so it can never resume (e.g. STOP gesture)."""
        with self.lock:
            self.drive_cmd = None
            self._send_stop()

    def driving(self):
        """True while a drive is running or paused."""
        with self.lock:
            return self.drive_cmd is not None and self.drive_cmd.state != "done"

    def _loop(self):
        while self._running:
            time.sleep(CHECK_SEC)
            try:
                with self.lock:
                    self._step()
            except requests.RequestException as error:
                print(f"  Misty didn't respond: {error}")

    def _step(self):
        """Check the current drive against the sensors once. Call with the lock held (also used by tests)."""
        d = self.drive_cmd
        if d is None or d.state == "done":
            return
        now = self.clock()

        if d.state == "running":
            if d.degree is not None and d.sent:
                turned = self.turned_deg(d)
                if turned is not None and turned >= abs(d.degree) - TURN_TOLERANCE_DEG:
                    self._finish(f"turned {turned:.0f} degrees", stop=True)
                    self._moved_away(d)
                    return
            if d.sent and now >= d.end:
                d.state = "done"  # Misty finished the drive by herself
                self._moved_away(d)
                if d.degree is not None:
                    turned = self.turned_deg(d)
                    print(f"  Safety: turn ended after turning {'?' if turned is None else f'{turned:.0f}'}"
                          f" of {abs(d.degree)} degrees")
                return
            if d.arrive_cm is not None and d.linear > 0:
                cm = self.nearest_cm(FRONT_SENSORS)
                if cm is not None and cm <= d.arrive_cm:
                    self._finish(f"arrived ({cm:.0f} cm away)", stop=d.sent)
                    return
            if d.linear == 0 and d.angular != 0:
                cm = self.nearest_cm(FRONT_SENSORS)
                if cm is not None and cm < TURN_STOP_CM:
                    self._finish(f"stopped turning, something {cm:.0f} cm in front", stop=d.sent)
                    return
            if self.blocked(d.sensors, PERSON_STOP_CM if d.target_cm is not None else STOP_CM):
                if d.sent:
                    self._send_stop()
                d.state, d.sent = "paused", False
                d.paused_at, d.clear_since = now, None
                d.remaining_sec = max(0.0, d.end - now)
                print(f"  Safety: paused, {self._describe(d)}")
                return
            angular = self._steered(d)
            if not d.sent:
                self._send_drive(d, d.end - now, angular)
            elif abs(angular - d.sent_angular) >= AVOID_RESEND_DELTA and now - d.sent_at >= AVOID_RESEND_SEC:
                self._send_drive(d, d.end - now, angular)  # steering changed: update the drive
            elif now >= d.sent_until - RENEW_BEFORE_SEC and d.end - d.sent_until > 0.05:
                try:
                    self._send_drive(d, d.end - now, d.sent_angular)  # next piece of a long drive
                except requests.RequestException:
                    d.sent_until = now + DRIVE_PIECE_SEC  # no connection: she stops when the piece runs out
                    print("  Safety: can't reach Misty, she'll stop by herself in a moment")
            return

        # Paused: wait until the way has been clear for CLEAR_SEC, then resume
        max_pause = MAX_PAUSE_REVERSE_SEC if d.linear < 0 else MAX_PAUSE_SEC
        if now - d.paused_at > max_pause:
            self._finish(f"gave up, the way stayed blocked for {max_pause:.0f} s", stop=False)
            return
        if self.blocked(d.sensors, CLEAR_CM):
            d.clear_since = None
            return
        if d.clear_since is None:
            d.clear_since = now
        if now - d.clear_since >= CLEAR_SEC:
            print("  Safety: the way is clear, continuing")
            d.state = "running"
            d.end = now + d.remaining_sec
            self._send_drive(d, d.remaining_sec, self._steered(d))

    def _steered(self, d):
        """The turn to send for drive d: what was asked for, plus steering around obstacles."""
        steer = self.avoid_turn(d)
        if steer and not self._steering:
            print(f"  Safety: steering {'left' if steer > 0 else 'right'} around something ahead")
        elif not steer and self._steering:
            print("  Safety: way ahead is clear again")
        self._steering = steer
        return max(-MAX_TURN_SPEED, min(MAX_TURN_SPEED, d.angular + steer))

    def _send_drive(self, d, seconds, angular=None):
        angular = d.angular if angular is None else angular
        seconds = min(seconds, DRIVE_PIECE_SEC)  # the rest is sent in further pieces (see _step)
        time_ms = max(MIN_DRIVE_MS, round(seconds * 1000))
        kwargs = dict(linearVelocity=d.linear, angularVelocity=angular, timeMs=time_ms)
        if d.degree is not None:
            if d.start_yaw is None:
                d.start_yaw = self.heading()
            # No IMU: no "degree" either, so Misty keeps to our speed; the time sets the angle (see drive)
        self.misty.drive_time(**kwargs)
        d.sent, d.sent_angular, d.sent_at = True, angular, self.clock()
        d.sent_until = d.sent_at + time_ms / 1000

    def _send_stop(self):
        self.misty.stop()

    def _finish(self, reason, stop):
        d = self.drive_cmd
        d.state, d.reason = "done", reason
        self.last_end_reason = reason
        if stop:
            self._send_stop()
        print(f"  Safety: drive ended, {reason}")
        if self.on_finish:
            self.on_finish(reason)

    def _describe(self, d):
        if d.linear < 0 and self.rear_bumped():
            return "she just bumped into something behind her"
        cm = self.nearest_cm(d.sensors)
        side = "ahead" if d.linear > 0 else "behind"
        if cm is None:
            return "no distance readings"
        return f"something {cm:.0f} cm {side}"
