MediaPipe report 21 points on one hand:
index 0      = wrist
index 1–4    = thumb (base → tip)
index 5–8    = index finger (base → tip)
index 9–12   = middle finger
index 13–16  = ring finger
index 17–20  = pinky


python -m gesture_tracking.perception

gesture_demo.py is in the MistySkills folder (cd .. from GesturePreception):
python gesture_demo.py --webcam --no-robot


pip install -r requirements.txt


python gesture_demo.py --ip <misty-ip>            # the real demo, with Misty's camera
python gesture_demo.py --ip <misty-ip> --webcam   # backup: PC webcam, Misty still reacts

To run: 
source .venv/bin/activate
python gesture_demo.py --ip <misty-ip>



## Gestures
#### COME
Misty sees person:
1. drives toward that person (slows down when getting close)
2. Stops at the safe distance - SAFE_DISTANCE_CM (50 cm)
3. If Misty losses the face it stops

Misty does't see a person, but detected COME gesture:
1. Drives forward (up to 5 seconds)
2. Stops when something is 50 cm in front of her (= arrived)


## Safety guard (safety_guard.py)
Every wheel movement goes through the guard: guard.drive(...)
Nothing else moves the wheels (only stopping is allowed directly)

Sensors:
- 3 distance sensors in front (left, center, right) + 1 in the back (Time-of-Flight, like a 1-beam lidar, ~1.2 m range)
- bump sensors around the base
- driving forward -> check front sensors, backing up -> check back sensor, turning in place -> no check
- checks 20 times a second (every 0.05 s), in its own thread

#### Pause
Something closer than 40 cm (STOP_CM) -> stop and pause, remember the time left
- Farther than 60 cm (CLEAR_CM) for 1 s -> continue the rest of the drive
- Blocked for 10 s (MAX_PAUSE_SEC) -> give up on that drive
- gap between 40 and 60 so she doesn't stop-go-stop-go when someone stands at the edge

#### Steering (potential field)
Something 40-80 cm ahead -> it "pushes" her away, harder the closer it is
- obstacle on the left -> steer right
- obstacle on the right -> steer left
- obstacle straight ahead -> go around on the side with more room
- the person she's going to doesn't push (target_cm)
- only when driving forward

#### Stop for good
- Bump sensor pressed -> stop and cancel the drive (no continue)
- No sensor readings for 1.5 s -> doesn't drive (if she can't see, she doesn't move)
- STOP gesture -> cancel everything




## Navigation (navigator.py)
Navigator only decides, it doesn't move the wheels:
- FaceFollower drives to the person
- SafetyGuard moves the wheels
- PeopleMemory says who she already talked with

On/off: `n` key or --navigate (off by default)
Makes a decision 5 times a second (every 0.2 s), in its own thread

SEARCH: turn by 40 degrees at each step
        turn - look around (LOOK_SEC) - repeat if no one (from not engaged yet) was detected
        full circle (360) and no one -> drive forward 2 s to a new spot (only if clear for 1 m)

APPROACH: new person detected (not in people_processed) -> pick the closest one (biggest face)
          -> move toward this person and stop at safe distance SAFE_DISTANCE_CM
          reached -> save to memory as "talked" -> ENGAGE
          lost the face / blocked -> back to SEARCH

ENGAGE: say hello ("Nice to meet you!" or "Hi again!" if met before) -> wait 20 s
        -> No gesture or petting -> turn away (120 degrees) and search for another person

ANY gesture (stop, go_away, come, wave) override it
- STOP -> no moving for 15 s, then SEARCH
- GO_AWAY -> back up, turn around, SEARCH for someone else (saved as "sent away")
- COME -> go to the person who called (APPROACH)
- WAVE -> stay with this person (ENGAGE, 20 s more)

Petting -> no moving for 4 s

#### Memory (people_memory.py)
people_processed = {person_id: ("talked" or "sent away", time)}
- "talked" -> skip this person for 15 min
- "sent away" -> skip this person for 30 min
- in memory only, nothing saved to a file (gone when the program stops)
- unknown face (no ID) -> can't be saved -> after visiting one, ignore unknown faces for 60 s (skip_unknown_for)

#### Timers (time when the wait ends)
- wait_for -> no decisions (gesture reaction is playing)
- look_for -> stand still and look before next search turn
- wait_for_gesture -> stay with the person
- skip_unknown_for -> ignore unknown faces



