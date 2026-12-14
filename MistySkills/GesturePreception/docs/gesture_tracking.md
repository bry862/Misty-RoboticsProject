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

python3 gesture_demo.py --ip <misty-ip> --navigate

## Gestures
STOP, COME, GO_AWAY (WAVE was removed: greeting happens when she reaches someone)

#### COME
Misty sees person:
1. drives toward that person (slows down when getting close), straight at them (no steering around their legs)
2. Stops ~45 cm away, close enough to pet her: distance sensors see them at 45 cm (PERSON_ARRIVE_CM),
   or face is 40 cm away by face size (SAFE_DISTANCE_CM, works for people sitting)
3. If Misty losses the face it stops
4. Gives up after 20 s (FOLLOW_MAX_SEC)

Misty does't see a person, but detected COME gesture:
1. Drives forward (up to 5 seconds)
2. Stops when something is 50 cm in front of her (= arrived)

#### GO_AWAY
back up slowly 1.5 s -> "Bye! Have a wonderful day!" -> turn around (180 degrees)
- needs 3 bends of the hand (GO_AWAY_MIN_SWINGS), each 0.7 palm widths (GO_AWAY_MIN_BEND): a relaxed hand hanging down used to trigger it
- only counts if the hand is next to a face she can see (else "GO_AWAY ignored")
- always finishes: STOP or COME during it are ignored


## Safety guard (safety_guard.py)
Every wheel movement goes through the guard: guard.drive(...)
Nothing else moves the wheels (only stopping is allowed directly)

Sensors:
- 3 distance sensors in front (left, center, right) + 1 in the back (Time-of-Flight, like a 1-beam lidar, ~1.2 m range)
- bump sensors around the base
- IMU -> her heading (which way she faces), used for turns
- driving forward -> check front sensors, backing up -> check back sensor, turning in place -> front sensors (stop at 20 cm)
- checks 20 times a second (every 0.05 s), in its own thread

#### Readings (status codes)
Each reading has a status:
- 0 -> real measurement, trusted (real obstacles show up as 0 at ~45-70 cm)
- 104 -> nothing in range -> clear
- 102 (and 101, 103) -> no usable measurement: 102 gives random 13-50 cm even with nothing in front (tested)
  -> ignored, but the last real reading is kept for 2 s (HOLD_VALID_SEC): the obstacle may just be too close to measure
- back sensor never gives real readings -> behind her only the bump sensors work

#### Speed limits (for every drive)
forward 15, backward 10, turning 30 (% of max)
- turning slower than 30 and backing up slower than 10 didn't move her at all (tested)

#### Turns
Misty doesn't turn the angle she's asked -> the guard watches the heading (IMU) and stops the turn when she really turned that far
- no IMU data -> leaves the angle to Misty

#### Pause
Something closer than 50 cm (STOP_CM) -> stop and pause, remember the time left
- driving to a person -> 40 cm (PERSON_STOP_CM), so she can get close enough to be petted
- Farther than 70 cm (CLEAR_CM) for 1 s -> continue the rest of the drive
- Blocked for 10 s (MAX_PAUSE_SEC) -> give up on that drive
- gap between 50 and 70 so she doesn't stop-go-stop-go when someone stands at the edge

#### Steering (potential field)
Something 50-90 cm ahead -> it "pushes" her away, harder the closer it is
- obstacle on the left -> steer right
- obstacle on the right -> steer left
- obstacle straight ahead -> go around on the side with more room
- only when driving forward with steer=True
- currently off everywhere: search drives straight (the navigator turns away itself), and going to a person
  drives straight at them (their legs looked like an obstacle and she steered away from them)

#### Stop for good
- Bump sensor pressed -> stop and cancel the drive (no continue)
- Rear bump -> no backing up until she drove forward or turned (something is behind her)
- No sensor readings for 1.5 s -> doesn't drive (if she can't see, she doesn't move)
- STOP gesture -> cancel everything

#### Misty's hazard system
Misty's firmware has its own safety: a sensor in hazard -> she won't drive that way, whatever we send
- printed as "Misty's hazard system: ..." (at most every 5 s)
- e.g. TOF_DownFrontLeft (looks down for stairs/edges) flickering -> she doesn't move forward
  -> clean the sensor under the front, try another floor



## Navigation (navigator.py)
Navigator only decides, it doesn't move the wheels:
- FaceFollower drives to the person
- SafetyGuard moves the wheels
- PeopleMemory says who she already talked with

On/off: `n` key or --navigate (off by default)
Makes a decision 5 times a second (every 0.2 s), in its own thread

SEARCH: stop - look around with the head (6 directions, 1.5 s each: up and down, left, ahead, right)
        no one -> head straight ahead (DRIVE_HEAD), drive forward 4 s, head doesn't move while driving
        -> stop - look around again - repeat
        new face while looking with the head turned -> turn the body that way first -> APPROACH
        new face while driving -> stop -> APPROACH
        only faces she's sure of (MIN_FACE_CONFIDENCE 0.7): a picture or a pattern can look like a face

Obstacle (something closer than 70 cm in front, OBSTACLE_TURN_CM):
        stop -> back up 3 s -> look around -> turn 60 degrees to the side with more room -> drive on
        - side is picked right away, while the sensors still see it (up close they lose it)
        - still in the way after the turn -> turn again the same way
        - another obstacle within 20 s (SAME_SIDE_SEC) -> same way again (no left-right-left-right in a corner)
        - 6 turns in a row (full circle) without driving freely -> stuck, navigation turns off (MAX_TURNS_IN_A_ROW)
        - bumped something behind -> skip the back up

APPROACH: new person detected (not in people_processed) AND looking at Misty for 1 s
          -> pick the closest one (biggest face)
          -> move toward this person and stop ~45 cm away
          reached -> save to memory as "talked" -> ENGAGE
          lost the face / blocked / stopped looking at her -> back to SEARCH

#### Only approach people who look at her
Looking = face turned toward Misty's camera: head pose (yaw and pitch) under 25 degrees
- backup if no head pose: nose in the middle between the eyes
- has to look 1 s (LOOK_HOLD_SEC) -> a glance while walking past doesn't count
- looks away less than 2 s (LOOK_LOST_SEC) -> still interested
- looks away longer during APPROACH -> she stops coming
- busy people (looking at a laptop, talking to someone) -> left alone
- gestures (COME, GO_AWAY, ...) don't need eye contact: a gesture is already an invitation

ENGAGE: wait up to 4 s for face recognition (GREET_WAIT_SEC), so the hello counts for the right person
        -> first time: "Hi! I'm Misty! How are you doing today?", after that: "Did you miss me?"
        -> wait 10 s (ENGAGE_SEC)
           - a pat -> 10 s more after it (she stays with them)
           - they keep looking at her -> she stays (at most 60 s in total, ENGAGE_MAX_SEC)
        -> No gesture or petting -> turn away (120 degrees) and search for another person

ANY gesture (stop, go_away, come) override it
- STOP -> no moving for 15 s, then SEARCH
- GO_AWAY -> back up, turn around, SEARCH for someone else (saved as "sent away")
- COME -> go to the person who called (APPROACH)

Petting -> no moving for 4 s

Stuck when turning away from someone (something very close in front and she can't back up away from it)
-> navigation turns off, press `n` after moving her

#### Memory (people_memory.py)
people_processed = {person_id: ("talked" or "sent away", time)}
- "talked" -> skip this person for 15 min, unless they keep looking at her for 3 s (LOOK_AGAIN_SEC): then she comes back ("Did you miss me?")
- "sent away" -> skip this person for 30 min, unless they keep looking at her for 5 s (LOOK_AFTER_GO_AWAY_SEC): they changed their mind
- in memory only, nothing saved to a file (gone when the program stops)
- unknown face (no ID) -> can't be saved -> after visiting one, ignore unknown faces for 60 s (skip_unknown_for)

said = {person_id: time} -> who she already greeted (say_once)
- recognized person -> full hello only once per run
- unknown face -> can't tell people apart -> counts as greeted if she greeted anyone in the last 60 s (UNKNOWN_REPEAT_SEC)

Who is who: face recognition (Greeting/face_tracking.py) saves new faces as Guest_N in known_faces.pkl
(stays on the laptop, between runs)

#### Timers (time when the wait ends)
- wait_for -> no decisions (gesture reaction is playing)
- next_scan -> look in the next direction when searching
- greet_until -> say hello at the latest by then (if the face still isn't recognized)
- wait_for_gesture -> stay with the person
- skip_unknown_for -> ignore unknown faces



