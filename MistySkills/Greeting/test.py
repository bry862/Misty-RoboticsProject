import time
from misty_client import MistyClient

c = MistyClient("192.168.1.5")
for vel, ms in [(100, 4500), (-100, 4500)]:
    input(f"Mark Misty's heading, then Enter -> {vel}% for {ms} ms")
    c.robot.drive_time(0, vel, ms)
    time.sleep(ms / 1000 + 1)
    print("Note: degrees turned, and left or right?")