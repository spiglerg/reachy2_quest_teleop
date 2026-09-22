#!/usr/bin/env python3
"""Move both arms of a Reachy 2 to one of the SDK's standard postures, deliberately and while you watch.

This is intentionally a separate tool (not part of the teleop loop, nothing happens at teleop start-up):

    python scripts/goto_posture.py --host 10.0.42.100 elbow_90        # forearms forward, hands in front: good teleop start
    python scripts/goto_posture.py --host 10.0.42.100 default          # arms hanging along the body

A 3 s countdown is printed first; Ctrl+C during the countdown aborts. The motion itself takes --duration seconds.
Motors must be on (use --turn-on or the dashboard). Check that the path to the posture is free of obstacles
(e.g. a table edge between hanging arms and the elbow_90 posture).
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", required=True)
    p.add_argument("posture", choices=["default", "elbow_90"])
    p.add_argument("--duration", type=float, default=4.0, help="seconds for the motion (default 4)")
    p.add_argument("--turn-on", action="store_true", help="turn motors on first (they become stiff where they are)")
    p.add_argument("--countdown", type=int, default=3)
    args = p.parse_args()

    from reachy2_teleop.robot_interface import Reachy2SDKRobot

    robot = Reachy2SDKRobot(args.host)
    robot.connect()
    print(robot.describe())
    if args.turn_on:
        print("turning motors on ...", robot.turn_on())
    if not (robot.part_is_on("l_arm") and robot.part_is_on("r_arm")):
        print("arms are OFF: nothing sent (use --turn-on or the dashboard)")
        return 1
    try:
        for i in range(args.countdown, 0, -1):
            print(f"moving both arms to '{args.posture}' in {i} ... (Ctrl+C aborts)")
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("aborted, nothing sent")
        return 0
    handle = robot.goto_posture(args.posture, args.duration)
    t_end = time.monotonic() + args.duration + 3.0
    while not robot.goto_finished(handle) and time.monotonic() < t_end:
        time.sleep(0.1)
    snap = robot.snapshot()
    for side, arm in (("left", snap.left), ("right", snap.right)):
        print(f"{side}: joints {[round(float(v), 1) for v in arm.joints_deg]} tip {arm.ee_pose[:3, 3].round(3).tolist()}")
    robot.disconnect()
    print("done (motors left on)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
