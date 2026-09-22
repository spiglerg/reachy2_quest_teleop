#!/usr/bin/env python3
"""Passive first-contact check of a Reachy 2: connects, prints state, grabs one stereo frame.

Never moves the robot. Also compares the robot's own forward kinematics with the
local model used by the in-process fake (``reachy2_teleop.fake_reachy.fk``), so
you know how faithful the offline rehearsal is.

    python scripts/check_robot.py --host 10.0.42.100 [--save-dir outputs]
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reachy2_teleop.robot_interface import Reachy2SDKRobot  # noqa: E402
from reachy2_teleop.transforms import rotation_between_deg, rpy_extrinsic_deg_from_R, pose_R  # noqa: E402


def _compare_ik(robot, side, arm) -> None:
    """Robot IK service vs local ControlIK (discrete and continuous-from-q0) on poses around the current one."""
    import time as _t

    from scipy.spatial.transform import Rotation as R

    from reachy2_teleop.kinematics import ArmKinematics
    from reachy2_teleop.transforms import pose_R, rotation_between_deg

    kin = ArmKinematics()
    q0 = arm.joints_deg
    T0 = arm.ee_pose
    tests = [("current pose", T0)]
    for label, d in (("+5 cm x", [0.05, 0, 0]), ("+5 cm z", [0, 0, 0.05]), ("-5 cm z", [0, 0, -0.05]), ("+5 cm y", [0, 0.05, 0])):
        T = T0.copy()
        T[:3, 3] += d
        tests.append((label, T))
    for label, rot in (("tilt 20 deg", R.from_euler("y", -20, degrees=True)), ("yaw 20 deg", R.from_euler("z", 20, degrees=True))):
        T = T0.copy()
        T[:3, :3] = (rot * pose_R(T0)).as_matrix()
        tests.append((label, T))
    print(f"   IK comparison ({side}): robot service vs local ControlIK, q0 = current joints")
    worst_disc, worst_cont = 0.0, 0.0
    for label, T in tests:
        try:
            t0 = _t.perf_counter()
            q_robot = robot._robot_ik_rpc(side, T, q0) if hasattr(robot, "_robot_ik_rpc") else robot.arm_ik(side, T, q0)
            ms = (_t.perf_counter() - t0) * 1000
            fk_err = np.linalg.norm(kin.fk(side, q_robot)[:3, 3] - T[:3, 3]) * 1000
            fk_rot = rotation_between_deg(pose_R(kin.fk(side, q_robot)), pose_R(T))
            line = f"      {label:13s} robot {ms:4.0f} ms; robot sol under local FK: {fk_err:.1f} mm / {fk_rot:.1f} deg"
        except Exception as e:  # noqa: BLE001
            print(f"      {label:13s} robot IK failed: {str(e)[:60]}")
            continue
        for mode in ("discrete", "fresh"):
            try:
                ql = kin.ik(side, T, q0, mode=mode)
                d = float(np.max(np.abs(ql - q_robot)))
                line += f" | local {mode}: max|dq| {d:.2f} deg"
                if mode == "discrete":
                    worst_disc = max(worst_disc, d)
                else:
                    worst_cont = max(worst_cont, d)
            except Exception as e:  # noqa: BLE001
                line += f" | local {mode}: failed ({str(e)[:30]})"
        print(line)
    print(f"   -> worst joint difference vs robot: discrete {worst_disc:.2f} deg, continuous-from-q0 {worst_cont:.2f} deg "
          "(0 = same solver settings; a few deg = different elbow-angle choice for the same pose)")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", required=True)
    p.add_argument("--save-dir", default=None, help="save one left/right camera frame as PNG here")
    p.add_argument("--ik-check", action="store_true", help="also ask the robot's IK for its current pose (no motion)")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    robot = Reachy2SDKRobot(args.host, local_fk=False, local_ik=False)
    robot.connect()
    print(robot.describe())
    for part in ("l_arm", "r_arm", "head", "l_gripper", "r_gripper"):
        try:
            print(f"  {part:10s} on={robot.part_is_on(part)}")
        except Exception as e:  # noqa: BLE001
            print(f"  {part:10s} ? ({e})")
    for k, v in robot.get_limits().items():
        print(f"  limit {k} = {v}")

    try:
        from reachy2_teleop.fake_reachy import fk as local_fk
    except Exception:  # noqa: BLE001
        local_fk = None

    snap = robot.snapshot()
    for side, arm in (("left", snap.left), ("right", snap.right)):
        pos = arm.ee_pose[:3, 3]
        rpy = rpy_extrinsic_deg_from_R(pose_R(arm.ee_pose))
        print(f"{side} arm: joints(deg)={np.round(arm.joints_deg, 1).tolist()}")
        print(f"   robot FK tip pos={np.round(pos, 3).tolist()} rpy(deg)={np.round(rpy, 1).tolist()} gripper={arm.gripper_opening_pct:.0f}%")
        if local_fk is not None:
            T_local = local_fk(side, arm.joints_deg)
            dpos = np.linalg.norm(T_local[:3, 3] - pos) * 1000
            drot = rotation_between_deg(pose_R(arm.ee_pose), pose_R(T_local))
            print(f"   local (fake) FK differs by {dpos:.1f} mm / {drot:.1f} deg")
        if args.ik_check:
            _compare_ik(robot, side, arm)
    print(f"neck rpy(deg)={np.round(snap.neck_rpy_deg, 1).tolist()} head on={snap.head_is_on}")

    if local_fk is not None and hasattr(robot, "compare_fk_with_robot"):
        cmp = robot.compare_fk_with_robot()
        print(f"local vs robot FK over {cmp['configs_per_arm']} configurations per arm: max {cmp['max_mm']:.2f} mm / {cmp['max_deg']:.2f} deg (no motion)")
    torso = robot.get_torso_frame()
    print("torso camera frame:", None if torso is None else torso[0].shape)
    frames = robot.get_stereo_frames()
    if frames is None:
        print("no stereo frames available")
    else:
        left, right, ts = frames
        print(f"stereo frames: left {left.shape} right {right.shape} timestamp {ts}")
        if args.save_dir:
            import cv2

            os.makedirs(args.save_dir, exist_ok=True)
            cv2.imwrite(os.path.join(args.save_dir, "reachy_left.png"), left)
            cv2.imwrite(os.path.join(args.save_dir, "reachy_right.png"), right)
            print(f"saved to {args.save_dir}/reachy_left.png and reachy_right.png")
    robot.disconnect()
    return 0


if __name__ == "__main__":
    sys.exit(main())
