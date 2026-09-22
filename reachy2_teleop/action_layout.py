"""Dataset action/state layout for the real Reachy 2 (TAVIS-compatible prefix + mobile base).

Action (22-D float32)
    [0:3]   left tip position (m, torso frame)      [3:7]   left tip quaternion (w, x, y, z)
    [7:10]  right tip position                       [10:14] right tip quaternion (w, x, y, z)
    [14]    head roll (rad)   [15] head pitch (rad)   [16] head yaw (rad)
    [17]    left gripper  (-1 = open ... +1 = closed)  [18] right gripper
    [19:22] mobile base velocity command: vx (m/s), vy (m/s), vtheta (rad/s)   -- zeros when unused

Indices 0..18 follow TAVIS's 19-D unified layout (positions in the SDK torso
frame instead of TAVIS's canonical frame). When an arm is not being tracked,
the recorded action is the measured tip pose (a "hold" command).

State (``observation.state``, 25-D float32)
    [0:7]   left arm joints (rad)   [7:14] right arm joints (rad)    (shoulder_pitch, shoulder_roll, elbow_yaw,
            elbow_pitch, wrist_roll, wrist_pitch, wrist_yaw)
    [14:17] neck roll, pitch, yaw (rad)
    [17]    left gripper opening (0 = closed ... 1 = open)   [18] right gripper opening
    [19:22] mobile base odometry x (m), y (m), theta (rad)   -- zeros without a base
    [22:25] mobile base velocity vx (m/s), vy (m/s), vtheta (rad/s)

Also recorded like TAVIS: ``observation.left_eef_pos`` (3), ``observation.left_eef_quat``
(4, wxyz), and the right-hand equivalents.

Secondary joint-space action (``joint_action``, 22-D float32) - what was actually sent to the
motors after IK, so the same dataset can train joint-space policies (Pollen's lerobot integration
records this kind of action). LeRobot's policy code types dataset keys by prefix (``observation*`` -> state, ``action*`` -> action,
anything else skipped), so this key is ignored during training unless a config asks for it.
    [0:7]   left arm joint targets (rad)   [7:14] right arm joint targets (rad)   (hold = measured joints)
    [14:17] neck roll, pitch, yaw targets (rad)   [17] left gripper (-1 open ... +1 closed)   [18] right gripper
    [19:22] base velocity command vx (m/s), vy (m/s), vtheta (rad/s)
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from .robot_env import RobotAction, StepResult
from .robot_interface import ARM_JOINT_NAMES, RobotSnapshot
from .transforms import pose_R, pose_pos

ACTION_NAMES = (
    ["left_tip_x", "left_tip_y", "left_tip_z", "left_tip_qw", "left_tip_qx", "left_tip_qy", "left_tip_qz"]
    + ["right_tip_x", "right_tip_y", "right_tip_z", "right_tip_qw", "right_tip_qx", "right_tip_qy", "right_tip_qz"]
    + ["head_roll", "head_pitch", "head_yaw", "left_gripper", "right_gripper"]
    + ["base_vx", "base_vy", "base_vtheta"]
)
STATE_NAMES = (
    [f"l_{n}" for n in ARM_JOINT_NAMES]
    + [f"r_{n}" for n in ARM_JOINT_NAMES]
    + ["neck_roll", "neck_pitch", "neck_yaw", "left_gripper_opening", "right_gripper_opening"]
    + ["base_x", "base_y", "base_theta", "base_vx", "base_vy", "base_vtheta"]
)
JOINT_ACTION_NAMES = (
    [f"l_{n}" for n in ARM_JOINT_NAMES]
    + [f"r_{n}" for n in ARM_JOINT_NAMES]
    + ["neck_roll", "neck_pitch", "neck_yaw", "left_gripper", "right_gripper"]
    + ["base_vx", "base_vy", "base_vtheta"]
)
ACTION_DIM = len(ACTION_NAMES)  # 22
STATE_DIM = len(STATE_NAMES)  # 25
JOINT_ACTION_DIM = len(JOINT_ACTION_NAMES)  # 22
ACTION_QUAT_INDICES = [3, 10]  # like TAVIS: quaternion blocks start here
BASE_ACTION_SLICE = slice(19, 22)


def _pose_vec7(T: np.ndarray) -> np.ndarray:
    q = pose_R(T).as_quat()  # x, y, z, w
    return np.concatenate([pose_pos(T), [q[3], q[0], q[1], q[2]]])


def gripper_pct_to_action(opening_pct: float) -> float:
    """0 % (closed) -> +1, 100 % (open) -> -1 (TAVIS convention: +1 = close)."""
    return float(1.0 - 2.0 * np.clip(opening_pct, 0.0, 100.0) / 100.0)


def build_action_vector(action: RobotAction, result: StepResult, snap: RobotSnapshot) -> np.ndarray:
    out = np.zeros(ACTION_DIM, dtype=np.float32)
    for i, side in enumerate(("left", "right")):
        cmd = action.arm(side)
        arm = snap.left if side == "left" else snap.right
        T = cmd.pose if cmd is not None else arm.ee_pose  # hold = current pose
        out[7 * i : 7 * i + 7] = _pose_vec7(T)
    neck_deg = result.neck_commanded if result.neck_commanded is not None else snap.neck_rpy_deg
    out[14:17] = np.radians(neck_deg)
    for i, side in enumerate(("left", "right")):
        pct = action.gripper(side)
        arm = snap.left if side == "left" else snap.right
        out[17 + i] = gripper_pct_to_action(pct if pct is not None else arm.gripper_opening_pct)
    if result.base_commanded is not None:
        v = result.base_commanded
        out[19:22] = [v[0], v[1], np.radians(v[2])]
    return out


def build_joint_action_vector(action: RobotAction, result: StepResult, snap: RobotSnapshot) -> np.ndarray:
    """Joint-space twin of :func:`build_action_vector`: the IK solution that was sent (or the measured joints when holding)."""
    out = np.zeros(JOINT_ACTION_DIM, dtype=np.float32)
    for i, side in enumerate(("left", "right")):
        rep = result.arm(side)
        arm = snap.left if side == "left" else snap.right
        q = rep.commanded_joints if rep.commanded_joints is not None else arm.joints_deg
        out[7 * i : 7 * i + 7] = np.radians(q)
    neck_deg = result.neck_commanded if result.neck_commanded is not None else snap.neck_rpy_deg
    out[14:17] = np.radians(neck_deg)
    for i, side in enumerate(("left", "right")):
        pct = action.gripper(side)
        arm = snap.left if side == "left" else snap.right
        out[17 + i] = gripper_pct_to_action(pct if pct is not None else arm.gripper_opening_pct)
    if result.base_commanded is not None:
        v = result.base_commanded
        out[19:22] = [v[0], v[1], np.radians(v[2])]
    return out


def build_state_vector(snap: RobotSnapshot) -> np.ndarray:
    out = np.zeros(STATE_DIM, dtype=np.float32)
    out[0:7] = np.radians(snap.left.joints_deg)
    out[7:14] = np.radians(snap.right.joints_deg)
    out[14:17] = np.radians(snap.neck_rpy_deg)
    out[17] = np.clip(snap.left.gripper_opening_pct, 0, 100) / 100.0
    out[18] = np.clip(snap.right.gripper_opening_pct, 0, 100) / 100.0
    if snap.base.present:
        out[19:22] = [snap.base.odom[0], snap.base.odom[1], np.radians(snap.base.odom[2])]
        out[22:25] = [snap.base.vel[0], snap.base.vel[1], np.radians(snap.base.vel[2])]
    return out


def eef_features(snap: RobotSnapshot) -> Dict[str, np.ndarray]:
    out = {}
    for side in ("left", "right"):
        arm = snap.left if side == "left" else snap.right
        v = _pose_vec7(arm.ee_pose).astype(np.float32)
        out[f"{side}_eef_pos"] = v[:3]
        out[f"{side}_eef_quat"] = v[3:]
    return out
