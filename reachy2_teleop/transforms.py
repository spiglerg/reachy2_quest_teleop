"""Frame conversions between the Quest (Unity) and Reachy 2 coordinate systems.

Unity (Quest app): x right, y up, z forward, left-handed.
Reachy 2 torso frame: x forward, y left, z up, right-handed. Origin between the
shoulders (the SDK's ``forward_kinematics``/``inverse_kinematics`` frame).

The linear map ``UNITY_TO_REACHY`` is the same one TAVIS uses for IsaacLab
(whose world frame shares Reachy's convention). It has determinant -1, which is
what converts Unity's left-handed rotations into proper right-handed ones when a
rotation matrix is conjugated by it (see :func:`unity_quat_wxyz_to_R`).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

# reachy = UNITY_TO_REACHY @ unity
UNITY_TO_REACHY = np.array(
    [
        [0.0, 0.0, 1.0],  # unity z (forward) -> reachy x
        [-1.0, 0.0, 0.0],  # unity x (right)   -> reachy -y (y is left)
        [0.0, 1.0, 0.0],  # unity y (up)      -> reachy z
    ]
)


def unity_pos_to_reachy(pos_xyz) -> np.ndarray:
    """Map a Unity position (x right, y up, z forward) to Reachy axes (no scale/offset)."""
    return UNITY_TO_REACHY @ np.asarray(pos_xyz, dtype=np.float64)


def unity_quat_wxyz_to_R(quat_wxyz) -> R:
    """Convert a Unity quaternion (w, x, y, z) into a scipy Rotation expressed in Reachy axes.

    The Unity quaternion is first interpreted component-wise as a right-handed
    rotation matrix and then conjugated by the (improper) axis map, which both
    re-labels the axes and flips the rotation sense, yielding the physically
    equivalent right-handed rotation in Reachy's frame.
    """
    w, x, y, z = quat_wxyz
    rot_unity = R.from_quat([x, y, z, w]).as_matrix()
    rot_reachy = UNITY_TO_REACHY @ rot_unity @ UNITY_TO_REACHY.T
    return R.from_matrix(rot_reachy)


def quat_wxyz_is_valid(quat_wxyz, tol: float = 0.05) -> bool:
    """A Quest controller that is not tracked reports an all-zero quaternion."""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    return q.shape == (4,) and np.all(np.isfinite(q)) and abs(np.linalg.norm(q) - 1.0) < tol


def pos_is_valid(pos_xyz) -> bool:
    """Untracked controllers report (0, 0, 0)."""
    p = np.asarray(pos_xyz, dtype=np.float64)
    return p.shape == (3,) and np.all(np.isfinite(p)) and np.linalg.norm(p) > 1e-6


def make_pose(rot: R, pos) -> np.ndarray:
    """Build a 4x4 homogeneous matrix from a scipy Rotation and a position."""
    T = np.eye(4)
    T[:3, :3] = rot.as_matrix()
    T[:3, 3] = np.asarray(pos, dtype=np.float64)
    return T


def pose_pos(T: np.ndarray) -> np.ndarray:
    return np.asarray(T, dtype=np.float64)[:3, 3].copy()


def pose_R(T: np.ndarray) -> R:
    return R.from_matrix(np.asarray(T, dtype=np.float64)[:3, :3])


def rotation_angle_deg(rot: R) -> float:
    """Magnitude of a rotation in degrees."""
    return float(np.degrees(np.linalg.norm(rot.as_rotvec())))


def rotation_between_deg(rot_a: R, rot_b: R) -> float:
    """Angle (deg) needed to rotate ``rot_a`` onto ``rot_b``."""
    return rotation_angle_deg(rot_b * rot_a.inv())


def step_position_towards(p_from, p_to, max_step: float) -> np.ndarray:
    """Move from ``p_from`` towards ``p_to`` by at most ``max_step`` metres."""
    p_from = np.asarray(p_from, dtype=np.float64)
    delta = np.asarray(p_to, dtype=np.float64) - p_from
    dist = float(np.linalg.norm(delta))
    if dist <= max_step or dist < 1e-12:
        return p_from + delta
    return p_from + delta * (max_step / dist)


def step_rotation_towards(r_from: R, r_to: R, max_angle_rad: float) -> R:
    """Rotate ``r_from`` towards ``r_to`` by at most ``max_angle_rad`` (geodesic / slerp)."""
    delta = r_to * r_from.inv()
    rotvec = delta.as_rotvec()
    angle = float(np.linalg.norm(rotvec))
    if angle <= max_angle_rad or angle < 1e-12:
        return r_to
    return R.from_rotvec(rotvec * (max_angle_rad / angle)) * r_from


def wrap_deg(a):
    """Wrap angle(s) in degrees to [-180, 180)."""
    return (np.asarray(a, dtype=np.float64) + 180.0) % 360.0 - 180.0


def rpy_extrinsic_deg_from_R(rot: R) -> np.ndarray:
    """Roll, pitch, yaw (deg) as *extrinsic* x-y-z angles: R = Rz(yaw) Ry(pitch) Rx(roll).

    This is the convention of the SDK's ``ExtEulerAngles`` neck command and
    ``matrix_from_euler_angles``.
    """
    return rot.as_euler("xyz", degrees=True)


def R_from_rpy_extrinsic_deg(rpy_deg) -> R:
    return R.from_euler("xyz", np.asarray(rpy_deg, dtype=np.float64), degrees=True)
