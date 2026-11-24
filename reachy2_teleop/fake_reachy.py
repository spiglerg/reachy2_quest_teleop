"""In-process stand-in for a Reachy 2 (no server, no hardware).

Kinematics come from Pollen's own ``reachy2_symbolic_ik`` package (the analytic
IK used inside the real robot's stack), using its default geometric parameters
(shoulders at y = +/-0.2 m, 0.28 m upper arm and forearm, 10 cm tip). Forward
kinematics is implemented here by composing the same chain that the symbolic IK
inverts; ``tests/test_fake_kinematics.py`` checks FK(IK(T)) == T.

Joint motion is a velocity-limited servo (like the real robot's speed limit),
``goto_posture`` follows a minimum-jerk profile, and a synthetic stereo "head
camera" renders the arms, floor grid and any 3D markers the teleop layer asks
for, so the whole Quest loop can be exercised safely before touching hardware.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

from .kinematics import DEFAULT_KINEMATICS, HAVE_SYMBOLIC_IK, POSTURES, ArmKinematics  # noqa: F401 (POSTURES re-exported)
from .robot_interface import RobotInterface
from .transforms import R_from_rpy_extrinsic_deg, wrap_deg


def fk_chain(side: str, joints_deg: Sequence[float]) -> Dict[str, np.ndarray]:
    """Default-geometry forward kinematics (see :mod:`reachy2_teleop.kinematics`)."""
    return DEFAULT_KINEMATICS.fk_chain(side, joints_deg)


def fk(side: str, joints_deg: Sequence[float]) -> np.ndarray:
    return DEFAULT_KINEMATICS.fk(side, joints_deg)


def _ry(a: float) -> np.ndarray:
    return R.from_euler("y", a).as_matrix()


def _minimum_jerk(s: float) -> float:
    s = float(np.clip(s, 0.0, 1.0))
    return 10 * s**3 - 15 * s**4 + 6 * s**5


class _Trajectory:
    def __init__(self, q0: np.ndarray, q1: np.ndarray, duration: float) -> None:
        self.t0 = time.monotonic()
        self.q0 = np.asarray(q0, dtype=np.float64)
        self.q1 = np.asarray(q1, dtype=np.float64)
        self.duration = max(float(duration), 1e-3)

    def value(self, t: float) -> Tuple[np.ndarray, bool]:
        s = (t - self.t0) / self.duration
        done = s >= 1.0
        return self.q0 + (self.q1 - self.q0) * _minimum_jerk(s), done


class FakeReachy(RobotInterface):
    """See module docstring. Thread-safe: the camera thread and control loop share it."""

    mode = "INPROCESS_FAKE"
    has_stereo_camera = True
    has_torso_camera = True
    has_mobile_base = True
    BASE_CMD_TIMEOUT_S = 0.2  # like the robot: a speed command is valid for 200 ms

    def __init__(
        self,
        joint_speed_dps: float = 90.0,
        neck_speed_dps: float = 150.0,
        gripper_speed_pps: float = 250.0,
        start_posture: str = "elbow_90",
        camera_size: Tuple[int, int] = (640, 480),
        start_on: bool = True,
        ik_search_points: int = 16,
    ) -> None:
        if not HAVE_SYMBOLIC_IK:
            raise ImportError(
                "FakeReachy needs Pollen's reachy2_symbolic_ik: "
                "pip install git+https://github.com/pollen-robotics/reachy2_symbolic_ik"
            )
        self._lock = threading.RLock()
        self.joint_speed_dps = joint_speed_dps
        self.neck_speed_dps = neck_speed_dps
        self.gripper_speed_pps = gripper_speed_pps
        self.camera_size = camera_size
        self.ik_search_points = ik_search_points

        self._q = {s: np.array(POSTURES[start_posture][s], dtype=np.float64) for s in ("left", "right")}
        self._goal = {s: self._q[s].copy() for s in ("left", "right")}
        self._traj: Dict[str, Optional[_Trajectory]] = {"left": None, "right": None}
        self._neck = np.zeros(3)
        self._neck_goal = np.zeros(3)
        self._neck_traj: Optional[_Trajectory] = None
        self._grip = {"left": 100.0, "right": 100.0}
        self._grip_goal = {"left": 100.0, "right": 100.0}
        self._on = {"l_arm": start_on, "r_arm": start_on, "head": start_on, "l_gripper": start_on, "r_gripper": start_on}
        self._base_on = start_on
        self._odom = np.zeros(3)  # x, y (m), theta (deg)
        self._base_vel = np.zeros(3)  # vx, vy (m/s), vtheta (deg/s) in the base frame
        self._base_cmd_time = -np.inf
        self.base_commands = 0
        self._connected = False
        self._staged: Dict[str, np.ndarray] = {}
        self._staged_neck: Optional[np.ndarray] = None
        self._last_t = time.monotonic()
        self._goto_counter = 0
        self._active_gotos: Dict[int, List[str]] = {}
        self.sent_commands = 0

        self.kin = ArmKinematics(ik_search_points=ik_search_points)
        self.markers: List[Tuple[np.ndarray, Tuple[int, int, int], str]] = []  # (xyz, bgr, style) drawn by the camera

    # ------------------------------------------------------------------ lifecycle / power
    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def is_on(self) -> bool:
        return all(self._on.values())

    def turn_on(self) -> bool:
        for k in self._on:
            self._on[k] = True
        return True

    def turn_off(self) -> None:
        for k in self._on:
            self._on[k] = False

    def turn_off_smoothly(self) -> bool:
        h = self.goto_posture("default", 1.0)
        while not self.goto_finished(h):
            time.sleep(0.05)
        self.turn_off()
        return True

    def part_is_on(self, part: str) -> bool:
        return bool(self._on[part])

    # ------------------------------------------------------------------ simulated motion
    def _advance(self) -> None:
        """Velocity-limited servo towards goals; min-jerk for gotos. Called lazily by every accessor."""
        with self._lock:
            now = time.monotonic()
            dt = max(0.0, now - self._last_t)
            self._last_t = now
            for side in ("left", "right"):
                traj = self._traj[side]
                if traj is not None:
                    q, done = traj.value(now)
                    self._q[side] = q
                    self._goal[side] = q.copy()
                    if done:
                        self._traj[side] = None
                    continue
                if not self._on["l_arm" if side == "left" else "r_arm"]:
                    continue
                d = wrap_deg(self._goal[side] - self._q[side])
                step = self.joint_speed_dps * dt
                self._q[side] = self._q[side] + np.clip(d, -step, step)
            if self._neck_traj is not None:
                self._neck, done = self._neck_traj.value(now)
                self._neck_goal = self._neck.copy()
                if done:
                    self._neck_traj = None
            elif self._on["head"]:
                d = wrap_deg(self._neck_goal - self._neck)
                step = self.neck_speed_dps * dt
                self._neck = self._neck + np.clip(d, -step, step)
            for side in ("left", "right"):
                d = self._grip_goal[side] - self._grip[side]
                step = self.gripper_speed_pps * dt
                self._grip[side] = self._grip[side] + float(np.clip(d, -step, step))
            # mobile base: integrate the last speed command while it is still valid
            if now - self._base_cmd_time > self.BASE_CMD_TIMEOUT_S:
                self._base_vel = np.zeros(3)
            th = np.radians(self._odom[2])
            vx, vy, vth = self._base_vel
            self._odom[0] += (vx * np.cos(th) - vy * np.sin(th)) * dt
            self._odom[1] += (vx * np.sin(th) + vy * np.cos(th)) * dt
            self._odom[2] = float(wrap_deg(self._odom[2] + vth * dt))

    # ------------------------------------------------------------------ state
    def get_arm_joints(self, side: str) -> np.ndarray:
        self._advance()
        with self._lock:
            return self._q[side].copy()

    @property
    def fk_is_local(self) -> bool:
        return True

    def arm_fk(self, side: str, joints_deg: Optional[np.ndarray] = None) -> np.ndarray:
        if joints_deg is None:
            joints_deg = self.get_arm_joints(side)
        return self.kin.fk(side, joints_deg)

    @property
    def ik_is_local(self) -> bool:
        return True

    def arm_ik(self, side: str, pose: np.ndarray, q0_deg: Optional[np.ndarray] = None) -> np.ndarray:
        if q0_deg is None:
            q0_deg = self.get_arm_joints(side)
        with self._lock:
            return self.kin.ik(side, pose, q0_deg)

    @property
    def _last_theta(self) -> Dict[str, float]:  # kept for tests/debugging
        return self.kin._last_theta

    def get_neck_rpy(self) -> np.ndarray:
        self._advance()
        with self._lock:
            return self._neck.copy()

    def get_gripper_opening(self, side: str) -> float:
        self._advance()
        with self._lock:
            return float(self._grip[side])

    # ------------------------------------------------------------------ commands
    def stage_arm_goal(self, side: str, joints_deg: np.ndarray) -> None:
        with self._lock:
            self._staged[side] = np.asarray(joints_deg, dtype=np.float64).copy()

    def stage_neck_goal(self, rpy_deg: np.ndarray) -> None:
        with self._lock:
            self._staged_neck = np.asarray(rpy_deg, dtype=np.float64).copy()

    def send_staged(self) -> None:
        self._advance()
        with self._lock:
            for side, q in self._staged.items():
                if self._on["l_arm" if side == "left" else "r_arm"]:
                    self._traj[side] = None  # a streamed goal overrides a running goto (as on the robot)
                    self._goal[side] = q
            if self._staged_neck is not None and self._on["head"]:
                self._neck_goal = self._staged_neck
            self._staged = {}
            self._staged_neck = None
            self.sent_commands += 1

    def set_gripper_opening(self, side: str, opening_pct: float) -> None:
        with self._lock:
            if self._on["l_gripper" if side == "left" else "r_gripper"]:
                self._grip_goal[side] = float(np.clip(opening_pct, 0.0, 100.0))

    # ------------------------------------------------------------------ gotos
    def goto_posture(self, posture: str, duration_s: float) -> Any:
        self._advance()
        with self._lock:
            self._goto_counter += 1
            for side in ("left", "right"):
                self._traj[side] = _Trajectory(self._q[side], np.array(POSTURES[posture][side], dtype=np.float64), duration_s)
            self._active_gotos[self._goto_counter] = ["left", "right"]
            return self._goto_counter

    def goto_joints(self, arms: Dict[str, np.ndarray], neck_rpy_deg: Optional[np.ndarray], duration_s: float) -> Any:
        self._advance()
        with self._lock:
            self._goto_counter += 1
            moved = []
            for side, q in arms.items():
                if len(q) != 7:
                    raise ValueError(f"{side} arm: expected 7 joint targets, got {len(q)}")
                if self._on["l_arm" if side == "left" else "r_arm"]:
                    self._traj[side] = _Trajectory(self._q[side], np.asarray(q, dtype=np.float64), duration_s)
                    moved.append(side)
            if neck_rpy_deg is not None and self._on["head"]:
                self._neck_traj = _Trajectory(self._neck, np.asarray(neck_rpy_deg, dtype=np.float64), duration_s)
            self._active_gotos[self._goto_counter] = moved
            return self._goto_counter

    def goto_finished(self, handle: Any) -> bool:
        self._advance()
        with self._lock:
            return all(self._traj[s] is None for s in ("left", "right")) and self._neck_traj is None

    def cancel_all_goto(self) -> None:
        self._advance()
        with self._lock:
            for side in ("left", "right"):
                if self._traj[side] is not None:
                    self._traj[side] = None
                    self._goal[side] = self._q[side].copy()
            if self._neck_traj is not None:
                self._neck_traj = None
                self._neck_goal = self._neck.copy()

    def get_limits(self) -> Dict[str, Any]:
        return {"joint_speed_dps": self.joint_speed_dps}

    # ------------------------------------------------------------------ mobile base
    def base_is_on(self) -> bool:
        return self._base_on

    def get_base_odometry(self) -> Optional[Dict[str, float]]:
        self._advance()
        with self._lock:
            x, y, th = self._odom
            vx, vy, vth = self._base_vel
            return {"x": float(x), "y": float(y), "theta": float(th), "vx": float(vx), "vy": float(vy), "vtheta": float(vth)}

    def send_base_speed(self, vx: float, vy: float, vtheta_dps: float) -> None:
        self._advance()
        with self._lock:
            if not self._base_on:
                return
            self._base_vel = np.array([vx, vy, vtheta_dps], dtype=np.float64)
            self._base_cmd_time = time.monotonic()
            self.base_commands += 1

    # ------------------------------------------------------------------ synthetic stereo camera
    # Cameras sit in the head, ~30 cm above the torso origin, looking forward/down; they rotate with the neck.
    CAM_NECK_BASE = np.array([0.0, 0.0, 0.20])
    CAM_IN_HEAD = np.array([0.06, 0.0, 0.10])
    CAM_BASELINE = 0.065
    CAM_TILT_DEG = 32.0
    CAM_HFOV_DEG = 95.0
    FLOOR_Z = -1.05

    TORSO_CAM_POS = np.array([0.06, 0.0, -0.12])
    TORSO_CAM_TILT_DEG = 40.0

    def _camera_pose(self, eye: str) -> Tuple[np.ndarray, np.ndarray]:
        """eye in {'left', 'right'} (head cameras, follow the neck) or 'torso' (fixed chest camera)."""
        if eye == "torso":
            return self.TORSO_CAM_POS.copy(), _ry(np.radians(self.TORSO_CAM_TILT_DEG))
        with self._lock:
            neck = self._neck.copy()
        R_neck = R_from_rpy_extrinsic_deg(neck).as_matrix()
        R_tilt = _ry(np.radians(self.CAM_TILT_DEG))
        off = self.CAM_IN_HEAD + np.array([0.0, (self.CAM_BASELINE / 2) * (1 if eye == "left" else -1), 0.0])
        c = self.CAM_NECK_BASE + R_neck @ off
        return c, R_neck @ R_tilt

    def stereo_disparity_px(self, depth_m: float, width_px: int) -> Optional[float]:
        if depth_m <= 0:
            return None
        W = self.camera_size[0]
        f = (W / 2) / np.tan(np.radians(self.CAM_HFOV_DEG) / 2)
        return f * self.CAM_BASELINE / depth_m * (width_px / W)

    def project_points(self, points_xyz: np.ndarray, eye: str) -> np.ndarray:
        """Torso-frame points -> pixel coords (N,2); NaN where behind the camera."""
        W, H = self.camera_size
        f = (W / 2) / np.tan(np.radians(self.CAM_HFOV_DEG) / 2)
        c, Rc = self._camera_pose(eye)
        pts = np.atleast_2d(np.asarray(points_xyz, dtype=np.float64))
        local = (pts - c) @ Rc  # == Rc.T @ (p - c) per point
        out = np.full((pts.shape[0], 2), np.nan)
        front = local[:, 0] > 0.03
        out[front, 0] = W / 2 - f * local[front, 1] / local[front, 0]
        out[front, 1] = H / 2 - f * local[front, 2] / local[front, 0]
        return out

    def _draw_segment(self, img: np.ndarray, a: np.ndarray, b: np.ndarray, eye: str, color, thickness: int = 1) -> None:
        pts = self.project_points(np.stack([a, b]), eye)
        if np.any(np.isnan(pts)):
            return
        p0 = tuple(int(round(v)) for v in pts[0])
        p1 = tuple(int(round(v)) for v in pts[1])
        cv2.line(img, p0, p1, color, thickness, cv2.LINE_AA)

    def render_eye(self, eye: str) -> np.ndarray:
        W, H = self.camera_size
        img = np.full((H, W, 3), (40, 36, 32), dtype=np.uint8)
        # floor grid
        for x in np.arange(0.0, 2.01, 0.25):
            self._draw_segment(img, np.array([x, -1.5, self.FLOOR_Z]), np.array([x, 1.5, self.FLOOR_Z]), eye, (70, 70, 70))
        for y in np.arange(-1.5, 1.51, 0.25):
            self._draw_segment(img, np.array([0.0, y, self.FLOOR_Z]), np.array([2.0, y, self.FLOOR_Z]), eye, (70, 70, 70))
        # a "table" edge 60 cm ahead at hip height, for depth reference
        for z in (-0.45,):
            self._draw_segment(img, np.array([0.45, -0.6, z]), np.array([0.45, 0.6, z]), eye, (90, 120, 150), 2)
            self._draw_segment(img, np.array([0.45, -0.6, z]), np.array([1.0, -0.6, z]), eye, (90, 120, 150), 2)
            self._draw_segment(img, np.array([0.45, 0.6, z]), np.array([1.0, 0.6, z]), eye, (90, 120, 150), 2)
        # arms
        colors = {"left": (255, 200, 0), "right": (200, 0, 255)}
        for side in ("left", "right"):
            chain = fk_chain(side, self.get_arm_joints(side))
            pts = [chain[k][:3, 3] for k in ("shoulder", "elbow", "wrist", "tip")]
            for a, b in zip(pts[:-1], pts[1:]):
                self._draw_segment(img, a, b, eye, colors[side], 3)
            tip = chain["tip"]
            # gripper: fingers along -z of the tip frame, jaw across y, opening scales with gripper %
            half = 0.01 + 0.03 * self.get_gripper_opening(side) / 100.0
            fingers = -tip[:3, 2]
            jaw = tip[:3, 1]
            base = tip[:3, 3]
            for s in (-1, 1):
                self._draw_segment(img, base + s * half * jaw, base + s * half * jaw + 0.06 * fingers, eye, colors[side], 2)
            self._draw_segment(img, base - half * jaw, base + half * jaw, eye, colors[side], 2)
            uv = self.project_points(base, eye)[0]
            if not np.any(np.isnan(uv)):
                cv2.circle(img, (int(uv[0]), int(uv[1])), 5, colors[side], 1, cv2.LINE_AA)
        # external markers (targets from the teleop layer)
        for xyz, color, style in list(self.markers):
            uv = self.project_points(xyz, eye)[0]
            if np.any(np.isnan(uv)):
                continue
            u, v = int(uv[0]), int(uv[1])
            if style == "cross":
                cv2.line(img, (u - 8, v - 8), (u + 8, v + 8), color, 2, cv2.LINE_AA)
                cv2.line(img, (u - 8, v + 8), (u + 8, v - 8), color, 2, cv2.LINE_AA)
            else:
                cv2.circle(img, (u, v), 7, color, 2, cv2.LINE_AA)
        return img

    def set_markers(self, markers: Iterable[Tuple[np.ndarray, Tuple[int, int, int], str]]) -> None:
        self.markers = list(markers)

    def get_stereo_frames(self) -> Optional[Tuple[np.ndarray, np.ndarray, int]]:
        return self.render_eye("left"), self.render_eye("right"), time.time_ns()

    def get_torso_frame(self) -> Optional[Tuple[np.ndarray, int]]:
        img = self.render_eye("torso")
        cv2.putText(img, "torso cam (fake)", (8, img.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1, cv2.LINE_AA)
        return img, time.time_ns()

    def get_head_left_frame(self) -> Optional[Tuple[np.ndarray, int]]:
        return self.render_eye("left"), time.time_ns()
