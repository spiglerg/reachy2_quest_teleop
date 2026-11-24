"""Minimal robot abstraction shared by the real Reachy 2 SDK and the in-process fake.

Angles are degrees everywhere at this boundary (like the SDK); poses are 4x4
homogeneous matrices in Reachy's torso frame; gripper openings are percentages.
"""

from __future__ import annotations

import logging
import time
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor

ARM_JOINT_NAMES = [
    "shoulder_pitch",
    "shoulder_roll",
    "elbow_yaw",
    "elbow_pitch",
    "wrist_roll",
    "wrist_pitch",
    "wrist_yaw",
]
SIDES = ("left", "right")

log = logging.getLogger(__name__)


class IKError(Exception):
    """Raised when the robot cannot find a joint configuration for a pose."""


@dataclass
class ArmSnapshot:
    joints_deg: np.ndarray  # (7,)
    ee_pose: np.ndarray  # (4, 4) torso frame, tip/TCP frame
    gripper_opening_pct: float
    is_on: bool
    gripper_is_on: bool


@dataclass
class BaseSnapshot:
    present: bool = False
    is_on: bool = False
    odom: np.ndarray = field(default_factory=lambda: np.zeros(3))  # x (m), y (m), theta (deg) in the odometry frame
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3))  # vx (m/s), vy (m/s), vtheta (deg/s)
    lidar: str = ""  # robot-side LiDAR safety: "", NO_OBJECT_DETECTED, OBJECT_DETECTED_SLOWDOWN, OBJECT_DETECTED_STOP, DETECTION_ERROR


@dataclass
class RobotSnapshot:
    t: float  # time.monotonic()
    left: ArmSnapshot
    right: ArmSnapshot
    neck_rpy_deg: np.ndarray  # (3,) roll, pitch, yaw (extrinsic xyz)
    head_is_on: bool
    base: BaseSnapshot = field(default_factory=BaseSnapshot)


class RobotInterface(ABC):
    """What the teleop env needs from a robot. Implemented by :class:`Reachy2SDKRobot` and ``FakeReachy``."""

    mode: str = "UNKNOWN"  # the SDK's ReachyInfo.mode ("REAL", "FAKE", ...) or "INPROCESS_FAKE"
    has_stereo_camera: bool = False

    @property
    def fk_is_local(self) -> bool:
        """True when arm_fk() is a cheap local computation (the env then tracks achieved poses per step)."""
        return False
    has_torso_camera: bool = False
    has_mobile_base: bool = False

    # --- lifecycle ---------------------------------------------------------------------------
    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def disconnect(self) -> None: ...

    @abstractmethod
    def is_connected(self) -> bool: ...

    def describe(self) -> str:
        return f"<{type(self).__name__} mode={self.mode}>"

    # --- power ----------------------------------------------------------------------------------
    @abstractmethod
    def is_on(self) -> bool: ...

    @abstractmethod
    def turn_on(self) -> bool: ...

    @abstractmethod
    def part_is_on(self, part: str) -> bool:
        """part in {'l_arm','r_arm','head','l_gripper','r_gripper'}"""

    def turn_off_smoothly(self) -> bool:
        """Bring the arms to the hanging posture while reducing torque, then make everything compliant.

        On the real robot this *moves the arms* (SDK ``turn_off_smoothly``). Default: not supported.
        """
        return False

    # --- state ------------------------------------------------------------------------------------
    @abstractmethod
    def get_arm_joints(self, side: str) -> np.ndarray: ...

    @abstractmethod
    def arm_fk(self, side: str, joints_deg: Optional[np.ndarray] = None) -> np.ndarray: ...

    @abstractmethod
    def arm_ik(self, side: str, pose: np.ndarray, q0_deg: Optional[np.ndarray] = None) -> np.ndarray: ...

    @property
    def ik_is_local(self) -> bool:
        """True when :meth:`arm_ik` runs in-process (no network round trip); the env then solves inline."""
        return False

    @abstractmethod
    def get_neck_rpy(self) -> np.ndarray: ...

    @abstractmethod
    def get_gripper_opening(self, side: str) -> float: ...

    def snapshot(self) -> RobotSnapshot:
        arms = {}
        for side in SIDES:
            q = self.get_arm_joints(side)
            arms[side] = ArmSnapshot(
                joints_deg=q,
                ee_pose=self.arm_fk(side, q),
                gripper_opening_pct=self.get_gripper_opening(side),
                is_on=self.part_is_on("l_arm" if side == "left" else "r_arm"),
                gripper_is_on=self.part_is_on("l_gripper" if side == "left" else "r_gripper"),
            )
        base = BaseSnapshot()
        if self.has_mobile_base:
            odom = self.get_base_odometry()
            if odom is not None:
                base = BaseSnapshot(
                    present=True,
                    is_on=self.base_is_on(),
                    odom=np.array([odom["x"], odom["y"], odom["theta"]], dtype=np.float64),
                    vel=np.array([odom["vx"], odom["vy"], odom["vtheta"]], dtype=np.float64),
                    lidar=self.base_lidar_status(),
                )
        return RobotSnapshot(
            t=time.monotonic(),
            left=arms["left"],
            right=arms["right"],
            neck_rpy_deg=self.get_neck_rpy(),
            head_is_on=self.part_is_on("head"),
            base=base,
        )

    # --- mobile base (optional) -----------------------------------------------------------------
    def base_is_on(self) -> bool:
        return False

    def get_base_odometry(self) -> Optional[Dict[str, float]]:
        """x, y (m), theta (deg), vx, vy (m/s), vtheta (deg/s) in the odometry frame; None if no base."""
        return None

    def send_base_speed(self, vx: float, vy: float, vtheta_dps: float) -> None:  # noqa: B027
        """Velocity command in the base frame; on the robot it is valid for 200 ms (resend every step)."""

    def base_lidar_status(self) -> str:
        return ""

    # --- commands (staged, then flushed in one call like the SDK) -------------------------
    @abstractmethod
    def stage_arm_goal(self, side: str, joints_deg: np.ndarray) -> None: ...

    @abstractmethod
    def stage_neck_goal(self, rpy_deg: np.ndarray) -> None: ...

    @abstractmethod
    def send_staged(self) -> None: ...

    @abstractmethod
    def set_gripper_opening(self, side: str, opening_pct: float) -> None: ...

    # --- predefined motions -------------------------------------------------------------------
    @abstractmethod
    def goto_posture(self, posture: str, duration_s: float) -> Any:
        """Non-blocking; returns a handle for :meth:`goto_finished`."""

    @abstractmethod
    def goto_joints(self, arms: Dict[str, np.ndarray], neck_rpy_deg: Optional[np.ndarray], duration_s: float) -> Any:
        """Non-blocking minimum-jerk move in joint space: ``arms`` = {side: 7 joint targets (deg)}, optionally the
        neck (roll, pitch, yaw deg). Parts that are off are skipped. Returns a handle for :meth:`goto_finished`."""

    @abstractmethod
    def goto_finished(self, handle: Any) -> bool: ...

    @abstractmethod
    def cancel_all_goto(self) -> None: ...

    # --- limits ------------------------------------------------------------------------------------
    def set_speed_limits(self, pct: float) -> None:  # noqa: B027 - optional
        """Percentage of the maximum motor speed (SDK semantics). Real robot only: simulators ignore it."""
        log.warning("%s has no speed limit; --speed-limit ignored", type(self).__name__)

    def set_torque_limits(self, pct: float) -> None:  # noqa: B027 - optional
        pass

    def get_limits(self) -> Dict[str, Any]:
        return {}

    # --- cameras --------------------------------------------------------------------------------
    @abstractmethod
    def get_stereo_frames(self) -> Optional[Tuple[np.ndarray, np.ndarray, int]]:
        """Head cameras: (left_bgr, right_bgr, timestamp_ns) or None if unavailable."""

    def get_head_left_frame(self) -> Optional[Tuple[np.ndarray, int]]:
        """Left head camera only: (bgr, timestamp_ns) or None. Robots that can fetch one eye override this."""
        res = self.get_stereo_frames()
        return None if res is None else (res[0], res[2])

    def get_torso_frame(self) -> Optional[Tuple[np.ndarray, int]]:
        """Torso (chest) RGB camera: (bgr, timestamp_ns) or None if unavailable."""
        return None

    def stereo_disparity_px(self, depth_m: float, width_px: int) -> Optional[float]:
        """Pixel disparity (x_left - x_right) of a point ``depth_m`` in front of the head cameras, in frames
        ``width_px`` wide; None when the stereo geometry is unknown. Lets the HUD be drawn at a depth."""
        return None


class _BaseSpeedKeeper(threading.Thread):
    """Keeps the base in velocity mode: re-sends the latest speed command every ``period_s``, forever.

    The robot executes a speed command for only 200 ms, so a refresh independent of the control loop is
    needed. While the base is enabled the command stream never stops: the sticks at rest mean velocity zero
    (the base stays in ``cmd_vel``, not braked). If the control loop stops updating the command for
    ``stale_s`` (crash, stalled loop, headset lost) the thread sends zeros until it is updated again.
    """

    def __init__(self, send_fn, period_s: float = 0.05, stale_s: float = 0.4) -> None:
        super().__init__(name="base-speed", daemon=True)
        self._send = send_fn  # (vx, vy, vtheta_dps) -> None
        self.period_s = period_s
        self.stale_s = stale_s
        self._lock = threading.Lock()
        self._cmd: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._t = time.monotonic()
        self._stop = threading.Event()
        self.sent = 0
        self._was_moving = False
        self._stale_warned = False

    def set(self, vx: float, vy: float, vtheta_dps: float) -> None:
        with self._lock:
            self._cmd = (float(vx), float(vy), float(vtheta_dps))
            self._t = time.monotonic()
            self._stale_warned = False

    def stop(self) -> None:
        self._stop.set()
        try:
            self._send(0.0, 0.0, 0.0)
        except Exception:  # noqa: BLE001
            pass

    def run(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                cmd, t = self._cmd, self._t
            moving = any(abs(v) > 1e-6 for v in cmd)
            stale = time.monotonic() - t > self.stale_s
            if stale and moving:
                cmd = (0.0, 0.0, 0.0)
                moving = False
                if not self._stale_warned:
                    self._stale_warned = True
                    log.warning("base: no update from the control loop for %.1f s, sending zero velocity", self.stale_s)
            if moving != self._was_moving:
                log.info("base: %s", f"moving {np.round(cmd, 3).tolist()}" if moving else "velocity zero (still in cmd_vel)")
                self._was_moving = moving
            try:
                self._send(*cmd)
                self.sent += 1
            except Exception as e:  # noqa: BLE001
                log.warning("base speed command failed: %r", e)
            self._stop.wait(self.period_s)


# ---------------------------------------------------------------------------------------------------
# Real robot (or Pollen's docker simulator, which speaks the same gRPC API)
# ---------------------------------------------------------------------------------------------------
class Reachy2SDKRobot(RobotInterface):
    """Thin wrapper over ``reachy2_sdk.ReachySDK`` (tested against reachy2-sdk 1.0.15)."""

    has_stereo_camera = True
    has_torso_camera = True

    ODOM_PERIOD_S = 0.25  # odometry is one gRPC call; the base state does not need the control rate

    FK_VALIDATION_MM = 5.0
    FK_VALIDATION_DEG = 1.0
    FK_VALIDATION_SAMPLES = 8  # joint configurations per arm sent to the robot's FK service (no motion involved)

    def __init__(
        self,
        host: str,
        local_fk: bool = True,
        local_ik: bool = True,
        base_control_mode: Optional[str] = None,
        lidar_distances: Optional[Tuple[float, float]] = None,
    ) -> None:
        """``local_fk`` / ``local_ik``: compute FK / IK in this process with Pollen's arm model instead of calling the
        robot's FK/IK services (each call costs ~15 ms of compute on the robot). Enabled only if, at connect, the local
        FK reproduces the robot's FK for the current pose and for random joint configurations covering the workspace
        (within FK_VALIDATION_MM / FK_VALIDATION_DEG); otherwise the robot's services are used.
        The mobile base is kept in cmd_vel and its stick velocity refreshed at 20 Hz for the whole session (zero when
        the sticks rest; brake only at disconnect)."""
        self.base_control_mode = base_control_mode  # None = keep; "pid" | "open_loop"
        self.lidar_distances = lidar_distances  # (slowdown_m, critical_m) to set at connect; defaults restored at disconnect
        self._lidar_changed = False
        self.host = host
        self.reachy = None
        self._arms = {}
        self._camera_warned = False
        self._torso_warned = False
        self._stereo_pool: Optional[ThreadPoolExecutor] = None  # fetches the right eye while the left is in flight
        self._cams = None  # the SDK's CameraManager, cached at connect
        self._stereo_geom: Optional[Tuple[float, float, float]] = None  # (fx px, image width px, baseline m)
        self._stereo_geom_tried = False
        self._want_local_fk = local_fk or local_ik
        self._want_local_ik = local_ik
        self._kin = None  # ArmKinematics when local FK is validated
        self._odom_cache: Optional[Dict[str, float]] = None
        self._odom_time = 0.0
        self._base_keeper: Optional[_BaseSpeedKeeper] = None

    def _disable_sdk_inactivity_reminder(self) -> None:
        """Neutralise ``ReachySDK._check_inactivity_from_user``.

        In REAL mode the SDK intercepts every public attribute access on the ReachySDK object and, to print an
        inactivity reminder after 60 s, cancels and re-creates a ``threading.Timer`` each time: one new OS thread
        per attribute access, several hundred per second from the control loop, with timer bookkeeping that is
        not thread-safe. The reminder is informational only; the operator is looking at the robot."""
        try:
            if hasattr(self.reachy, "_check_inactivity_from_user"):
                timer = getattr(self.reachy, "_inactivity_timer", None)
                if timer is not None:
                    timer.cancel()
                self.reachy._check_inactivity_from_user = lambda *a, **k: None  # instance attribute shadows the method
                log.info("SDK inactivity reminder disabled (it spawned a thread per attribute access)")
        except Exception as e:  # noqa: BLE001
            log.warning("could not disable the SDK inactivity reminder: %r", e)

    # lifecycle
    def connect(self) -> None:
        from reachy2_sdk import ReachySDK  # imported lazily so the fake works without the SDK

        self.reachy = ReachySDK(host=self.host)
        if not self.reachy.is_connected():
            raise ConnectionError(f"could not connect to Reachy at {self.host} (is the SDK server running?)")
        if self.reachy.l_arm is None or self.reachy.r_arm is None:
            raise RuntimeError("this teleop needs a full kit (both arms); the robot reports only one arm")
        self._arms = {"left": self.reachy.l_arm, "right": self.reachy.r_arm}
        self.mode = str(self.reachy.info.mode) if self.reachy.info is not None else "UNKNOWN"
        self.has_mobile_base = self.reachy.mobile_base is not None
        self._disable_sdk_inactivity_reminder()
        self._cams = self.reachy.cameras  # cached: the camera threads must not touch the SDK object (see above)
        log.info("connected to Reachy %s mode=%s mobile_base=%s", self.host, self.mode, self.has_mobile_base)
        if self._want_local_fk:
            self._validate_local_fk()
        if self._want_local_ik:
            if self._kin is not None:
                log.info("local IK enabled (no IK gRPC calls); solutions are FK-verified and continuity-checked locally")
            else:
                log.warning("local IK not available (model not validated): using the robot's IK service")
        if self.has_mobile_base:
            mb = self.reachy.mobile_base
            if self.base_control_mode is not None:
                try:
                    mb._set_control_mode(self.base_control_mode)
                    log.info("mobile base wheel control mode set to %s", self.base_control_mode)
                except Exception as e:  # noqa: BLE001
                    log.warning("could not set the base control mode: %r", e)
            if self.lidar_distances is not None:
                try:
                    mb.lidar.safety_slowdown_distance = float(self.lidar_distances[0])
                    mb.lidar.safety_critical_distance = float(self.lidar_distances[1])
                    self._lidar_changed = True
                    log.warning("LiDAR safety distances set to slowdown %.2f m / critical %.2f m (defaults restored at exit)", *self.lidar_distances)
                except Exception as e:  # noqa: BLE001
                    log.warning("could not set the LiDAR safety distances: %r", e)
            log.info("mobile base present (wheel control %s, drive mode %s); velocity driver starts with the first stick command", mb._control_mode, mb._drive_mode)

    def compare_fk_with_robot(self, samples: int = FK_VALIDATION_SAMPLES, seed: int = 0) -> Dict[str, float]:
        """Max position/orientation difference between local and robot FK over the current joints plus random ones.

        Only the robot's FK *service* is queried (joint values in, pose out): nothing moves.
        """
        from .kinematics import ArmKinematics
        from .transforms import pose_R, rotation_between_deg

        kin = ArmKinematics()
        rng = np.random.default_rng(seed)
        lo = np.array([-150, -30, -90, -125, -120, -45, -120], dtype=float)
        hi = np.array([90, 120, 90, 5, 120, 45, 120], dtype=float)
        worst_mm, worst_deg = 0.0, 0.0
        for side in SIDES:
            configs = [self.get_arm_joints(side)] + [rng.uniform(lo, hi) for _ in range(samples)]
            for q in configs:
                if side == "left":
                    q = q * np.array([1, -1, -1, 1, -1, 1, -1])  # mirror the roll/yaw joints for the left arm
                T_robot = self._arm_fk_rpc(side, q)
                T_local = kin.fk(side, q)
                worst_mm = max(worst_mm, float(np.linalg.norm(T_robot[:3, 3] - T_local[:3, 3])) * 1000)
                worst_deg = max(worst_deg, rotation_between_deg(pose_R(T_robot), pose_R(T_local)))
        return {"max_mm": worst_mm, "max_deg": worst_deg, "configs_per_arm": samples + 1}

    def _validate_local_fk(self) -> None:
        """Enable the local kinematic model only if it reproduces the robot's FK across the workspace."""
        try:
            from .kinematics import HAVE_SYMBOLIC_IK, ArmKinematics

            if not HAVE_SYMBOLIC_IK:
                log.info("reachy2_symbolic_ik not available: using the robot's FK/IK services")
                return
            cmp = self.compare_fk_with_robot()
            if cmp["max_mm"] < self.FK_VALIDATION_MM and cmp["max_deg"] < self.FK_VALIDATION_DEG:
                self._kin = ArmKinematics()
                log.info(
                    "local kinematics validated against the robot's FK over %d configurations per arm (max %.2f mm / %.2f deg)",
                    cmp["configs_per_arm"], cmp["max_mm"], cmp["max_deg"],
                )
            else:
                log.warning(
                    "local kinematics differ from the robot's FK by %.1f mm / %.1f deg: using the robot's FK/IK services",
                    cmp["max_mm"], cmp["max_deg"],
                )
        except Exception as e:  # noqa: BLE001
            log.warning("local FK validation failed (%r): using the robot's FK/IK services", e)

    def disconnect(self) -> None:
        if self._base_keeper is not None:
            self._base_keeper.stop()  # sends a final zero velocity
            self._base_keeper = None
            try:
                self.reachy.mobile_base._set_drive_mode("brake")
                log.info("mobile base: brake")
            except Exception as e:  # noqa: BLE001
                log.warning("could not brake the mobile base: %r", e)
        if self._lidar_changed and self.reachy is not None and self.reachy.mobile_base is not None:
            try:
                self.reachy.mobile_base.lidar.reset_safety_default_distances()
                log.info("LiDAR safety distances restored to defaults")
            except Exception as e:  # noqa: BLE001
                log.warning("could not restore the LiDAR safety distances: %r", e)
        if self.reachy is not None:
            try:
                self.reachy.disconnect()
            finally:
                self.reachy = None

    def is_connected(self) -> bool:
        return self.reachy is not None and self.reachy.is_connected()

    def describe(self) -> str:
        if self.reachy is None:
            return "<Reachy2SDKRobot disconnected>"
        info = self.reachy.info
        return (
            f"<Reachy2SDKRobot host={self.host} mode={self.mode} config={getattr(info, 'config', '?')} "
            f"core={getattr(info, 'core_software_version', '?')} battery={getattr(info, 'battery_voltage', float('nan')):.1f}V>"
        )

    # power
    def is_on(self) -> bool:
        return bool(self.reachy.is_on())

    def turn_on(self) -> bool:
        return bool(self.reachy.turn_on())

    def turn_off_smoothly(self) -> bool:
        return bool(self.reachy.turn_off_smoothly())

    def part_is_on(self, part: str) -> bool:
        r = self.reachy
        if part == "l_arm":
            return bool(r.l_arm.is_on(check_gripper=False))
        if part == "r_arm":
            return bool(r.r_arm.is_on(check_gripper=False))
        if part == "head":
            return bool(r.head is not None and r.head.is_on())
        if part == "l_gripper":
            return bool(r.l_arm.gripper is not None and r.l_arm.gripper.is_on())
        if part == "r_gripper":
            return bool(r.r_arm.gripper is not None and r.r_arm.gripper.is_on())
        raise ValueError(part)

    @staticmethod
    def _arm_joint_objects(arm) -> list:
        """The 7 arm joints in the SDK's order; ``arm.joints`` also contains the gripper."""
        return [arm.shoulder.pitch, arm.shoulder.roll, arm.elbow.yaw, arm.elbow.pitch, arm.wrist.roll, arm.wrist.pitch, arm.wrist.yaw]

    # state
    def get_arm_joints(self, side: str) -> np.ndarray:
        # present positions are kept up to date locally by the SDK's 100 Hz state stream (no RPC)
        return np.array([j.present_position for j in self._arm_joint_objects(self._arms[side])], dtype=np.float64)

    @property
    def fk_is_local(self) -> bool:
        return self._kin is not None

    def _arm_fk_rpc(self, side: str, joints_deg: Optional[np.ndarray] = None) -> np.ndarray:
        arm = self._arms[side]
        q = None if joints_deg is None else [float(v) for v in joints_deg]
        return np.asarray(arm.forward_kinematics(q), dtype=np.float64)

    def arm_fk(self, side: str, joints_deg: Optional[np.ndarray] = None) -> np.ndarray:
        if self._kin is not None:
            if joints_deg is None:
                joints_deg = self.get_arm_joints(side)
            return self._kin.fk(side, joints_deg)
        return self._arm_fk_rpc(side, joints_deg)

    def _robot_ik_rpc(self, side: str, pose: np.ndarray, q0_deg: Optional[np.ndarray] = None) -> np.ndarray:
        arm = self._arms[side]
        q0 = None if q0_deg is None else [float(v) for v in q0_deg]
        try:
            sol = arm.inverse_kinematics(np.asarray(pose, dtype=np.float64), q0=q0)
        except ValueError as e:
            raise IKError(str(e)) from e
        return np.asarray(sol, dtype=np.float64)

    @property
    def ik_is_local(self) -> bool:
        return self._want_local_ik and self._kin is not None

    def arm_ik(self, side: str, pose: np.ndarray, q0_deg: Optional[np.ndarray] = None) -> np.ndarray:
        if self._want_local_ik and self._kin is not None:
            if q0_deg is None:
                q0_deg = self.get_arm_joints(side)
            return self._kin.ik(side, pose, q0_deg)
        return self._robot_ik_rpc(side, pose, q0_deg)

    def get_neck_rpy(self) -> np.ndarray:
        head = self.reachy.head
        if head is None or head.neck is None:
            return np.zeros(3)
        return np.asarray(head.get_current_positions(), dtype=np.float64)

    def get_gripper_opening(self, side: str) -> float:
        g = self._arms[side].gripper
        return float(g.opening) if g is not None else float("nan")

    # commands
    def stage_arm_goal(self, side: str, joints_deg: np.ndarray) -> None:
        joints = self._arm_joint_objects(self._arms[side])
        if len(joints_deg) != 7:
            raise ValueError(f"expected 7 joint values, got {len(joints_deg)}")
        for joint, value in zip(joints, joints_deg):
            joint.goal_position = float(value)

    def stage_neck_goal(self, rpy_deg: np.ndarray) -> None:
        neck = self.reachy.head.neck if self.reachy.head is not None else None
        if neck is None:
            return
        neck.roll.goal_position = float(rpy_deg[0])
        neck.pitch.goal_position = float(rpy_deg[1])
        neck.yaw.goal_position = float(rpy_deg[2])

    def send_staged(self) -> None:
        # one gRPC call for every staged joint of arms + head (+ grippers if any staged)
        self.reachy.send_goal_positions(check_positions=False)

    def set_gripper_opening(self, side: str, opening_pct: float) -> None:
        g = self._arms[side].gripper
        if g is None or not g.is_on():
            return
        g.set_opening(float(np.clip(opening_pct, 0.0, 100.0)))

    # predefined motions
    def goto_posture(self, posture: str, duration_s: float) -> Any:
        ids = []
        for arm in self._arms.values():
            ids.append(arm.goto_posture(posture, duration=duration_s, wait=False, wait_for_goto_end=False))
        return ids

    def goto_joints(self, arms: Dict[str, np.ndarray], neck_rpy_deg: Optional[np.ndarray], duration_s: float) -> Any:
        ids = []
        for side, q in arms.items():
            if len(q) != 7:
                raise ValueError(f"{side} arm: expected 7 joint targets, got {len(q)}")
            if not self.part_is_on("l_arm" if side == "left" else "r_arm"):
                log.warning("%s arm is off: goto skipped", side)
                continue
            gid = self._arms[side].goto([float(v) for v in q], duration=float(duration_s), wait=False, interpolation_mode="minimum_jerk")
            if getattr(gid, "id", 0) == -1:  # the SDK returns id -1 for a rejected request (part off, bad target)
                log.warning("the robot rejected the %s arm goto", side)
            else:
                ids.append(gid)
        if neck_rpy_deg is not None and self.reachy.head is not None and self.part_is_on("head"):
            gid = self.reachy.head.goto([float(v) for v in neck_rpy_deg], duration=float(duration_s), wait=False)
            if getattr(gid, "id", 0) == -1:
                log.warning("the robot rejected the neck goto")
            else:
                ids.append(gid)
        return ids

    def goto_finished(self, handle: Any) -> bool:
        return all(self.reachy.is_goto_finished(gid) for gid in handle)

    def cancel_all_goto(self) -> None:
        self.reachy.cancel_all_goto()

    # limits
    def set_speed_limits(self, pct: float) -> None:
        for arm in self._arms.values():
            arm.set_speed_limits(int(pct))
        if self.reachy.head is not None:
            self.reachy.head.set_speed_limits(int(pct))

    def set_torque_limits(self, pct: float) -> None:
        for arm in self._arms.values():
            arm.set_torque_limits(int(pct))

    def get_limits(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for side, arm in self._arms.items():
            for name in ("shoulder", "elbow", "wrist"):
                act = getattr(arm, name)
                try:
                    out[f"{side}.{name}.speed"] = act.get_speed_limits()
                    out[f"{side}.{name}.torque"] = act.get_torque_limits()
                except Exception as e:  # noqa: BLE001
                    out[f"{side}.{name}"] = f"unavailable ({e})"
        return out

    # mobile base
    def base_is_on(self) -> bool:
        mb = self.reachy.mobile_base
        return bool(mb is not None and mb.is_on())

    def get_base_odometry(self) -> Optional[Dict[str, float]]:
        mb = self.reachy.mobile_base
        if mb is None:
            return None
        now = time.monotonic()
        if self._odom_cache is not None and now - self._odom_time < self.ODOM_PERIOD_S:
            return self._odom_cache
        self._odom_cache = dict(mb.odometry)  # one gRPC call; theta/vtheta in degrees
        self._odom_time = now
        return self._odom_cache

    def _send_base_speed_now(self, vx: float, vy: float, vtheta_dps: float) -> None:
        mb = self.reachy.mobile_base if self.reachy is not None else None
        if mb is None or not mb.is_on():
            return
        mb.set_goal_speed(float(vx), float(vy), float(vtheta_dps))
        mb.send_speed_command()

    def _start_base_driver(self) -> None:
        mb = self.reachy.mobile_base
        try:
            mb.cancel_all_goto()  # a goto left by the dashboard or a previous script would fight velocity commands
        except Exception as e:  # noqa: BLE001
            log.warning("cancel_all_goto on the base failed: %r", e)
        try:
            mb._set_drive_mode("cmd_vel")
        except Exception as e:  # noqa: BLE001
            log.warning("could not set cmd_vel: %r", e)
        self._base_keeper = _BaseSpeedKeeper(self._send_base_speed_now)
        self._base_keeper.start()
        log.info("mobile base: cmd_vel, velocity refreshed every 50 ms until exit")

    def send_base_speed(self, vx: float, vy: float, vtheta_dps: float) -> None:
        """Hands the velocity command to the base driver thread (started on first use)."""
        if self.reachy is None or self.reachy.mobile_base is None:
            return
        if self._base_keeper is None:
            self._start_base_driver()
        self._base_keeper.set(vx, vy, vtheta_dps)

    def base_lidar_status(self) -> str:
        mb = self.reachy.mobile_base if self.reachy is not None else None
        try:
            return str(mb.lidar.obstacle_detection_status) if mb is not None else ""
        except Exception:  # noqa: BLE001
            return ""

    # cameras
    @staticmethod
    def _fetch_frame(cam, view=None) -> Optional[Tuple[np.ndarray, int]]:
        """One camera view as (bgr, timestamp_ns): the SDK's compressed JPEG decoded here with OpenCV.

        The SDK's ``get_frame`` decodes and then copies the image with ``astype`` while holding the GIL; decoding
        the JPEG ourselves releases the GIL for the whole decode and skips the copy."""
        res = cam.get_compressed_frame(view) if view is not None else cam.get_compressed_frame()
        if res is None:
            return None
        data, ts = res
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return None
        return img, int(ts)

    def get_stereo_frames(self) -> Optional[Tuple[np.ndarray, np.ndarray, int]]:
        from reachy2_sdk.media.camera import CameraView

        cams = self._cams
        cam = cams.teleop if cams is not None else None
        if cam is None:
            if not self._camera_warned:
                log.warning("teleop (head) camera not available on this robot")
                self._camera_warned = True
            return None
        # one GetFrame request costs ~45 ms on the robot (JPEG encode on demand) but requests are served
        # concurrently: fetch and decode the right eye in a helper thread while this thread does the left one
        if self._stereo_pool is None:
            self._stereo_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="stereo-right")
        right_future = self._stereo_pool.submit(self._fetch_frame, cam, CameraView.RIGHT)
        left = self._fetch_frame(cam, CameraView.LEFT)
        right = right_future.result()
        if left is None or right is None:
            return None
        return left[0], right[0], left[1]

    def get_head_left_frame(self) -> Optional[Tuple[np.ndarray, int]]:
        from reachy2_sdk.media.camera import CameraView

        cams = self._cams
        cam = cams.teleop if cams is not None else None
        if cam is None:
            if not self._camera_warned:
                log.warning("teleop (head) camera not available on this robot")
                self._camera_warned = True
            return None
        return self._fetch_frame(cam, CameraView.LEFT)

    def stereo_disparity_px(self, depth_m: float, width_px: int) -> Optional[float]:
        geom = self._stereo_geometry()
        if geom is None or depth_m <= 0:
            return None
        fx, native_w, baseline = geom
        return fx * baseline / depth_m * (width_px / native_w)

    def _stereo_geometry(self) -> Optional[Tuple[float, float, float]]:
        """(fx px, image width px, baseline m) of the rectified head cameras from the robot's calibration; read once."""
        if self._stereo_geom_tried:
            return self._stereo_geom
        self._stereo_geom_tried = True
        try:
            from reachy2_sdk.media.camera import CameraView

            cams = self._cams if self._cams is not None else getattr(self.reachy, "cameras", None)
            cam = cams.teleop if cams is not None else None
            if cam is None:
                return None
            left = cam.get_parameters(CameraView.LEFT)
            right = cam.get_parameters(CameraView.RIGHT)
            if left is None or right is None:
                return None
            _, width, _, _, K_l, _, P_l = left
            P_r = right[6]
            fx = float(P_l[0, 0]) if P_l[0, 0] > 0 else float(K_l[0, 0])
            baseline = None
            if P_r[0, 0] > 0 and abs(P_r[0, 3]) > 1e-9:
                baseline = abs(float(P_r[0, 3] / P_r[0, 0]))  # rectified pair: P_right[0, 3] = -fx * B
            if baseline is None or not 0.02 <= baseline <= 0.3:
                T_l, T_r = cam.get_extrinsics(CameraView.LEFT), cam.get_extrinsics(CameraView.RIGHT)
                if T_l is not None and T_r is not None:
                    baseline = float(np.linalg.norm(np.asarray(T_l)[:3, 3] - np.asarray(T_r)[:3, 3]))
            if baseline is None or not 0.02 <= baseline <= 0.3 or fx <= 0 or width <= 0:
                log.warning("head camera calibration implausible (fx=%s, baseline=%s): HUD drawn without stereo shift", fx, baseline)
                return None
            self._stereo_geom = (fx, float(width), baseline)
            log.info("head cameras: fx=%.0f px at %d px wide, baseline %.1f mm", fx, width, baseline * 1000)
        except Exception as e:  # noqa: BLE001
            log.warning("could not read the head camera calibration (HUD drawn without stereo shift): %r", e)
        return self._stereo_geom

    def get_torso_frame(self) -> Optional[Tuple[np.ndarray, int]]:
        cams = self._cams
        cam = cams.depth if cams is not None else None  # the RGB stream of the torso RGB-D camera
        if cam is None:
            if not self._torso_warned:
                log.warning("torso (depth) camera not available on this robot")
                self._torso_warned = True
            return None
        return self._fetch_frame(cam)
