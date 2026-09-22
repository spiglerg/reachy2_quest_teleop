"""Quest controllers -> ``RobotAction`` with the guarded engage/disengage logic.

Operator interface (same physical layout as TAVIS so that the dataset-collection
buttons keep their meaning):

* **Y** (left): toggle hand tracking, with a *clutch*: the Quest->robot
  translation offset is re-aligned at every engage so that the midpoint of the
  two controllers lands on the midpoint of the robot's hands. What is gated is
  therefore the *shape* of the hand pair: after that alignment each hand must be
  within ``engage_threshold_m`` (default 5 cm) of the robot's hand, i.e. spacing,
  relative height and relative depth must match (each residual is half the
  mismatch of the left-minus-right vector). The overlay shows those two residuals
  in green/red plus how to move each controller; while red, Y does nothing. You
  can stop, rest your arms anywhere, and re-engage: the robot continues from
  where it is. On engage the orientation offset between each controller and the
  robot's wrist is captured, so the hands start exactly where they are and then
  follow the controllers' *changes* in orientation 1:1 (positions are absolute
  in the robot frame; only the operator-to-robot offset is re-aligned).
* **X short press**: while tracking -> stop (disengage + freeze in place).
  While not tracking -> apply the alignment now without engaging (optional; it
  makes the fake/sim markers and the saved calibration reflect where you stand).
* **X long press (>= 0.5 s)**: toggle head tracking (in ``auto`` camera mode
  this also switches the headset view between head and torso cameras).
* **Right grip**: start / stop recording an episode (TAVIS semantics).
* **A** (right): save the recorded episode.   **B** (right): discard it.
* **Left grip**: TAVIS "reset env"; no robot action here (hook available).
* **Triggers**: gripper opening (analog), always active while the grippers are on.
* **Thumbsticks** (only with ``base_enabled``): left stick drives the mobile
  base (forward/back, strafe), right stick x turns it. Off by default.

There is deliberately no "homing" motion: the robot starts wherever it is.

Automatic disengage (+freeze): headset data stale, a controller untracked for
too long, an implausible jump of a target (tracking glitch / headset
re-centering), or the robot not following the command. Unreachable targets
(IK failure) only hold the arm and show a warning: nothing is sent.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

from .calibration import DEFAULT_CALIB_PATH, Calibration
from .recording import EpisodeRecorder
from .robot_env import ArmCommand, Reachy2Env, RobotAction, StepResult
from .robot_interface import RobotSnapshot
from .safety import SafetyConfig
from .transforms import (
    make_pose,
    pos_is_valid,
    pose_R,
    pose_pos,
    quat_wxyz_is_valid,
    rotation_between_deg,
    rpy_extrinsic_deg_from_R,
    unity_pos_to_reachy,
    unity_quat_wxyz_to_R,
)

log = logging.getLogger(__name__)
SIDES = ("left", "right")
CTRL_KEY = {"left": "leftController", "right": "rightController"}

# BGR colours
GREEN = (60, 220, 60)
RED = (60, 60, 230)
YELLOW = (40, 220, 240)
ORANGE = (30, 150, 255)
GREY = (170, 170, 170)
WHITE = (240, 240, 240)
MAGENTA = (220, 60, 220)
CYAN = (240, 220, 40)


def _move_hint(delta_m: np.ndarray, min_cm: float = 1.5) -> str:
    """Human-readable displacement (cm) of a controller to reach the robot's hand, largest first."""
    parts = []
    for value, pos_name, neg_name in ((delta_m[0], "fwd", "back"), (delta_m[1], "left", "right"), (delta_m[2], "up", "down")):
        cm = float(value) * 100.0
        if abs(cm) >= min_cm:
            parts.append((abs(cm), f"{pos_name if cm > 0 else neg_name} {abs(cm):.0f}"))
    parts.sort(key=lambda p: -p[0])
    return "  ".join(p[1] for p in parts) if parts else "there"


class TeleopState(str, Enum):
    DISENGAGED = "DISENGAGED"
    ENGAGED = "ENGAGED"


@dataclass
class ControllerTarget:
    valid: bool = False
    pos: Optional[np.ndarray] = None  # torso frame, after scale+offset
    rot: Optional[R] = None  # torso frame
    trigger: float = 0.0
    dist_m: Optional[float] = None
    move_hint: Optional[str] = None  # e.g. "fwd 7  right 3  up 2": how to move the controller onto the robot's hand


@dataclass
class Status:
    state: TeleopState = TeleopState.DISENGAGED
    quest_ok: bool = False
    quest_age_s: float = float("inf")
    targets: Dict[str, ControllerTarget] = field(default_factory=lambda: {s: ControllerTarget() for s in SIDES})
    within: Dict[str, bool] = field(default_factory=lambda: {s: False for s in SIDES})
    arms_on: Dict[str, bool] = field(default_factory=lambda: {s: False for s in SIDES})
    head_tracking: bool = True
    display_camera: str = "head"
    message: str = ""
    message_color: Tuple[int, int, int] = WHITE
    message_until: float = 0.0
    last_disengage_reason: str = ""
    engaged_since: Optional[float] = None
    shift: Optional[np.ndarray] = None  # offset correction that would put the controllers' midpoint on the hands' midpoint
    report_notes: Dict[str, str] = field(default_factory=lambda: {s: "" for s in SIDES})
    recording: bool = False
    rec_frames: int = 0
    episodes_saved: int = 0
    saving: bool = False
    rec_text: str = ""
    base_cmd: Optional[np.ndarray] = None
    base_on: bool = False
    lidar: str = ""


class _Buttons:
    """Rising edges for Y, A, B, grips; short/long press for X."""

    GRIP_THRESHOLD = 0.5

    def __init__(self, x_long_s: float) -> None:
        self.prev: Optional[Dict[str, bool]] = None
        self.x_long_s = x_long_s
        self._x_start: Optional[float] = None
        self._x_long_fired = False

    def reset(self) -> None:
        self.prev = None
        self._x_start = None
        self._x_long_fired = False

    @staticmethod
    def _read(quest: dict) -> Dict[str, bool]:
        lc, rc = quest["leftController"], quest["rightController"]
        return {
            "X": bool(lc.get("X", False)),
            "Y": bool(lc.get("Y", False)),
            "A": bool(rc.get("A", False)),
            "B": bool(rc.get("B", False)),
            "LG": float(lc.get("grip", 0.0) or 0.0) > _Buttons.GRIP_THRESHOLD,
            "RG": float(rc.get("grip", 0.0) or 0.0) > _Buttons.GRIP_THRESHOLD,
        }

    def update(self, quest: dict, now: float) -> Dict[str, bool]:
        cur = self._read(quest)
        events = {k: False for k in ("Y", "A", "B", "LG", "RG", "X_short", "X_long")}
        if self.prev is None:
            self.prev = cur  # no edges on the first message (a button may already be held)
            return events
        for k in ("Y", "A", "B", "LG", "RG"):
            events[k] = cur[k] and not self.prev[k]
        if cur["X"] and not self.prev["X"]:
            self._x_start = now
            self._x_long_fired = False
        if cur["X"] and self._x_start is not None and not self._x_long_fired and now - self._x_start >= self.x_long_s:
            self._x_long_fired = True
            events["X_long"] = True
        if not cur["X"] and self.prev["X"]:
            if not self._x_long_fired and self._x_start is not None:
                events["X_short"] = True
            self._x_start = None
            self._x_long_fired = False
        self.prev = cur
        return events


class QuestTeleopController:
    def __init__(
        self,
        env: Reachy2Env,
        calibration: Calibration,
        safety: Optional[SafetyConfig] = None,
        head_tracking: bool = True,
        calib_path: str = DEFAULT_CALIB_PATH,
        recorder: Optional[EpisodeRecorder] = None,
        display_camera: str = "auto",
        base_enabled: bool = False,
        x_long_press_s: float = 0.5,
        overlay_size: Tuple[int, int] = (640, 480),
        overlay_inset: float = 0.18,
        hud_depth_m: float = 0.6,
        on_left_grip: Optional[Callable[[], None]] = None,
    ) -> None:
        if display_camera not in ("head", "torso", "auto"):
            raise ValueError("display_camera must be 'head', 'torso' or 'auto'")
        self.env = env
        self.calib = calibration
        self.calib_path = calib_path
        self.safety = safety or env.safety
        self.recorder = recorder
        self.display_camera_mode = display_camera
        self.base_enabled = base_enabled
        self.overlay_size = overlay_size
        self.overlay_inset = float(np.clip(overlay_inset, 0.0, 0.4))
        self.hud_depth_m = float(hud_depth_m)
        self._hud_shift: Optional[Tuple[int, int]] = None  # per-eye x offset of the HUD text (left, right)
        self.on_left_grip = on_left_grip

        self.state = TeleopState.DISENGAGED
        if display_camera == "torso" and head_tracking:
            # the operator does not see through the head cameras: the head must not follow the headset
            log.info("[teleop] head tracking forced OFF: the headset shows the torso camera")
            head_tracking = False
        self.status = Status(head_tracking=head_tracking)
        self._buttons = _Buttons(x_long_press_s)
        self._engage_ctrl_R: Dict[str, R] = {}
        self._engage_ee_R: Dict[str, R] = {}
        self._last_target: Dict[str, Optional[np.ndarray]] = {s: None for s in SIDES}
        self._last_raw: Dict[str, Optional[Tuple[np.ndarray, R]]] = {s: None for s in SIDES}
        self._last_valid_time: Dict[str, float] = {s: 0.0 for s in SIDES}
        self._lost_warned: Dict[str, bool] = {s: False for s in SIDES}
        self._last_step_time: Optional[float] = None
        self._pending: List[str] = []  # requests from other threads (terminal), consumed in compute_action
        self._pending_lock = threading.Lock()
        self.events_log: List[Tuple[float, str]] = []
        self._update_display_camera()

    # ------------------------------------------------------------------ requests from outside the loop (thread-safe)
    def request(self, command: str) -> None:
        """command in {'stop', 'align', 'head', 'base'}; executed at the next control step."""
        with self._pending_lock:
            self._pending.append(command)

    # ------------------------------------------------------------------ helpers
    def _say(self, text: str, color=WHITE, seconds: float = 2.5) -> None:
        self.status.message = text
        self.status.message_color = color
        self.status.message_until = time.monotonic() + seconds
        self.events_log.append((time.monotonic(), text))
        log.info("[teleop] %s", text)

    def _update_display_camera(self) -> None:
        mode = self.display_camera_mode
        if mode == "auto":
            self.status.display_camera = "head" if self.status.head_tracking else "torso"
        else:
            self.status.display_camera = mode

    def _disengage(self, action: RobotAction, reason: str) -> None:
        was = self.state
        self.state = TeleopState.DISENGAGED
        self.status.last_disengage_reason = reason
        self.status.engaged_since = None
        for s in SIDES:
            self._last_target[s] = None
            self._last_raw[s] = None
        if was == TeleopState.ENGAGED:
            action.freeze = tuple(SIDES)
            action.left = None
            action.right = None
            self._say(f"STOPPED: {reason}", RED, 4.0)
        else:
            self._say(reason, YELLOW, 2.0)

    def _map_controller(self, ctrl: dict) -> ControllerTarget:
        t = ControllerTarget()
        pos = ctrl.get("pos_xyz")
        quat = ctrl.get("quat_wxyz")
        try:
            t.trigger = float(np.clip(float(ctrl.get("trigger", 0.0)), 0.0, 1.0))
        except (TypeError, ValueError):
            t.trigger = 0.0
        if pos is None or quat is None or not pos_is_valid(pos) or not quat_wxyz_is_valid(quat):
            return t
        t.valid = True
        t.pos = self.calib.scale * unity_pos_to_reachy(pos) + self.calib.offset_np()
        t.rot = unity_quat_wxyz_to_R(quat)
        return t

    # ------------------------------------------------------------------ main entry point
    def compute_action(
        self,
        quest: Optional[dict],
        quest_age_s: float,
        snap: RobotSnapshot,
        last: Optional[StepResult] = None,
    ) -> RobotAction:
        now = time.monotonic()
        step_dt = max(now - self._last_step_time, 1.0 / self.env.control_rate_hz) if self._last_step_time is not None else 1.0 / self.env.control_rate_hz
        self._last_step_time = now
        act = RobotAction()
        st = self.status
        sf = self.safety
        st.arms_on = {"left": snap.left.is_on, "right": snap.right.is_on}
        st.base_on = bool(snap.base.present and snap.base.is_on)
        st.lidar = snap.base.lidar
        st.quest_age_s = quest_age_s
        st.quest_ok = quest is not None and quest_age_s <= sf.quest_stale_timeout_s
        if self.recorder is not None:
            st.recording = self.recorder.recording
            st.rec_frames = self.recorder.buffered_frames
            st.episodes_saved = self.recorder.episodes_saved
            st.saving = self.recorder.saving
            saved = self.recorder.pop_save_result()
            if saved is not None:
                ok, text = saved
                self._say(text, GREEN if ok else RED, 4.0)

        # requests from the terminal
        with self._pending_lock:
            pending, self._pending = self._pending, []
        for cmd in pending:
            if cmd == "stop":
                if self.state != TeleopState.DISENGAGED:
                    self._disengage(act, "stop requested from terminal")
                else:
                    self._say("already stopped", GREY, 1.0)
            elif cmd == "head":
                self._toggle_head()
            elif cmd == "base":
                self.base_enabled = not self.base_enabled
                self._say(f"base control {'ON' if self.base_enabled else 'OFF'}", CYAN)
            elif cmd == "align":
                if st.quest_ok:
                    self._align(snap, {s: self._map_controller(quest[CTRL_KEY[s]]) for s in SIDES})
                else:
                    self._say("cannot align: no headset data", RED)

        if not st.quest_ok:
            if self.state == TeleopState.ENGAGED:
                self._disengage(act, "headset data lost")
            self._buttons.reset()
            for s in SIDES:
                st.targets[s] = ControllerTarget()
                st.within[s] = False
            st.state = self.state
            return act

        # map controllers; residuals are *shape* residuals: after the common offset that puts the controllers'
        # midpoint on the hands' midpoint (applied at engage), how far is each controller from its hand
        targets = {s: self._map_controller(quest[CTRL_KEY[s]]) for s in SIDES}
        ee_pos = {s: pose_pos(snap.left.ee_pose if s == "left" else snap.right.ee_pose) for s in SIDES}
        both_valid = targets["left"].valid and targets["right"].valid
        st.shift = np.mean([ee_pos[s] - targets[s].pos for s in SIDES], axis=0) if both_valid else None
        for s in SIDES:
            t = targets[s]
            if t.valid:
                self._last_valid_time[s] = now
                if self.state == TeleopState.ENGAGED or not both_valid:
                    delta = ee_pos[s] - t.pos  # absolute (current offset)
                else:
                    delta = ee_pos[s] - t.pos - st.shift  # shape residual
                t.dist_m = float(np.linalg.norm(delta))
                t.move_hint = _move_hint(delta)
            st.targets[s] = t
            st.within[s] = bool(both_valid and t.dist_m <= sf.engage_threshold_m)

        # react to the previous step's reports while engaged
        if self.state == TeleopState.ENGAGED and last is not None:
            for s in SIDES:
                rep = last.arm(s)
                st.report_notes[s] = rep.message
                if rep.deviation_exceeded:
                    self._disengage(act, f"{s} arm not following ({rep.deviation_m*100:.0f} cm)")
                    break
                if rep.consecutive_failures >= sf.max_ik_failures and time.monotonic() >= st.message_until:
                    # nothing is sent while IK fails, so this is a hold, not a hazard: warn, stay engaged
                    self._say(f"{s} hand target OUT OF REACH - move it back", YELLOW, 1.0)
                elif rep.at_boundary and time.monotonic() >= st.message_until:
                    self._say(f"{s} hand at the reach limit ({rep.boundary_gap_m*100:.0f} cm short)", YELLOW, 0.7)

        # buttons
        ev = self._buttons.update(quest, now)
        if ev["Y"]:
            if self.state == TeleopState.ENGAGED:
                self._disengage(act, "Y pressed")
            else:
                self._try_engage(snap, targets)
        if ev["X_short"]:
            if self.state == TeleopState.ENGAGED:
                self._disengage(act, "X pressed")
            else:
                self._align(snap, targets)
        if ev["X_long"]:
            self._toggle_head()
        # dataset-collection buttons (TAVIS semantics)
        if ev["RG"]:
            self._toggle_recording()
        if ev["A"]:
            self._save_episode(act)
        if ev["B"]:
            self._discard_episode()
        if ev["LG"]:
            if self.on_left_grip is not None:
                self.on_left_grip()
            else:
                self._say("left grip: no action on the real robot", GREY, 1.5)

        # arm commands
        if self.state == TeleopState.ENGAGED:
            for s in SIDES:
                t = targets[s]
                ee = snap.left.ee_pose if s == "left" else snap.right.ee_pose
                if t.valid:
                    self._lost_warned[s] = False
                    raw_prev = self._last_raw[s]
                    if raw_prev is not None:
                        jump = float(np.linalg.norm(t.pos - raw_prev[0]))
                        rjump = rotation_between_deg(raw_prev[1], t.rot)
                        # speed-based over the real elapsed time (a loop hiccup must not look like a glitch), plus a cap
                        if jump > min(sf.max_target_speed_mps * step_dt, sf.max_target_jump_m) or rjump > sf.max_target_rot_speed_dps * step_dt:
                            self._disengage(act, f"{s} controller jumped {jump*100:.0f} cm / {rjump:.0f} deg in {step_dt*1000:.0f} ms")
                            break
                    self._last_raw[s] = (t.pos.copy(), t.rot)
                    rot_target = (t.rot * self._engage_ctrl_R[s].inv()) * self._engage_ee_R[s]
                    pose = make_pose(rot_target, t.pos)
                    self._last_target[s] = pose
                else:
                    if now - self._last_valid_time[s] > sf.controller_lost_hold_s:
                        self._disengage(act, f"{s} controller not tracked for {sf.controller_lost_hold_s:.1f} s")
                        break
                    if not self._lost_warned[s]:
                        self._lost_warned[s] = True
                        self._say(f"{s} controller not tracked - holding (bring it back into view)", YELLOW, sf.controller_lost_hold_s)
                    pose = self._last_target[s] if self._last_target[s] is not None else ee
                if s == "left":
                    act.left = ArmCommand(pose)
                else:
                    act.right = ArmCommand(pose)
            if self.state != TeleopState.ENGAGED:  # a break above disengaged us: freeze wins
                act.left = None
                act.right = None

        # head
        if st.head_tracking:
            head = quest.get("head", {})
            hq = head.get("quat_wxyz")
            if hq is not None and quat_wxyz_is_valid(hq):
                act.neck_rpy_deg = rpy_extrinsic_deg_from_R(unity_quat_wxyz_to_R(hq))

        # grippers (analog trigger: 0 = open, 1 = closed)
        act.left_gripper_pct = 100.0 * (1.0 - targets["left"].trigger)
        act.right_gripper_pct = 100.0 * (1.0 - targets["right"].trigger)

        # mobile base from the thumbsticks (off by default)
        st.base_cmd = None
        if self.base_enabled:
            act.base_speed = self._sticks_to_base_speed(quest)
            st.base_cmd = act.base_speed

        st.state = self.state
        return act

    def _sticks_to_base_speed(self, quest: dict) -> np.ndarray:
        """Left stick: forward/back (y) and strafe (x); right stick x: turn. Deadzone + rescale."""
        sf = self.safety

        def axis(v: float) -> float:
            v = float(np.clip(v, -1.0, 1.0))
            if abs(v) < sf.stick_deadzone:
                return 0.0
            return float(np.sign(v) * (abs(v) - sf.stick_deadzone) / (1.0 - sf.stick_deadzone))

        ls = quest["leftController"].get("thumbstick") or [0.0, 0.0]
        rs = quest["rightController"].get("thumbstick") or [0.0, 0.0]
        vx = axis(ls[1]) * sf.base_max_lin_mps  # stick up = forward
        vy = -axis(ls[0]) * sf.base_max_lin_mps  # stick right = move right = -y
        vtheta = -axis(rs[0]) * sf.base_max_rot_dps  # stick right = turn right (clockwise) = negative yaw rate
        # floors: the wheels do not turn below a minimum speed in open-loop control; keep the direction, raise the magnitude
        lin = float(np.hypot(vx, vy))
        if 0.0 < lin < sf.base_min_lin_mps:
            vx, vy = vx * sf.base_min_lin_mps / lin, vy * sf.base_min_lin_mps / lin
        if 0.0 < abs(vtheta) < sf.base_min_rot_dps:
            vtheta = float(np.sign(vtheta) * sf.base_min_rot_dps)
        return np.array([vx, vy, vtheta], dtype=np.float64)

    # ------------------------------------------------------------------ operator actions
    def _toggle_head(self) -> None:
        if self.display_camera_mode == "torso":
            self._say("head tracking stays OFF while the headset shows the torso camera (--display-camera torso)", YELLOW)
            return
        self.status.head_tracking = not self.status.head_tracking
        self._update_display_camera()
        self._say(f"head tracking {'ON' if self.status.head_tracking else 'OFF'} (view: {self.status.display_camera} cam)", CYAN)

    def _try_engage(self, snap: RobotSnapshot, targets: Dict[str, ControllerTarget]) -> None:
        sf = self.safety
        st = self.status
        if not (targets["left"].valid and targets["right"].valid):
            self._say("cannot engage: a controller is not tracked", RED)
            return
        if not (snap.left.is_on and snap.right.is_on):
            self._say("cannot engage: arms are OFF (use --turn-on or the dashboard)", RED)
            return
        if not (st.within["left"] and st.within["right"]):
            d = {s: targets[s].dist_m * 100 for s in SIDES}
            self._say(f"SHAPE MISMATCH: L {d['left']:.0f} cm  R {d['right']:.0f} cm  (need <= {sf.engage_threshold_m*100:.0f})", RED, 2.0)
            return
        # clutch: re-align the operator frame so that the controllers' midpoint is the hands' midpoint
        shift = st.shift if st.shift is not None else np.zeros(3)
        self._apply_shift(shift)
        for s in SIDES:
            ee = snap.left.ee_pose if s == "left" else snap.right.ee_pose
            targets[s].pos = targets[s].pos + shift  # same controllers, new offset
            self._engage_ctrl_R[s] = targets[s].rot
            self._engage_ee_R[s] = pose_R(ee)
            self._last_target[s] = ee.copy()
            self._last_raw[s] = (targets[s].pos.copy(), targets[s].rot)
            self.env.reset_arm_stream(s)
        self.state = TeleopState.ENGAGED
        st.engaged_since = time.monotonic()
        self._say(
            "ENGAGED" + (f" (frame shifted {np.linalg.norm(shift)*100:.0f} cm)" if np.linalg.norm(shift) > 0.005 else "") + (" (dry run: nothing is sent)" if self.env.dry_run else ""),
            GREEN,
        )

    def _apply_shift(self, shift: np.ndarray) -> None:
        if np.linalg.norm(shift) < 1e-6:
            return
        self.calib.offset = (self.calib.offset_np() + np.asarray(shift, dtype=np.float64)).tolist()
        self.calib.source = f"aligned {time.strftime('%Y-%m-%d %H:%M:%S')}"
        try:
            self.calib.save(self.calib_path)
        except OSError as e:
            log.warning("could not save calibration: %s", e)

    def _align(self, snap: RobotSnapshot, targets: Dict[str, ControllerTarget]) -> None:
        if self.state != TeleopState.DISENGAGED:
            self._say("align only while disengaged", ORANGE)
            return
        if not (targets["left"].valid and targets["right"].valid):
            self._say("cannot align: a controller is not tracked", RED)
            return
        residuals = []
        for s in SIDES:
            ee = snap.left.ee_pose if s == "left" else snap.right.ee_pose
            residuals.append(pose_pos(ee) - targets[s].pos)
        shift = np.mean(residuals, axis=0)
        self._apply_shift(shift)
        spread = np.linalg.norm(residuals[0] - residuals[1]) * 100
        self._say(f"ALIGNED (offset moved {np.linalg.norm(shift)*100:.0f} cm; hand-pair shape mismatch {spread:.0f} cm)", GREEN, 3.0)

    # ------------------------------------------------------------------ recording (TAVIS button semantics)
    def _toggle_recording(self) -> None:
        rec = self.recorder
        if rec is None:
            self._say("recording disabled (--no-record)", GREY, 1.5)
            return
        if rec.recording:
            rec.stop_episode()
            self.status.rec_text = "stopped: 'A' save, 'B' discard, right grip: new"
            self._say(self.status.rec_text, YELLOW, 3.0)
        elif rec.saving:
            self._say("still saving the previous episode - wait", YELLOW, 1.5)
        else:
            rec.start_episode()  # drops any unsaved buffer, like TAVIS
            self.status.rec_text = "recording..."
            self._say("recording...", RED, 1.5)

    def _save_episode(self, act: RobotAction) -> None:  # noqa: ARG002
        rec = self.recorder
        if rec is None:
            return
        if rec.saving:
            self._say("already saving", YELLOW, 1.5)
            return
        n = rec.buffered_frames
        if n == 0:
            self._say("nothing to save", GREY, 1.5)
            return
        # tracking continues: the save runs in a low-priority background thread (see LeRobotRecorder.save_episode)
        rec.save_episode()  # the SAVED / SAVE FAILED message arrives via pop_save_result()
        self.status.rec_text = ""
        self._say(f"SAVING episode {rec.episodes_saved} ({n} frames) in the background ...", YELLOW, 3.0)

    def _discard_episode(self) -> None:
        rec = self.recorder
        if rec is None:
            return
        if rec.saving:
            self._say("cannot discard while saving", YELLOW, 1.5)
            return
        had = rec.buffered_frames
        rec.discard_episode()
        self.status.rec_text = ""
        self._say(f"DISCARDED ({had} frames)", ORANGE, 2.0)

    # ------------------------------------------------------------------ overlay for the headset
    def render_overlay(self, frames, snap: Optional[RobotSnapshot] = None, extra_lines: Optional[List[str]] = None):
        """``frames``: (left, right) for stereo, (img, None) for mono, or None. Returns [left, right] or one image."""
        W, H = self.overlay_size
        if frames is None or frames[0] is None:
            imgs = [np.zeros((H, W, 3), dtype=np.uint8) for _ in range(2)]
            cv2.putText(imgs[0], "no camera frames", (W // 2 - 110, H // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, GREY, 2)
            imgs[1] = imgs[0].copy()
            eyes = ["left", "right"]
        else:
            left, right = frames[0], frames[1]
            imgs = [cv2.resize(left, (W, H), interpolation=cv2.INTER_AREA) if left.shape[1::-1] != (W, H) else left.copy()]
            if right is not None:
                imgs.append(cv2.resize(right, (W, H), interpolation=cv2.INTER_AREA) if right.shape[1::-1] != (W, H) else right.copy())
                eyes = ["left", "right"]
            else:
                eyes = [self.status.display_camera if self.status.display_camera == "torso" else "left"]

        st = self.status
        now = time.monotonic()
        robot = self.env.robot
        shifts = self._hud_shifts() if len(imgs) == 2 else (0,)
        for img, eye, dx in zip(imgs, eyes, shifts):
            # 3D markers when the robot can project torso-frame points into this view (the fake can)
            if hasattr(robot, "project_points") and snap is not None:
                for s in SIDES:
                    ee = snap.left.ee_pose if s == "left" else snap.right.ee_pose
                    uv = robot.project_points(pose_pos(ee), eye)[0]
                    if not np.any(np.isnan(uv)):
                        cv2.circle(img, (int(uv[0]), int(uv[1])), 10, WHITE, 1, cv2.LINE_AA)
                    t = st.targets[s]
                    if t.valid:
                        uv = robot.project_points(t.pos, eye)[0]
                        if not np.any(np.isnan(uv)):
                            u, v = int(uv[0]), int(uv[1])
                            c = GREEN if st.within[s] else RED
                            cv2.line(img, (u - 9, v - 9), (u + 9, v + 9), c, 2, cv2.LINE_AA)
                            cv2.line(img, (u - 9, v + 9), (u + 9, v - 9), c, 2, cv2.LINE_AA)
            self._draw_text(img, now, extra_lines, dx)
        return imgs if len(imgs) == 2 else imgs[0]

    def _hud_shifts(self) -> Tuple[int, int]:
        """Horizontal offsets (left eye, right eye) that make the HUD text appear ``hud_depth_m`` away.

        Text drawn at the same pixel in both eyes has zero disparity, i.e. it sits at infinity, while the robot's hands
        and the table have the disparity of their distance; the eyes cannot fuse both at once, so the text doubles.
        Shifting the text by half the disparity of ``hud_depth_m`` in each eye puts it in the workspace.
        """
        if self._hud_shift is None:
            d = self.env.robot.stereo_disparity_px(self.hud_depth_m, self.overlay_size[0]) if self.hud_depth_m > 0 else None
            if d is None:
                if self.hud_depth_m > 0:
                    log.info("HUD: stereo geometry unknown, text drawn without stereo shift")
                self._hud_shift = (0, 0)
            else:
                half = int(round(d / 2))
                self._hud_shift = (half, -half)
                log.info("HUD text drawn at %.2f m (stereo shift %d px per eye at %d px wide)", self.hud_depth_m, half, self.overlay_size[0])
        return self._hud_shift

    def _draw_text(self, img: np.ndarray, now: float, extra_lines: Optional[List[str]], dx: int = 0) -> None:
        """HUD inside a central safe area (the headset shows the frame edge to edge, and its edges are hard to read),
        shifted horizontally by ``dx`` so that the two eyes see it at a depth (see :meth:`_hud_shifts`)."""
        st = self.status
        H, W = img.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        x0, y0 = int(W * self.overlay_inset), int(H * self.overlay_inset)
        x1, y1 = W - x0, H - y0

        def put(text, y, color, scale=0.5, thick=1, align="center"):
            (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
            xx = {"center": (W - tw) // 2, "left": x0, "right": x1 - tw}[align] + dx
            cv2.putText(img, text, (xx, y), font, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
            cv2.putText(img, text, (xx, y), font, scale, color, thick, cv2.LINE_AA)
            return th

        y = y0 + 22
        if not st.quest_ok:
            put("NO HEADSET DATA", y, RED, 0.62, 2)
        elif st.state == TeleopState.ENGAGED:
            put("TRACKING - Y or X to stop", y, GREEN, 0.62, 2)
        else:
            put("NOT TRACKING - match hand shape, press Y", y, YELLOW, 0.62, 2)
        if self.env.dry_run:
            put("DRY RUN", y, MAGENTA, 0.5, 1, align="right")

        # distances, centered on one line
        y += 30
        parts = []
        for s_, label in (("left", "L"), ("right", "R")):
            t = st.targets[s_]
            if not t.valid:
                parts.append((f"{label}: --", GREY))
            else:
                parts.append((f"{label}: {t.dist_m*100:4.1f} cm", GREEN if st.within[s_] else RED))
        widths = [cv2.getTextSize(txt, font, 0.55, 2)[0][0] for txt, _ in parts]
        gap = 28
        x = (W - (sum(widths) + gap)) // 2 + dx
        for (txt, color), tw in zip(parts, widths):
            cv2.putText(img, txt, (x, y), font, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, txt, (x, y), font, 0.55, color, 2, cv2.LINE_AA)
            x += tw + gap

        # how to move each controller to reach the robot's hand (robot frame = operator facing forward)
        if st.state != TeleopState.ENGAGED and st.quest_ok:
            hints = []
            for s_, label in (("left", "L"), ("right", "R")):
                t = st.targets[s_]
                if t.valid and not st.within[s_] and t.move_hint is not None:
                    hints.append(f"{label}: {t.move_hint}")
            if hints:
                y += 20
                put("   ".join(hints), y, WHITE, 0.45, 1)

        # status line
        y += 22
        arms_txt = "arms ON" if st.arms_on["left"] and st.arms_on["right"] else "arms OFF"
        base_txt = ""
        if self.base_enabled:
            v = st.base_cmd
            moving = v is not None and np.any(np.abs(v) > 1e-6)
            base_txt = f"   base {'MOVING' if moving else ('on' if st.base_on else 'OFF')}"
            lidar_short = {"NO_OBJECT_DETECTED": "clear", "OBJECT_DETECTED_SLOWDOWN": "SLOW", "OBJECT_DETECTED_STOP": "BLOCKED", "DETECTION_ERROR": "ERR"}.get(st.lidar)
            if lidar_short:
                base_txt += f" lidar {lidar_short}"
        rec_txt = ""
        if self.recorder is not None:
            if st.saving:
                rec_txt = f"   ep {st.episodes_saved}   SAVING..."
            else:
                rec_txt = f"   REC {st.rec_frames}" if st.recording else f"   ep {st.episodes_saved}" + (f" buf {st.rec_frames}" if st.rec_frames else "")
        put(f"{arms_txt}   head {'ON' if st.head_tracking else 'OFF'}   view {st.display_camera}   scale {self.calib.scale:.2f}{base_txt}{rec_txt}", y, GREY, 0.42, 1)
        if self.recorder is not None and st.recording:
            cv2.circle(img, (x1 - 10 + dx, y - 6), 6, RED, -1, cv2.LINE_AA)

        # transient message, just below the centre
        if now < st.message_until and st.message:
            put(st.message, H // 2 + 40, st.message_color, 0.55, 2)

        # hints and debug lines at the bottom of the safe area
        yb = y1 - 6
        if st.quest_ok:
            put("Y track/stop (clutch)  X stop|align  hold X head  Rgrip rec  A save  B discard", yb, GREY, 0.4, 1)
            yb -= 18
        if extra_lines:
            for line in reversed(extra_lines):
                put(line, yb, GREY, 0.4, 1)
                yb -= 16
