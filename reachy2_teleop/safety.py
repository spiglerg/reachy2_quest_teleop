"""Safety limits applied by :class:`reachy2_teleop.robot_env.Reachy2Env` and the controller.

Everything here is conservative on purpose; loosen via CLI flags once the
mapping has been validated on the real robot in ``--dry-run`` first.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class SafetyConfig:
    # --- engagement gate (controller) -------------------------------------------------
    engage_threshold_m: float = 0.05
    """Both controllers must be within this distance of the robot's hands for Y to engage."""

    # --- command shaping (env) ----------------------------------------------------------
    max_ee_speed_mps: float = 0.4
    """Commanded end-effector position never moves faster than this (slew limiter)."""
    max_ee_rot_speed_dps: float = 120.0
    """Commanded end-effector orientation never rotates faster than this."""
    workspace_min: Tuple[float, float, float] = (0.05, -0.75, -0.80)
    workspace_max: Tuple[float, float, float] = (0.75, 0.75, 0.45)
    """Axis-aligned box (torso frame, metres) that commanded positions are clamped to."""
    arm_crossing_margin_m: float = 0.10
    """Left hand may not go further right than +margin... i.e. y_left >= -margin, y_right <= +margin."""

    # --- guards that disengage (env reports, controller acts) --------------------------
    max_deviation_m: float = 0.15
    """Leash: the commanded hand pose never leads the measured hand by more than this. Targets further away
    (or through an unreachable zone) make the command wait at the leash instead of running away."""
    stall_error_m: float = 0.05
    stall_timeout_s: float = 1.5
    stall_min_progress_m: float = 0.01
    """'Robot not following': the last *sent* pose stays more than stall_error_m from the measured hand for
    stall_timeout_s while the hand moves less than stall_min_progress_m (blocked, off, far too slow) -> stop."""
    max_joint_step_deg: float = 8.0
    """Joint-space slew: the commanded joints move at most this much per step towards the IK solution
    (240 deg/s at 30 Hz). Larger IK moves happen near singularities, e.g. hanging arms: the hand barely
    moves while the arm must re-orient. While slewing, the Cartesian command does not advance."""
    max_joint_jump_deg: float = 45.0
    """An IK solution further than this (per joint) from the previous command is a branch flip: rejected (hold)."""
    max_ik_failures: int = 15
    """Consecutive IK failures/rejections before the headset shows an 'out of reach' warning (the arm just holds)."""

    # --- operator input sanity (controller) --------------------------------------------
    max_target_speed_mps: float = 4.0
    max_target_rot_speed_dps: float = 900.0
    """A controller target moving faster than a human hand possibly can (over the actual time between two
    processed headset samples) is a tracking glitch or a headset re-centering -> stop."""
    max_target_jump_m: float = 0.5
    """Absolute cap on the per-step target displacement, whatever the elapsed time."""
    quest_stale_timeout_s: float = 0.5
    """No pose from the headset for this long -> disengage and freeze."""
    controller_lost_hold_s: float = 1.5
    """Untracked controller (out of the headset's view): hold the last target this long (with a warning),
    then disengage. Holding is safe: nothing moves."""

    # --- head ------------------------------------------------------------------------------
    neck_roll_limit_deg: float = 25.0
    neck_pitch_limits_deg: Tuple[float, float] = (-35.0, 35.0)
    neck_yaw_limit_deg: float = 60.0
    max_neck_speed_dps: float = 120.0

    # --- mobile base (only used with --base) ------------------------------------------------
    base_max_lin_mps: float = 0.5
    base_max_rot_dps: float = 45.0
    base_min_lin_mps: float = 0.4
    base_min_rot_dps: float = 0.0
    """Floors: any stick deflection beyond the deadzone commands at least this speed. Measured on the real robot:
    in open-loop wheel control 0.3 m/s gives a brief kick and no motion, 0.5 m/s drives; 0 = no floor."""
    stick_deadzone: float = 0.15

    # --- gripper ---------------------------------------------------------------------------
    gripper_min_change_pct: float = 1.5
    """Only resend the gripper opening when it changed by more than this (throttles RPCs)."""

    def clamp_position(self, p: np.ndarray, side: str) -> Tuple[np.ndarray, bool]:
        """Clamp a torso-frame position to the workspace box (and the arm-crossing rule)."""
        lo = np.asarray(self.workspace_min, dtype=np.float64).copy()
        hi = np.asarray(self.workspace_max, dtype=np.float64).copy()
        if side == "left":
            lo[1] = max(lo[1], -self.arm_crossing_margin_m)
        elif side == "right":
            hi[1] = min(hi[1], self.arm_crossing_margin_m)
        q = np.clip(np.asarray(p, dtype=np.float64), lo, hi)
        return q, bool(np.any(np.abs(q - p) > 1e-9))

    def clamp_base_speed(self, v: np.ndarray) -> np.ndarray:
        """(vx, vy) m/s and vtheta deg/s clamped to the configured maxima."""
        v = np.asarray(v, dtype=np.float64)
        lin = np.linalg.norm(v[:2])
        out = v.copy()
        if lin > self.base_max_lin_mps and lin > 0:
            out[:2] = v[:2] * (self.base_max_lin_mps / lin)
        out[2] = float(np.clip(v[2], -self.base_max_rot_dps, self.base_max_rot_dps))
        return out

    def clamp_neck(self, rpy_deg: np.ndarray) -> np.ndarray:
        r, p, y = [float(v) for v in rpy_deg]
        return np.array(
            [
                np.clip(r, -self.neck_roll_limit_deg, self.neck_roll_limit_deg),
                np.clip(p, self.neck_pitch_limits_deg[0], self.neck_pitch_limits_deg[1]),
                np.clip(y, -self.neck_yaw_limit_deg, self.neck_yaw_limit_deg),
            ]
        )
