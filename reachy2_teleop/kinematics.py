"""Local arm kinematics for Reachy 2, built on Pollen's ``reachy2_symbolic_ik``.

Used by the in-process fake and, by default, for the real robot too (after a
connect-time validation against the robot's own FK service).

Forward kinematics composes the chain that ``SymbolicIK.get_joints`` inverts
(shoulder mounting offset, +90 deg about y so the arm hangs along the shoulder
frame's +x, then the seven joints, then the tip frame with -z along the
fingers). Geometry can come from the symbolic-IK defaults or from a Reachy 2 URDF.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
from scipy.spatial.transform import Rotation as R

from .robot_interface import IKError
from .transforms import rotation_between_deg, wrap_deg

try:  # Pollen's analytic IK; not on PyPI (pip install git+https://github.com/pollen-robotics/reachy2_symbolic_ik)
    from reachy2_symbolic_ik.symbolic_ik import SymbolicIK
    from reachy2_symbolic_ik.utils import get_euler_from_homogeneous_matrix, get_ik_parameters_from_urdf, is_elbow_ok

    HAVE_SYMBOLIC_IK = True
except Exception:  # noqa: BLE001
    HAVE_SYMBOLIC_IK = False

try:  # the higher-level solver the robot's core runs (continuity, multiturn safety); ~1 ms per solve
    from reachy2_symbolic_ik.control_ik import ControlIK

    HAVE_CONTROL_IK = True
except Exception:  # noqa: BLE001
    HAVE_CONTROL_IK = False

# SDK's standard postures (degrees): [shoulder_pitch, shoulder_roll, elbow_yaw, elbow_pitch, wrist_roll, wrist_pitch, wrist_yaw]
POSTURES = {
    "default": {"right": [0, 10, -10, 0, 0, 0, 0], "left": [0, -10, 10, 0, 0, 0, 0]},
    "elbow_90": {"right": [0, 10, -10, -90, 0, 0, 0], "left": [0, -10, 10, -90, 0, 0, 0]},
}


@dataclass
class ArmGeometry:
    shoulder_pos: np.ndarray  # torso frame (m)
    shoulder_rpy_deg: np.ndarray  # mounting offset, symbolic-IK convention
    upper_arm: float
    forearm: float
    tip: np.ndarray  # tip position in the wrist frame (symbolic-IK convention; default (0, 0, 0.10))


DEFAULT_GEOMETRY = {
    "right": ArmGeometry(np.array([0.0, -0.2, 0.0]), np.array([-15.0, 0.0, 10.0]), 0.28, 0.28, np.array([0.0, 0.0, 0.10])),
    "left": ArmGeometry(np.array([0.0, 0.2, 0.0]), np.array([15.0, 0.0, -10.0]), 0.28, 0.28, np.array([0.0, 0.0, 0.10])),
}


def _T(rot: Optional[np.ndarray] = None, trans: Optional[Sequence[float]] = None) -> np.ndarray:
    T = np.eye(4)
    if rot is not None:
        T[:3, :3] = rot
    if trans is not None:
        T[:3, 3] = trans
    return T


def _rx(a: float) -> np.ndarray:
    return R.from_euler("x", a).as_matrix()


def _ry(a: float) -> np.ndarray:
    return R.from_euler("y", a).as_matrix()


def _rz(a: float) -> np.ndarray:
    return R.from_euler("z", a).as_matrix()


def geometry_from_urdf(urdf_path: str) -> Dict[str, ArmGeometry]:
    """Read the arm geometry the symbolic IK uses from a Reachy 2 URDF."""
    if not HAVE_SYMBOLIC_IK:
        raise ImportError("reachy2_symbolic_ik is required to parse the URDF")
    with open(urdf_path, "r", encoding="utf-8") as f:
        params = get_ik_parameters_from_urdf(f.read(), ["r", "l"])
    out = {}
    for side, p in (("right", "r"), ("left", "l")):
        out[side] = ArmGeometry(
            shoulder_pos=np.asarray(params[f"{p}_shoulder_position"], dtype=np.float64),
            shoulder_rpy_deg=np.asarray(params[f"{p}_shoulder_orientation"], dtype=np.float64),
            upper_arm=float(params[f"{p}_upper_arm_size"]),
            forearm=float(params[f"{p}_forearm_size"]),
            tip=np.asarray(params[f"{p}_tip_position"], dtype=np.float64),
        )
    return out


class _QuietLogger:
    """ROS-style logger shim for ControlIK (it calls .info(msg, throttle_duration_sec=...)); routes to debug."""

    def _log(self, msg: str, *args, **kwargs) -> None:
        logging.getLogger(__name__).debug("ControlIK: %s", msg)

    info = warning = error = debug = _log


def geometry_to_urdf(geometry: Dict[str, ArmGeometry]) -> str:
    """Minimal URDF carrying exactly the joints ``get_ik_parameters_from_urdf`` reads (to feed ControlIK)."""
    parts = ['<robot name="reachy2_arms_only">']
    for side, p in (("right", "r"), ("left", "l")):
        g = geometry[side]
        rpy = np.radians(g.shoulder_rpy_deg).copy()
        rpy[0] += np.pi / 2 if side == "right" else -np.pi / 2  # inverse of the parser's convention
        parts.append(
            f'<joint name="{p}_shoulder_base_joint" type="fixed"><origin xyz="{g.shoulder_pos[0]} {g.shoulder_pos[1]} {g.shoulder_pos[2]}" '
            f'rpy="{rpy[0]} {rpy[1]} {rpy[2]}"/></joint>'
        )
        parts.append(f'<joint name="{p}_elbow_base_joint" type="fixed"><origin xyz="0 0 {g.upper_arm}" rpy="0 0 0"/></joint>')
        parts.append(f'<joint name="{p}_wrist_base_joint" type="fixed"><origin xyz="0 0 {g.forearm}" rpy="0 0 0"/></joint>')
        parts.append(f'<joint name="{p}_tip_joint" type="fixed"><origin xyz="{g.tip[0]} {g.tip[1]} {g.tip[2]}" rpy="0 0 0"/></joint>')
    parts.append("</robot>")
    return "\n".join(parts)


class ArmKinematics:
    """FK + analytic IK for both arms with a given geometry.

    IK uses Pollen's ``ControlIK`` in continuous mode when available (the robot's own solver: elbow-angle
    continuity, wrist multiturn safety, ~1 ms) and falls back to a direct search over ``SymbolicIK``
    solutions. Every solution is verified by FK before being returned.
    """

    def __init__(self, geometry: Optional[Dict[str, ArmGeometry]] = None, ik_search_points: int = 16, use_control_ik: bool = True) -> None:
        self.geometry = geometry or DEFAULT_GEOMETRY
        self.ik_search_points = ik_search_points
        self._last_theta: Dict[str, float] = {}
        self._solvers: Dict[str, "SymbolicIK"] = {}
        self._control_ik = None
        self.d_theta_max = 0.02  # rad of elbow-circle angle per call: Pollen's own streaming value (gentle elbow homing)
        self.last_projected: Dict[str, bool] = {"left": False, "right": False}
        self._ik_last_q0: Dict[str, Optional[np.ndarray]] = {"left": None, "right": None}
        self._ik_last_ok: Dict[str, bool] = {"left": False, "right": False}
        self._ik_last_t: Dict[str, float] = {"left": 0.0, "right": 0.0}
        if HAVE_CONTROL_IK and use_control_ik:
            import contextlib
            import io

            with contextlib.redirect_stdout(io.StringIO()):  # the library prints its configuration
                self._control_ik = ControlIK(urdf=geometry_to_urdf(self.geometry), logger=_QuietLogger())
        if HAVE_SYMBOLIC_IK:
            for side, arm in (("right", "r_arm"), ("left", "l_arm")):
                g = self.geometry[side]
                p = "r" if side == "right" else "l"
                params = {
                    f"{p}_shoulder_position": g.shoulder_pos,
                    f"{p}_shoulder_orientation": list(g.shoulder_rpy_deg),
                    f"{p}_upper_arm_size": np.float64(g.upper_arm),
                    f"{p}_forearm_size": np.float64(g.forearm),
                    f"{p}_tip_position": g.tip,
                }
                self._solvers[side] = SymbolicIK(arm=arm, ik_parameters=params)

    @classmethod
    def from_urdf(cls, urdf_path: str, **kw) -> "ArmKinematics":
        return cls(geometry_from_urdf(urdf_path), **kw)

    # ------------------------------------------------------------------ FK
    def fk_chain(self, side: str, joints_deg: Sequence[float]) -> Dict[str, np.ndarray]:
        """4x4 frames of shoulder, elbow, wrist and tip (the SDK's end-effector frame)."""
        g = self.geometry[side]
        sp, sr, ey, ep, wr, wp, wy = np.radians(np.asarray(joints_deg, dtype=np.float64))
        T_shoulder = _T(R.from_euler("xyz", np.radians(g.shoulder_rpy_deg)).as_matrix() @ _ry(np.pi / 2), g.shoulder_pos)
        T_shoulder_joint = T_shoulder @ _T(_ry(sp)) @ _T(_rz(sr))
        T_elbow = T_shoulder_joint @ _T(trans=[g.upper_arm, 0, 0])
        T_elbow_joint = T_elbow @ _T(_rx(-ey)) @ _T(_ry(ep))
        T_wrist = T_elbow_joint @ _T(trans=[g.forearm, 0, 0])
        T_wrist_joint = T_wrist @ _T(_rz(wr)) @ _T(_ry(wp))
        tip_x, tip_y, tip_z = g.tip
        T_tip = T_wrist_joint @ _T(trans=[tip_z, 0, 0]) @ _T(_rx(-wy)) @ _T(_ry(-np.pi / 2)) @ _T(trans=[tip_x, -tip_y, 0])
        return {"shoulder": T_shoulder, "elbow": T_elbow, "wrist": T_wrist, "tip": T_tip}

    def fk(self, side: str, joints_deg: Sequence[float]) -> np.ndarray:
        return self.fk_chain(side, joints_deg)["tip"]

    # ------------------------------------------------------------------ IK
    def _verify(self, side: str, pose: np.ndarray, joints_rad: np.ndarray, state: str) -> np.ndarray:
        T_sol = self.fk(side, np.degrees(joints_rad))
        if np.linalg.norm(T_sol[:3, 3] - pose[:3, 3]) > 5e-3 or rotation_between_deg(R.from_matrix(pose[:3, :3]), R.from_matrix(T_sol[:3, :3])) > 2.0:
            raise IKError(f"solution does not reach the pose ({state})")
        return wrap_deg(np.degrees(joints_rad))

    def ik(self, side: str, pose: np.ndarray, q0_deg: Sequence[float], mode: str = "auto") -> np.ndarray:
        """Analytic IK for ``pose`` continuous with the joint configuration ``q0`` (degrees). Raises IKError when unreachable.

        ``mode``: "auto" streams with Pollen's ControlIK in continuous mode (elbow-angle continuity, multiturn safety)
        and re-initializes it ("unfreeze") on the first call, after a failure, after a 0.2 s gap, or when ``q0`` is far
        from the previous call's ``q0`` (a new command stream starting from another configuration); "fresh" forces that
        re-initialization; "discrete" is the one-shot solve (what a single IK service request does).
        """
        if not HAVE_SYMBOLIC_IK:
            raise ImportError("reachy2_symbolic_ik is required for local IK")
        pose = np.asarray(pose, dtype=np.float64)
        q0_deg = np.asarray(q0_deg, dtype=np.float64)
        q0_rad = np.radians(q0_deg)
        if self._control_ik is None:
            return self._ik_search(side, pose, q0_rad)

        import time as _time

        name = "r_arm" if side == "right" else "l_arm"
        now = _time.time()
        last_q0 = self._ik_last_q0[side]
        if mode == "auto":
            restart = (
                last_q0 is None
                or not self._ik_last_ok[side]
                or now - self._ik_last_t[side] > 0.2
                or float(np.max(np.abs(wrap_deg(q0_deg - last_q0)))) > 10.0
            )
            control_type = "unfreeze" if restart else "continuous"
        else:
            control_type = {"fresh": "unfreeze", "discrete": "discrete", "continuous": "continuous"}[mode]
        kwargs = {"current_joints": list(q0_rad), "constrained_mode": "unconstrained", "d_theta_max": self.d_theta_max}
        if control_type == "unfreeze":
            kwargs["current_pose"] = self.fk(side, q0_deg)  # initial elbow angle from q0's own configuration
            # the solver only re-reads current_pose when its memory is empty; force that
            self._control_ik.previous_sol[name] = np.array([])
        self._ik_last_q0[side] = q0_deg.copy()
        self._ik_last_t[side] = now
        try:
            joints, reachable, state = self._control_ik.symbolic_inverse_kinematics(name, pose, control_type, **kwargs)
        except Exception as e:  # noqa: BLE001  (the library raises on some unreachable inputs)
            self._ik_last_ok[side] = False
            raise IKError(f"unreachable ({e})") from e
        joints = np.asarray(joints, dtype=np.float64)
        first_line = state.strip().splitlines()[0] if state else "no solution"
        if joints.shape != (7,) or np.any(~np.isfinite(joints)):
            self._ik_last_ok[side] = False
            raise IKError(f"unreachable ({first_line})")
        if mode != "auto" or control_type == "discrete":
            # one-shot use (tests, comparisons): exact solutions only
            if not reachable:
                self._ik_last_ok[side] = False
                raise IKError(f"unreachable ({first_line})")
            try:
                result = self._verify(side, pose, joints, state)
            except IKError:
                self._ik_last_ok[side] = False
                raise
            self.last_projected[side] = False
            self._ik_last_ok[side] = True
            return result
        # streaming: ControlIK returns joints for the closest *achievable* pose (target projected onto the reach
        # boundary, wrist cone / multiturn clamps applied by its safety checks), which is what the robot's own
        # Cartesian streaming executes. Accept a sane neighbour of the target; the env reports the gap.
        T_sol = self.fk(side, np.degrees(joints))
        pos_err = float(np.linalg.norm(T_sol[:3, 3] - pose[:3, 3]))
        if pos_err > 0.20:
            self._ik_last_ok[side] = False
            raise IKError(f"unreachable ({first_line})")
        rot_err = rotation_between_deg(R.from_matrix(pose[:3, :3]), R.from_matrix(T_sol[:3, :3]))
        self.last_projected[side] = bool((not reachable) or pos_err > 5e-3 or rot_err > 2.0)
        self._ik_last_ok[side] = True
        return wrap_deg(np.degrees(joints))

    def _ik_search(self, side: str, pose: np.ndarray, q0_rad: np.ndarray) -> np.ndarray:
        """Fallback: pick, among valid elbow angles, the SymbolicIK solution closest to q0 (continuity via a cache)."""
        solver = self._solvers[side]
        position, euler = get_euler_from_homogeneous_matrix(pose)
        ok, interval, get_joints, state = solver.is_reachable(np.array([position, euler]))
        if not ok or get_joints is None:
            raise IKError(f"unreachable ({state})")
        lo, hi = float(interval[0]), float(interval[1])
        if abs(abs(lo) + abs(hi) - 2 * np.pi) < 1e-5:
            coarse = np.linspace(-np.pi, np.pi, self.ik_search_points, endpoint=False)
        elif lo <= hi:
            coarse = np.linspace(lo, hi, self.ik_search_points)
        else:
            coarse = np.linspace(lo, hi + 2 * np.pi, self.ik_search_points)
        sign = 1 if side == "right" else -1
        q0_list = list(q0_rad)

        def joints_for(theta: float) -> Optional[np.ndarray]:
            joints, elbow = get_joints(float(theta), previous_joints=q0_list)
            if not is_elbow_ok(elbow, sign, solver.singularity_offset, solver.singularity_limit_coeff, solver.elbow_singularity_position):
                return None
            return joints

        def cost_of(joints: np.ndarray) -> float:
            return float(np.max(np.abs(wrap_deg(np.degrees(joints - q0_rad)))))

        def scan(thetas):
            out = []
            for theta in thetas:
                joints = joints_for(theta)
                if joints is not None:
                    out.append((cost_of(joints), float(theta), joints))
            return out

        last = self._last_theta.get(side)
        local_half = np.radians(15.0)
        candidates = scan(np.linspace(last - local_half, last + local_half, 9)) if last is not None else []
        spacing = 2 * local_half / 8 if candidates else 0.0
        if not candidates or min(c[0] for c in candidates) > 30.0:
            candidates += scan(coarse)
            spacing = float(coarse[1] - coarse[0]) if len(coarse) > 1 else spacing
        if not candidates:
            raise IKError(f"no valid elbow configuration ({state})")
        candidates.sort(key=lambda c: c[0])

        for cost, theta, joints in candidates[:2]:
            best_theta, best_joints, best_cost, half = theta, joints, cost, spacing
            for _ in range(2):  # successive finer scans over *valid* thetas only
                if half < 1e-4:
                    break
                for t in np.linspace(best_theta - half, best_theta + half, 9):
                    j = joints_for(t)
                    if j is None:
                        continue
                    c = cost_of(j)
                    if c < best_cost:
                        best_cost, best_theta, best_joints = c, float(t), j
                half = half / 4.0
            joints = best_joints
            T_sol = self.fk(side, np.degrees(joints))  # the symbolic solver silently clamps the elbow at its limit
            if np.linalg.norm(T_sol[:3, 3] - pose[:3, 3]) > 5e-3:
                continue
            if rotation_between_deg(R.from_matrix(pose[:3, :3]), R.from_matrix(T_sol[:3, :3])) > 2.0:
                continue
            self._last_theta[side] = best_theta
            return wrap_deg(np.degrees(joints))
        raise IKError(f"solutions violate joint limits ({state})")


DEFAULT_KINEMATICS = ArmKinematics()
