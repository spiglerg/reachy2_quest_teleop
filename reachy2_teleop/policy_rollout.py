"""Pieces of the policy-evaluation loop that do not need a robot: dataset action -> :class:`RobotAction`, start
poses from the demonstrations, the results file."""

from __future__ import annotations

import glob
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation as R

from .action_layout import STATE_DIM, build_state_vector, eef_features
from .robot_env import ArmCommand, RobotAction
from .robot_interface import RobotSnapshot
from .transforms import make_pose

GRIPPER_OPEN_PCT = 100.0


def policy_state(snap: RobotSnapshot, zero_indices: Sequence[int] = ()) -> np.ndarray:
    """``observation.state`` as the policy saw it in training (zeroed dims included)."""
    s = build_state_vector(snap)
    if len(zero_indices):
        s[list(zero_indices)] = 0.0
    return s


def eef_dict(snap: RobotSnapshot) -> Dict[str, Any]:
    """Measured tip poses (+ gripper openings) for the server: JSON-friendly."""
    f = eef_features(snap)
    out: Dict[str, Any] = {}
    for side in ("left", "right"):
        out[f"{side}_pos"] = [float(v) for v in f[f"{side}_eef_pos"]]
        out[f"{side}_quat_wxyz"] = [float(v) for v in f[f"{side}_eef_quat"]]
    out["left_gripper_pct"] = float(snap.left.gripper_opening_pct)
    out["right_gripper_pct"] = float(snap.right.gripper_opening_pct)
    return out


def gripper_action_to_pct(a: float) -> float:
    """TAVIS convention -1 = open ... +1 = closed -> opening percentage."""
    return float(np.clip((1.0 - float(a)) * 50.0, 0.0, 100.0))


def policy_action_to_robot_action(a: np.ndarray, snap: RobotSnapshot) -> Tuple[RobotAction, List[str]]:
    """22-D dataset action -> arm poses + grippers. The head and the base are never commanded (a reachy2 policy is
    trained with those dims zeroed). A non-finite or degenerate pose holds the arm's measured pose instead."""
    a = np.asarray(a, dtype=np.float64).ravel()
    if a.shape[0] < 19:
        raise ValueError(f"action has {a.shape[0]} dims, expected at least 19")
    warnings: List[str] = []
    arms = {}
    for i, side in enumerate(("left", "right")):
        pos = a[7 * i : 7 * i + 3]
        q = a[7 * i + 3 : 7 * i + 7]  # w, x, y, z
        n = float(np.linalg.norm(q))
        measured = snap.left if side == "left" else snap.right
        if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(q))) or n < 0.5:
            warnings.append(f"{side}: invalid pose from the policy, holding")
            arms[side] = ArmCommand(measured.ee_pose.copy())
            continue
        rot = R.from_quat([q[1] / n, q[2] / n, q[3] / n, q[0] / n])
        arms[side] = ArmCommand(make_pose(rot, pos))
    grip = []
    for i in (17, 18):
        v = a[i]
        if not np.isfinite(v):
            warnings.append("invalid gripper value from the policy, keeping the last opening")
            grip.append(None)
        else:
            grip.append(gripper_action_to_pct(v))
    return RobotAction(left=arms["left"], right=arms["right"], left_gripper_pct=grip[0], right_gripper_pct=grip[1]), warnings


# ---------------------------------------------------------------------------------------- start poses
def first_frame_states(root: str) -> List[Tuple[int, List[float]]]:
    """``(episode_index, observation.state of frame 0)`` for every episode of a LeRobot v3 dataset, sorted."""
    import pyarrow.parquet as pq

    files = sorted(glob.glob(os.path.join(root, "data", "chunk-*", "file-*.parquet")))
    if not files:
        raise FileNotFoundError(f"no parquet files under {root}/data")
    firsts: Dict[int, List[float]] = {}
    for path in files:
        table = pq.read_table(path, columns=["episode_index", "frame_index", "observation.state"])
        ep = table.column("episode_index").to_numpy()
        fi = table.column("frame_index").to_numpy()
        states = table.column("observation.state").to_pylist()
        for e, f, s in zip(ep, fi, states):
            if f == 0 and int(e) not in firsts:
                firsts[int(e)] = [float(v) for v in s]
    return sorted(firsts.items())


@dataclass
class StartPose:
    episode: int
    left: np.ndarray  # 7 joints, deg
    right: np.ndarray
    neck: np.ndarray  # roll, pitch, yaw deg
    grippers: Tuple[float, float]  # opening pct

    def describe(self) -> str:
        return (
            f"episode {self.episode}: L {np.round(self.left, 1).tolist()} R {np.round(self.right, 1).tolist()} "
            f"neck {np.round(self.neck, 1).tolist()} grippers {self.grippers[0]:.0f}/{self.grippers[1]:.0f}%"
        )


class StartPoses:
    """First-frame robot states of every episode of a LeRobot dataset recorded by this package (25-D state)."""

    def __init__(self, poses: List[StartPose], source: str = "") -> None:
        if not poses:
            raise ValueError("no start poses")
        self.poses = poses
        self.source = source

    @classmethod
    def from_dataset(cls, root: str) -> "StartPoses":
        states = first_frame_states(root)
        return cls([cls._from_state(e, np.asarray(s, dtype=np.float64)) for e, s in states], source=root)

    @classmethod
    def from_states(cls, states: Sequence[Sequence[float]], source: str = "server") -> "StartPoses":
        """From first-frame 25-D states (e.g. sent by the policy server, which has the training dataset)."""
        return cls([cls._from_state(i, np.asarray(s, dtype=np.float64)) for i, s in enumerate(states)], source=source)

    @staticmethod
    def _from_state(episode: int, s: np.ndarray) -> StartPose:
        if s.shape[0] != STATE_DIM:
            raise ValueError(f"state has {s.shape[0]} dims, expected {STATE_DIM}")
        return StartPose(
            episode=int(episode),
            left=np.degrees(s[0:7]),
            right=np.degrees(s[7:14]),
            neck=np.degrees(s[14:17]),
            grippers=(float(np.clip(s[17], 0, 1) * 100.0), float(np.clip(s[18], 0, 1) * 100.0)),
        )

    def __len__(self) -> int:
        return len(self.poses)

    def mean(self) -> StartPose:
        return StartPose(
            episode=-1,
            left=np.mean([p.left for p in self.poses], axis=0),
            right=np.mean([p.right for p in self.poses], axis=0),
            neck=np.mean([p.neck for p in self.poses], axis=0),
            grippers=(float(np.mean([p.grippers[0] for p in self.poses])), float(np.mean([p.grippers[1] for p in self.poses]))),
        )

    def get(self, episode: int) -> StartPose:
        for p in self.poses:
            if p.episode == episode:
                return p
        raise KeyError(f"no episode {episode} in {self.source}")

    def pick(self, mode: str, rng: np.random.Generator, noise_deg: float = 0.0) -> StartPose:
        """``sample`` (a demonstration's start), ``mean`` or ``episode:N``; ``noise_deg`` = uniform +-noise on the arm joints."""
        if mode == "sample":
            base = self.poses[int(rng.integers(len(self.poses)))]
        elif mode == "mean":
            base = self.mean()
        elif mode.startswith("episode:"):
            base = self.get(int(mode.split(":", 1)[1]))
        else:
            raise ValueError(f"unknown start-pose mode {mode!r} (sample | mean | episode:N | none)")
        if noise_deg > 0:
            base = StartPose(
                episode=base.episode,
                left=base.left + rng.uniform(-noise_deg, noise_deg, size=7),
                right=base.right + rng.uniform(-noise_deg, noise_deg, size=7),
                neck=base.neck.copy(),
                grippers=base.grippers,
            )
        return base


def dataset_instruction(root: str) -> str:
    """The ``language_instruction`` the demonstrations were recorded with (from teleop_sessions.json), or ''."""
    path = os.path.join(root, "teleop_sessions.json")
    try:
        with open(path, encoding="utf-8") as f:
            sessions = json.load(f)
    except (OSError, ValueError):
        return ""
    for s in reversed(sessions):
        if s.get("instruction"):
            return str(s["instruction"])
    return ""


# ---------------------------------------------------------------------------------------- results
@dataclass
class EvalResults:
    """``eval_results.json``: one entry per judged episode plus a running summary; rewritten after every episode."""

    path: str
    header: Dict[str, Any] = field(default_factory=dict)
    episodes: List[Dict[str, Any]] = field(default_factory=list)

    def load_existing(self) -> None:
        if os.path.isfile(self.path):
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
            self.episodes = list(data.get("episodes", []))

    def add(self, episode: Dict[str, Any]) -> None:
        self.episodes.append(episode)
        self.write()

    def summary(self) -> Dict[str, Any]:
        judged = [e for e in self.episodes if e.get("success") is not None]
        n = len(judged)
        ok = sum(1 for e in judged if e["success"])
        lengths = [e["length_s"] for e in judged if e["success"] and e.get("length_s") is not None]
        return {
            "n_episodes": n,
            "n_successful": ok,
            "success_rate": round(ok / n, 4) if n else None,
            "avg_length_s_successful": round(float(np.mean(lengths)), 2) if lengths else None,
            "n_discarded": sum(1 for e in self.episodes if e.get("success") is None),
        }

    def write(self) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        data = {"written_at": time.strftime("%Y-%m-%d %H:%M:%S"), **self.header, "summary": self.summary(), "episodes": self.episodes}
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, self.path)


@dataclass
class RolloutStats:
    """Per-episode counters of the control loop."""

    started_at: float = field(default_factory=time.time)
    steps: int = 0
    wait_frames: int = 0  # ticks spent holding while a chunk was being computed
    plans: int = 0
    plan_ms: List[float] = field(default_factory=list)
    inference_ms: List[float] = field(default_factory=list)
    prepare_ms: List[float] = field(default_factory=list)
    plan_wall_s: float = 0.0
    watch_s: float = 0.0  # --act-after-key: seconds until 'g'
    catchup_s: float = 0.0  # --act-after-key: seconds the tracker needed to process the buffered frames
    watch_frames: int = 0  # frames buffered for the tracker while watching
    dry_run_stalls: int = 0  # "robot not following" reports ignored because nothing is sent
    invalid_actions: int = 0
    leashed: int = 0
    at_boundary: int = 0
    ik_failures: int = 0
    joint_slewed: int = 0
    stop_reason: str = ""

    def summary(self, ended_at: Optional[float] = None, streamer: Any = None) -> Dict[str, Any]:
        ended_at = time.time() if ended_at is None else ended_at
        wall = max(ended_at - self.started_at, 1e-6)
        out = {
            "length_steps": self.steps,
            "length_s": round(wall, 2),
            "control_hz": round(self.steps / max(wall - self.plan_wall_s - self.watch_s - self.catchup_s, 1e-6), 2),
            "watch_s": round(self.watch_s, 2),
            "catchup_s": round(self.catchup_s, 2),
            "watch_frames": self.watch_frames,
            "plans": self.plans,
            "plan_wait_s_total": round(self.plan_wall_s, 2),
            "plan_ms_mean": round(float(np.mean(self.plan_ms)), 1) if self.plan_ms else None,
            "plan_ms_max": round(float(np.max(self.plan_ms)), 1) if self.plan_ms else None,
            "inference_ms_mean": round(float(np.mean(self.inference_ms)), 1) if self.inference_ms else None,
            "prepare_ms_mean": round(float(np.mean(self.prepare_ms)), 1) if self.prepare_ms else None,
            "wait_frames": self.wait_frames,
            "invalid_actions": self.invalid_actions,
            "leashed_steps": self.leashed,
            "at_boundary_steps": self.at_boundary,
            "ik_failures": self.ik_failures,
            "joint_slewed_steps": self.joint_slewed,
            "stop_reason": self.stop_reason,
        }
        if streamer is not None:
            out.update(
                {
                    "observe_sent": streamer.sent,
                    "observe_dropped": streamer.dropped,
                    "observe_hz": round((streamer.sent + self.plans) / wall, 2),  # frames the perception actually saw
                    "observe_rtt_ms_mean": round(float(np.mean(streamer.rtt_ms)), 1) if streamer.rtt_ms else None,
                    "observe_server_ms_mean": round(float(np.mean(streamer.server_ms)), 1) if streamer.server_ms else None,
                }
            )
        return out
