"""``Reachy2Env``: the "environment" that actually drives the robot.

It mirrors the role IsaacLab plays in TAVIS: the teleop controller produces an
action (Cartesian targets for the hands, a neck orientation, gripper openings)
and ``step()`` executes it at a fixed control rate, returning fresh observations
(joint state, end-effector poses, camera frames via a background thread).

All hard safety lives here so that *any* action source (Quest, a policy, a
script) goes through the same guards:

* workspace box + arm-crossing margin (clamp),
* speed slew on commanded position and orientation,
* a leash (the command never leads the measured hand by more than 15 cm) and a stall detector
  (what was sent stays far from the hand while the hand does not move: the robot is blocked/off/too slow -> stop),
* IK failure -> hold; large joint moves are slewed in joint space, branch flips rejected,
* ``freeze`` (send the measured joints as goal, i.e. stop where you are),
* ``dry_run`` (everything computed, nothing sent).

Arms not present in an action are not commanded at all: the robot simply holds
its last goal. The env never turns motors off (a compliant Reachy arm falls).
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Sequence, Tuple
import cv2
import numpy as np
import grpc

from .camera_stream import camera_pb2, camera_pb2_grpc

from .robot_interface import IKError, RobotInterface, RobotSnapshot
from .safety import SafetyConfig
from .transforms import make_pose, pose_R, pose_pos, step_position_towards, step_rotation_towards, wrap_deg

log = logging.getLogger(__name__)

SIDES = ("left", "right")


@dataclass
class ArmCommand:
    pose: np.ndarray  # (4,4) desired tip pose in the torso frame (pre-clamp, pre-slew)


@dataclass
class RobotAction:
    left: Optional[ArmCommand] = None
    right: Optional[ArmCommand] = None
    neck_rpy_deg: Optional[np.ndarray] = None
    left_gripper_pct: Optional[float] = None
    right_gripper_pct: Optional[float] = None
    base_speed: Optional[np.ndarray] = None  # (vx m/s, vy m/s, vtheta deg/s) in the base frame; None = no base command
    freeze: Tuple[str, ...] = ()  # arms to stop in place this step (wins over a command)

    def arm(self, side: str) -> Optional[ArmCommand]:
        return self.left if side == "left" else self.right

    def gripper(self, side: str) -> Optional[float]:
        return self.left_gripper_pct if side == "left" else self.right_gripper_pct


@dataclass
class ArmReport:
    active: bool = False
    commanded_pose: Optional[np.ndarray] = None
    commanded_joints: Optional[np.ndarray] = None
    ik_ok: bool = True
    rejected_joint_jump: bool = False
    joint_slewed: bool = False
    joint_jump_deg: float = 0.0
    at_boundary: bool = False  # IK solved the closest reachable pose instead of the command (target out of reach)
    boundary_gap_m: float = 0.0
    clamped: bool = False
    leashed: bool = False
    deviation_m: float = 0.0
    deviation_exceeded: bool = False
    consecutive_failures: int = 0
    frozen: bool = False
    message: str = ""


@dataclass
class StepResult:
    snapshot: RobotSnapshot
    left: ArmReport = field(default_factory=ArmReport)
    right: ArmReport = field(default_factory=ArmReport)
    neck_commanded: Optional[np.ndarray] = None
    base_commanded: Optional[np.ndarray] = None  # what was sent to the base this step (None = nothing)
    sent: bool = False
    would_send: bool = False
    step_time_s: float = 0.0
    ik_wait_s: float = 0.0  # profiling: time spent waiting for the IK futures
    rpc_s: float = 0.0  # profiling: time spent in robot command RPCs (send_staged, grippers, base)

    def arm(self, side: str) -> ArmReport:
        return self.left if side == "left" else self.right


class _CameraWorker:
    """Polls one camera source in the background and keeps the latest result.

    ``fetchers`` requests are kept in flight, each in its own thread: the robot's camera service needs ~45 ms
    per request (it JPEG-encodes on demand) but serves several at once, so one poller is capped at ~20 fps
    while two reach the sensor's 30 fps; every poller thread also takes some GIL time from the control loop,
    so the default is one. Frames are published in timestamp order, so a slow request never replaces a newer
    frame. ``output_size`` (w, h) resizes the images here, once, off the control thread; the
    headset stream and the dataset then receive frames of their size and skip their own resize.
    """

    def __init__(
        self,
        name: str,
        fetch: Callable[[], Optional[tuple]],
        fps: float,
        fetchers: int = 1,
        output_size: Optional[Tuple[int, int]] = None,
    ) -> None:
        self.source = name
        self.fetch = fetch
        self.period = 1.0 / fps if fps > 0 else 0.0
        self.fetchers = max(1, int(fetchers))
        self.output_size = (int(output_size[0]), int(output_size[1])) if output_size else None
        self._lock = threading.Lock()
        self._frames: Optional[tuple] = None
        self._seq = 0
        self._last_ts = -1
        self._stop_evt = threading.Event()
        self._threads = [
            threading.Thread(target=self._loop, args=(i,), name=f"camera-{name}-{i}", daemon=True) for i in range(self.fetchers)
        ]
        self.failures = 0
        self._stat_n = 0  # profiling: frames fetched / time spent fetching since the last pop_stats()
        self._stat_fetch_s = 0.0
        self._post_warned = False

    def start(self) -> None:
        for t in self._threads:
            t.start()

    def is_alive(self) -> bool:
        return any(t.is_alive() for t in self._threads)

    def join(self, timeout: Optional[float] = None) -> None:
        deadline = None if timeout is None else time.monotonic() + timeout
        for t in self._threads:
            t.join(None if deadline is None else max(0.0, deadline - time.monotonic()))

    def _postprocess(self, frames: tuple) -> tuple:
        """Resize every image of the result (all elements but the trailing timestamp) to ``output_size``."""
        if self.output_size is None:
            return frames
        w, h = self.output_size
        out = []
        for img in frames[:-1]:
            if img is not None:
                if img.shape[1] != w or img.shape[0] != h:
                    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
                elif not img.flags.c_contiguous:
                    img = np.ascontiguousarray(img)
            out.append(img)
        return (*out, frames[-1])

    def _loop(self, index: int) -> None:
        if index and self.period > 0:
            self._stop_evt.wait(index * self.period)  # stagger the pollers so their requests interleave
        while not self._stop_evt.is_set():
            t0 = time.monotonic()
            try:
                frames = self.fetch()
            except Exception as e:  # noqa: BLE001
                self.failures += 1
                if self.failures in (1, 10, 100):
                    log.warning("%s camera acquisition error (%d): %r", self.source, self.failures, e)
                frames = None
            if frames is not None:
                try:
                    
                    frames = self._postprocess(frames)
                except Exception as e:  # noqa: BLE001
                    if not self._post_warned:
                        log.warning("%s camera frame post-processing failed: %r", self.source, e)
                        self._post_warned = True
                    frames = None
            dt = time.monotonic() - t0
            if frames is not None:
                try:
                    ts = int(frames[-1])
                except (TypeError, ValueError):
                    ts = self._last_ts
                with self._lock:
                    if ts >= self._last_ts:
                        self._frames = frames
                        self._seq += 1
                        self._last_ts = ts
                    self._stat_n += 1
                    self._stat_fetch_s += dt
            # each poller aims at period * fetchers between its own requests, i.e. ~fps for the source in total
            wait = self.period * self.fetchers - dt if frames is not None else 0.1
            if wait > 0:
                self._stop_evt.wait(wait)

    def get(self) -> Tuple[Optional[tuple], int]:
        with self._lock:
            return self._frames, self._seq

    def pop_stats(self) -> Tuple[int, float]:
        """(frames fetched, seconds spent in fetch) since the previous call; for profiling."""
        with self._lock:
            n, t = self._stat_n, self._stat_fetch_s
            self._stat_n, self._stat_fetch_s = 0, 0.0
        return n, t

    def stop(self) -> None:
        self._stop_evt.set()


class _GrpcStreamFetch:
    """Fetch callable for :class:`_CameraWorker` that reads a server-streaming ``StreamFrames`` RPC.

    Each call blocks on the next message of the stream, so the worker's own thread consumes the stream
    (no separate reader thread, and every frame is delivered once). The stream is (re)opened lazily: after an
    error the iterator is dropped, the worker backs off and the next call reconnects. :meth:`close` cancels
    the call so a worker blocked in ``next()`` wakes up and can exit."""

    def __init__(self, address: str, device_index: int = 0, jpeg_quality: int = 80) -> None:
        self._channel = grpc.insecure_channel(address)
        self._stub = camera_pb2_grpc.CameraServiceStub(self._channel)
        self._request = camera_pb2.StreamRequest(device_index=device_index, jpeg_quality=jpeg_quality)
        self._call = None
        self._closed = False

    def __call__(self) -> Optional[Tuple[np.ndarray, int]]:
        if self._closed:
            return None
        if self._call is None:
            self._call = self._stub.StreamFrames(self._request)
        try:
            msg = next(self._call)
        except Exception:
            self._call = None  # stream ended or failed: reconnect on the next call
            if self._closed:
                return None  # cancelled by close(): not an acquisition error
            raise
        # image_data is JPEG-encoded: decode it into an HxWx3 BGR image
        img = cv2.imdecode(np.frombuffer(msg.image_data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return None
        return img, int(msg.timestamp_ns) or time.time_ns()

    def close(self) -> None:
        self._closed = True
        call, self._call = self._call, None
        if call is not None:
            call.cancel()
        self._channel.close()


class _ImmediateResult:
    """Future look-alike that runs the call on ``result()``: local IK is Python code, so solving it in a worker
    thread only adds GIL hand-offs."""

    def __init__(self, fn, *args) -> None:
        self._fn, self._args = fn, args

    def result(self):
        return self._fn(*self._args)


class Reachy2Env:
    def __init__(
        self,
        robot: RobotInterface,
        safety: Optional[SafetyConfig] = None,
        control_rate_hz: float = 30.0,
        dry_run: bool = False,
        camera_fps: float = 30.0,
        cameras: Sequence[str] = ("head", "torso"),
        torso_fit: Optional[str] = "crop",
        camera_fetchers: int = 1,
        frame_size: Optional[Tuple[int, int]] = None,
        wrist_camera_address: str = "reachy2.cels.anl.gov:50052",
    ) -> None:
        """``cameras``: which sources to acquire in the background: 'head' (stereo), 'torso' (mono) and/or
        'wrist' (mono, gRPC stream from ``wrist_camera_address``).
        ``torso_fit``: bring the (16:9) torso camera to the 4:3 of the eyes and of the headset texture: "crop"
        (centre, same pixel scale as the eyes), "pad" (black bars), or None (raw).
        ``camera_fetchers``: requests kept in flight per source (see :class:`_CameraWorker`).
        ``frame_size``: (w, h) the camera threads resize to, once, for every consumer; None = native size."""
        self.robot = robot
        self.safety = safety or SafetyConfig()
        self.control_rate_hz = float(control_rate_hz)
        self.dt = 1.0 / self.control_rate_hz
        self.dry_run = dry_run
        self.camera_fps = camera_fps
        self.camera_sources = tuple(c for c in cameras if c in ("head", "torso", "wrist"))
        self.torso_fit = torso_fit
        self.camera_fetchers = camera_fetchers
        self.frame_size = frame_size
        self._cams: Dict[str, _CameraWorker] = {}
        self.wrist_camera_address = wrist_camera_address
        self._wrist_fetch: Optional[_GrpcStreamFetch] = None

        self._cmd_pose: Dict[str, Optional[np.ndarray]] = {s: None for s in SIDES}  # Cartesian slew state
        self._cmd_joints: Dict[str, Optional[np.ndarray]] = {s: None for s in SIDES}
        self._sent_pose: Dict[str, Optional[np.ndarray]] = {s: None for s in SIDES}  # last pose whose IK was sent
        self._stall_since: Dict[str, Optional[float]] = {s: None for s in SIDES}
        self._stall_ref: Dict[str, Optional[np.ndarray]] = {s: None for s in SIDES}
        self._fail_count: Dict[str, int] = {s: 0 for s in SIDES}
        self._cmd_neck: Optional[np.ndarray] = None
        self._gripper_sent: Dict[str, Optional[float]] = {s: None for s in SIDES}
        self._base_moving = False
        self._last_step_time: Optional[float] = None
        self.last_dt = self.dt  # real elapsed time used by the last step's slew limits
        self._ik_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ik")  # both arms' IK calls in parallel
        self.steps = 0
        self.sends = 0

    # ------------------------------------------------------------------ lifecycle
    def _fetch_torso(self):
        res = self.robot.get_torso_frame()
        if res is None or self.torso_fit in (None, "none"):
            return res
        from .imaging import fit_aspect

        return (fit_aspect(res[0], 4.0 / 3.0, self.torso_fit), res[1])

    def start(self) -> None:
        fetchers = {"head": self.robot.get_stereo_frames, "torso": self._fetch_torso}
        for name in self.camera_sources:
            if name in self._cams:
                continue
            if name == "head" and not self.robot.has_stereo_camera:
                continue
            if name == "torso" and not self.robot.has_torso_camera:
                continue
            if name == "wrist":
                # the server pushes frames at its own rate: one blocking reader, no pacing (fps=0)
                self._wrist_fetch = _GrpcStreamFetch(self.wrist_camera_address)
                worker = _CameraWorker(name, self._wrist_fetch, self.camera_fps, fetchers=1, output_size=self.frame_size)
            else:
                worker = _CameraWorker(name, fetchers[name], self.camera_fps, fetchers=self.camera_fetchers, output_size=self.frame_size)
            worker.start()
            self._cams[name] = worker

    def stop(self) -> None:
        for worker in self._cams.values():
            worker.stop()
        if self._wrist_fetch is not None:
            self._wrist_fetch.close()  # unblocks the wrist worker waiting on the stream
            self._wrist_fetch = None
        for worker in self._cams.values():
            worker.join(timeout=2.0)
        self._cams = {}

    # ------------------------------------------------------------------ observations
    def observe(self) -> RobotSnapshot:
        return self.robot.snapshot()

    def get_frames(self, source: str = "head") -> Tuple[Optional[tuple], int]:
        """Latest frames of a source: head -> (left, right, ts_ns); torso -> (bgr, ts_ns). Plus a sequence number."""
        worker = self._cams.get(source)
        if worker is None:
            return None, 0
        return worker.get()

    @property
    def active_cameras(self) -> Tuple[str, ...]:
        return tuple(self._cams.keys())

    def pop_camera_stats(self) -> Dict[str, Tuple[int, float]]:
        """Per source: (frames fetched, seconds spent fetching) since the previous call; for profiling."""
        return {name: worker.pop_stats() for name, worker in self._cams.items()}

    def reset_arm_stream(self, side: str) -> None:
        """Forget slew state so that the next command for ``side`` starts from the measured pose."""
        self._cmd_pose[side] = None
        self._cmd_joints[side] = None
        self._sent_pose[side] = None
        self._stall_since[side] = None
        self._stall_ref[side] = None
        self._fail_count[side] = 0

    # ------------------------------------------------------------------ stepping
    def step(self, action: RobotAction, snapshot: Optional[RobotSnapshot] = None) -> StepResult:
        t0 = time.monotonic()
        # slew limits are speeds: use the real time since the previous step (a slow backend must not slow the
        # commanded motion down further), bounded so a long stall cannot produce one huge step
        dt = self.dt if self._last_step_time is None else float(np.clip(t0 - self._last_step_time, self.dt, 0.25))
        self._last_step_time = t0
        self.last_dt = dt
        snap = snapshot if snapshot is not None else self.observe()
        result = StepResult(snapshot=snap)
        staged = False
        would = False
        sf = self.safety

        # phase 1: freeze / clamp / slew / leash / stall per arm, collecting IK requests
        ik_requests: Dict[str, tuple] = {}
        for side in SIDES:
            report = result.arm(side)
            arm_snap = snap.left if side == "left" else snap.right
            measured_q = arm_snap.joints_deg
            measured_pose = arm_snap.ee_pose

            if side in action.freeze:
                # stop where you are: goal := measured joints
                report.frozen = True
                report.active = True
                report.commanded_joints = measured_q.copy()
                self.reset_arm_stream(side)
                if arm_snap.is_on:
                    would = True
                    if not self.dry_run:
                        self.robot.stage_arm_goal(side, measured_q)
                        staged = True
                else:
                    report.message = "arm is off"
                continue

            cmd = action.arm(side)
            if cmd is None:
                self.reset_arm_stream(side)
                continue

            report.active = True
            if not arm_snap.is_on:
                report.message = "arm is off; command not sent"
                self.reset_arm_stream(side)
                continue

            target_pos, clamped = sf.clamp_position(pose_pos(cmd.pose), side)
            target_R = pose_R(cmd.pose)
            report.clamped = clamped

            prev_pose = self._cmd_pose[side]
            if prev_pose is None:
                prev_pose = measured_pose
                self._cmd_joints[side] = measured_q.copy()
            prev_pos, prev_R = pose_pos(prev_pose), pose_R(prev_pose)

            new_pos = step_position_towards(prev_pos, target_pos, sf.max_ee_speed_mps * dt)
            new_R = step_rotation_towards(prev_R, target_R, np.radians(sf.max_ee_rot_speed_dps) * dt)
            meas_pos = pose_pos(measured_pose)
            lead = new_pos - meas_pos
            lead_n = float(np.linalg.norm(lead))
            if lead_n > sf.max_deviation_m:
                new_pos = meas_pos + lead * (sf.max_deviation_m / lead_n)  # leash: never run away from the hand
                report.leashed = True
            cmd_pose = make_pose(new_R, new_pos)
            self._cmd_pose[side] = cmd_pose  # always advance (an unreachable point must not trap the stream)
            report.commanded_pose = cmd_pose

            # stall detector on what was actually sent: error persists while the hand does not move
            now = time.monotonic()
            sent = self._sent_pose[side]
            if sent is not None:
                err = float(np.linalg.norm(pose_pos(sent) - meas_pos))
                report.deviation_m = err
                if err > sf.stall_error_m:
                    if self._stall_since[side] is None:
                        self._stall_since[side] = now
                        self._stall_ref[side] = meas_pos.copy()
                    elif now - self._stall_since[side] > sf.stall_timeout_s:
                        progress = float(np.linalg.norm(meas_pos - self._stall_ref[side]))
                        if progress < sf.stall_min_progress_m:
                            report.deviation_exceeded = True
                            report.message = f"robot not following ({err*100:.0f} cm behind, no progress)"
                            continue
                        self._stall_since[side] = now  # moving but lagging: keep watching
                        self._stall_ref[side] = meas_pos.copy()
                else:
                    self._stall_since[side] = None

            q0 = self._cmd_joints[side] if self._cmd_joints[side] is not None else measured_q
            ik_requests[side] = (cmd_pose, q0, prev_pose)

        # IK: local solver -> inline (pure Python, a thread only adds GIL hand-offs); robot IK service -> one
        # network call per arm, run both at once
        if self.robot.ik_is_local:
            futures = {side: _ImmediateResult(self.robot.arm_ik, side, req[0], req[1]) for side, req in ik_requests.items()}
        else:
            futures = {side: self._ik_pool.submit(self.robot.arm_ik, side, req[0], req[1]) for side, req in ik_requests.items()}

        # phase 2: joint-space checks and staging
        t_rpc = 0.0
        for side, (cmd_pose, q0, prev_pose) in ik_requests.items():
            report = result.arm(side)
            t_ik = time.monotonic()
            try:
                q = futures[side].result()
            except IKError as e:
                result.ik_wait_s += time.monotonic() - t_ik
                self._fail_count[side] += 1
                report.ik_ok = False
                report.consecutive_failures = self._fail_count[side]
                report.message = f"IK: {e}"
                continue
            result.ik_wait_s += time.monotonic() - t_ik

            # what the raw IK solution reaches: differs from the command when the target was projected onto the
            # reach boundary or clamped by the wrist limits (Pollen's solver does that instead of failing)
            achieved_ik = None
            if self.robot.fk_is_local:
                achieved_ik = self.robot.arm_fk(side, q)
                gap = float(np.linalg.norm(pose_pos(achieved_ik) - pose_pos(cmd_pose)))
                if gap > 0.01:
                    report.at_boundary = True
                    report.boundary_gap_m = gap
                    report.message = f"target out of reach by {gap*100:.0f} cm: following the reach boundary"

            dq = wrap_deg(q - q0)
            jump = float(np.max(np.abs(dq)))
            report.joint_jump_deg = jump
            if jump > sf.max_joint_jump_deg:
                self._fail_count[side] += 1
                report.rejected_joint_jump = True
                report.consecutive_failures = self._fail_count[side]
                report.message = f"IK jump {jump:.0f} deg rejected (branch flip)"
                continue
            joint_step = sf.max_joint_step_deg * dt / self.dt  # the config value is per nominal step
            if jump > joint_step:
                # joint-space slew: approach the solution gradually and hold the Cartesian command meanwhile
                q = wrap_deg(q0 + np.clip(dq, -joint_step, joint_step))
                report.joint_slewed = True
                report.message = f"joint re-orientation {jump:.0f} deg, slewing"
                cmd_pose = prev_pose
                report.commanded_pose = cmd_pose

            self._fail_count[side] = 0
            self._cmd_pose[side] = cmd_pose
            self._cmd_joints[side] = q
            # the stall detector compares the hand with what was actually sent (after any joint slew)
            if achieved_ik is None:
                self._sent_pose[side] = cmd_pose
            elif report.joint_slewed:
                self._sent_pose[side] = self.robot.arm_fk(side, q)
            else:
                self._sent_pose[side] = achieved_ik
            report.commanded_joints = q
            would = True
            if not self.dry_run:
                self.robot.stage_arm_goal(side, q)
                staged = True

        # neck
        if action.neck_rpy_deg is not None and snap.head_is_on:
            target = sf.clamp_neck(np.asarray(action.neck_rpy_deg, dtype=np.float64))
            prev = self._cmd_neck if self._cmd_neck is not None else snap.neck_rpy_deg
            step = sf.max_neck_speed_dps * dt
            new = prev + np.clip(wrap_deg(target - prev), -step, step)
            self._cmd_neck = new
            result.neck_commanded = new
            would = True
            if not self.dry_run:
                self.robot.stage_neck_goal(new)
                staged = True
        else:
            self._cmd_neck = None

        # grippers (separate RPC on the real robot; throttled)
        for side in SIDES:
            pct = action.gripper(side)
            arm_snap = snap.left if side == "left" else snap.right
            if pct is None or not arm_snap.gripper_is_on:
                continue
            pct = float(np.clip(pct, 0.0, 100.0))
            last = self._gripper_sent[side]
            if last is None or abs(pct - last) >= sf.gripper_min_change_pct or (pct in (0.0, 100.0) and pct != last):
                self._gripper_sent[side] = pct
                would = True
                if not self.dry_run:
                    t_r = time.monotonic()
                    self.robot.set_gripper_opening(side, pct)
                    t_rpc += time.monotonic() - t_r

        # mobile base: speed commands are only valid 200 ms on the robot, so they are resent every step
        if action.base_speed is not None and snap.base.present and snap.base.is_on:
            v = sf.clamp_base_speed(np.asarray(action.base_speed, dtype=np.float64))
            result.base_commanded = v
            would = True
            self._base_moving = bool(np.any(np.abs(v) > 1e-6))
            if not self.dry_run:
                t_r = time.monotonic()
                self.robot.send_base_speed(float(v[0]), float(v[1]), float(v[2]))
                t_rpc += time.monotonic() - t_r
        elif self._base_moving:
            # the command stream stopped (disengaged, stale headset, ...): stop the base explicitly
            self._base_moving = False
            result.base_commanded = np.zeros(3)
            if not self.dry_run and snap.base.present:
                self.robot.send_base_speed(0.0, 0.0, 0.0)

        if staged:
            t_r = time.monotonic()
            self.robot.send_staged()
            t_rpc += time.monotonic() - t_r
            self.sends += 1
        result.sent = staged
        result.would_send = would
        result.rpc_s = t_rpc
        result.step_time_s = time.monotonic() - t0
        self.steps += 1
        return result
