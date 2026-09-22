#!/usr/bin/env python3
"""Roll out a trained policy on a Reachy 2 (real or fake), judge each episode, optionally record it (``--record``).

The model runs elsewhere (a GPU machine) behind ``serve_policy_reachy2.py`` from the POUCH repository; this script
owns the robot, the safety layer, the keyboard protocol and the dataset. Setup, two terminals:

    # GPU machine, POUCH repository
    python scripts/serve_policy_reachy2.py --checkpoint checkpoints/<run> --task reachy2_three_cups

    # laptop: tunnel, then this script (.venv)
    ssh -N -L 5555:localhost:5555 <gpu machine> &
    .venv/bin/python scripts/eval_policy_reachy2.py --host 10.0.42.100

    # rehearsal without robot or model: in-process fake robot + a "hold the hands" fake policy
    .venv/bin/python scripts/eval_policy_reachy2.py --fake --fake-policy

Terminal protocol (type + Enter):

    Enter    IDLE    -> (start-up only) move both arms + neck to a start pose taken from the demonstrations
             READY   -> start the rollout: recording on, the policy acts immediately
             ROLLOUT -> stop: the arms freeze where they are
    s | f | d [note]   after a rollout: success | fail | discard (+ optional note); the episode is saved / dropped
                       and the robot moves to the next start pose right away
    r        READY   -> pick another start pose
    q                   quit;  Ctrl+C: freeze, finalize the dataset, quit

Every frame goes to the server (stateful perception sees the whole episode, also while the model computes the
next chunk); a new action chunk is requested when the previous one is used up and the robot holds still until it
arrives. Actions are executed at ``--rate`` (default: the cadence the checkpoint was trained at, from its
training_run.json). The head and the mobile base are never commanded; the neck/base dims of the state are
zeroed exactly as in training.
"""

from __future__ import annotations

import argparse
import collections
import logging
import os
import signal
import sys
import threading
import time
from typing import Any, Dict, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.setswitchinterval(0.001)

import numpy as np  # noqa: E402

from reachy2_teleop.policy_link import (  # noqa: E402
    REACHY2_ZERO_STATE_INDICES,
    HoldBackend,
    ObservationStreamer,
    PolicyClient,
    PolicyLinkError,
    PolicyServer,
    PolicyServerError,
)
from reachy2_teleop.policy_rollout import (  # noqa: E402
    EvalResults,
    RolloutStats,
    StartPoses,
    dataset_instruction,
    eef_dict,
    policy_action_to_robot_action,
    policy_state,
)
from reachy2_teleop.recording import DatasetFrameBuilder  # noqa: E402
from reachy2_teleop.robot_env import Reachy2Env, RobotAction, StepResult  # noqa: E402
from reachy2_teleop.safety import SafetyConfig  # noqa: E402

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IDLE, RESETTING, READY, ROLLOUT, JUDGE = "IDLE", "RESETTING", "READY", "ROLLOUT", "JUDGE"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--host", help="robot IP/hostname")
    src.add_argument("--fake", action="store_true", help="in-process fake robot (no hardware)")

    g = p.add_argument_group("robot")
    g.add_argument("--dry-run", action="store_true", help="never send commands (no reset motion either); everything else runs")
    g.add_argument("--turn-on", action="store_true", help="turn the motors on at start (stiff where they are)")
    g.add_argument("--speed-limit", default="50", help="motor speed limit in %% set at start (default 50, as during collection; 'keep')")
    g.add_argument("--robot-ik", action="store_true", help="use the robot's FK/IK services instead of the local model")
    g.add_argument("--exit", choices=["leave-on", "off-smooth"], default="leave-on", help="at shutdown: leave motors on (default) or SDK turn_off_smoothly")
    g.add_argument("--max-ee-speed", type=float, default=None, help="m/s slew limit on the commanded hand position (default 0.4)")
    g.add_argument("--max-deviation-cm", type=float, default=None, help="leash between command and hand (default 15)")

    g = p.add_argument_group("policy server")
    g.add_argument("--server", default="127.0.0.1:5555", help="host:port of serve_policy_reachy2.py (through an ssh tunnel: 127.0.0.1:5555)")
    g.add_argument("--fake-policy", action="store_true", help="start an in-process fake policy (holds the hands, slow circle) instead of connecting to a server")
    g.add_argument("--fake-plan-delay", type=float, default=0.3, help="seconds the fake policy 'thinks' per chunk (default 0.3)")
    g.add_argument("--fake-observe-delay", type=float, default=0.0, help="seconds the fake policy spends per frame (mimics a slow tracker; the real one needs ~0.18)")
    g.add_argument("--fake-frame-stride", type=int, default=1, help="frame stride the fake server asks for (rehearses the server's --frame-stride)")
    g.add_argument("--plan-timeout", type=float, default=60.0, help="seconds to wait for an action chunk before the rollout is stopped (default 60)")
    g.add_argument("--jpeg-quality", type=int, default=90)

    g = p.add_argument_group("rollout")
    g.add_argument("--rate", type=float, default=None, help="actions executed per second (default: the policy's training cadence reported by the server)")
    g.add_argument("--exec-steps", type=int, default=None, help="actions executed per chunk before re-planning (default: the checkpoint's n_action_steps)")
    g.add_argument("--max-episode-s", type=float, default=60.0, help="a rollout stops by itself after this long of the policy acting (default 60; watching / catching up not counted)")
    g.add_argument(
        "--act-after-key", action="store_true",
        help="watch-then-act protocol: while you shuffle, the policy is not queried and EVERY frame is buffered for the "
        "tracker (the cadence it was trained on, no drops); type g + Enter when the scene is final, the tracker processes "
        "the backlog (about 1.5x the watch time), then the policy acts. Mirrors the sim eval's hold mask.",
    )
    g.add_argument("--reset-dataset", default=None, help="LeRobot dataset whose first frames provide the start poses (default: the start poses the server sends from its copy of the training dataset, else datasets/<training dataset name>)")
    g.add_argument("--reset-pose", default="sample", help="sample (a demonstration's start, default) | mean | episode:N | none (start from wherever the robot is)")
    g.add_argument("--reset-noise-deg", type=float, default=2.0, help="uniform +-noise added to the arm joints of the start pose (default 2)")
    g.add_argument("--reset-duration", type=float, default=3.0, help="seconds of the reset motion (default 3)")
    g.add_argument("--seed", type=int, default=None)

    g = p.add_argument_group("cameras")
    g.add_argument("--cameras", default="torso", help="camera sources acquired and recorded (default torso; head,torso like the demos)")
    g.add_argument("--torso-fit", choices=["crop", "pad", "none"], default="crop")
    g.add_argument("--frame-size", default="640x480", help="WxH of the acquired frames = what the policy receives = dataset size")
    g.add_argument("--camera-fetchers", type=int, default=2)

    g = p.add_argument_group("recording (LeRobot v3, same layout as the demonstrations; off by default, the results JSON is always written)")
    g.add_argument("--record", action="store_true", help="record every rollout as a LeRobot episode (adds one video encode per episode before the next rollout can start)")
    g.add_argument("--record-name", default=None, help="dataset folder under --dataset-root-dir (default eval_<checkpoint>_<date>)")
    g.add_argument("--dataset-root-dir", default=os.path.join(PROJECT_DIR, "datasets"))
    g.add_argument("--task-name", default="reachy2_eval")
    g.add_argument("--instruction", default=None, help="language_instruction stored per frame (default: the demonstrations' instruction)")
    g.add_argument("--results", default=None, help="results JSON (default <dataset dir>/eval_results.json)")
    g.add_argument("--image-writer-threads", type=int, default=4)

    p.add_argument("--debug", action="store_true")
    return p.parse_args()


def start_terminal(commands: "collections.deque[str]") -> None:
    """Lines typed in the terminal (or piped in) -> ``commands``; Enter alone is the empty string."""

    def loop() -> None:
        try:
            for line in sys.stdin:
                commands.append(line.rstrip("\n").strip())
        except (OSError, ValueError):
            pass

    threading.Thread(target=loop, name="terminal", daemon=True).start()


def main() -> int:  # noqa: C901 - one long, explicit state machine
    args = parse_args()
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("urllib3", "httpx", "httpcore", "huggingface_hub", "filelock", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    log = logging.getLogger("eval_policy")
    frame_w, frame_h = (int(v) for v in args.frame_size.lower().split("x"))
    cameras = tuple(c.strip() for c in args.cameras.split(",") if c.strip())
    rng = np.random.default_rng(args.seed)

    safety = SafetyConfig()
    if args.max_ee_speed is not None:
        safety.max_ee_speed_mps = args.max_ee_speed
    if args.max_deviation_cm is not None:
        safety.max_deviation_m = args.max_deviation_cm / 100.0

    # ------------------------------------------------------------------ robot
    if args.fake:
        from reachy2_teleop.fake_reachy import FakeReachy

        robot = FakeReachy(camera_size=(frame_w, frame_h))
    else:
        from reachy2_teleop.robot_interface import Reachy2SDKRobot

        robot = Reachy2SDKRobot(args.host, local_fk=not args.robot_ik, local_ik=not args.robot_ik)
    log.info("connecting to robot ...")
    robot.connect()
    log.info("robot: %s", robot.describe())
    if robot.mode == "REAL" and not args.dry_run:
        log.warning("REAL ROBOT and commands are LIVE. Keep a hand on the emergency stop.")
    if args.turn_on and not args.dry_run and not robot.turn_on():
        log.error("could not turn all parts on; continuing")
    if str(args.speed_limit).lower() != "keep" and not args.dry_run:
        robot.set_speed_limits(int(args.speed_limit))
        log.info("speed limit set to %d%%", int(args.speed_limit))

    # ------------------------------------------------------------------ policy server
    fake_server: Optional[PolicyServer] = None
    if args.fake_policy:
        fake_server = PolicyServer(
            HoldBackend(wiggle_m=0.03, plan_delay_s=args.fake_plan_delay, observe_delay_s=args.fake_observe_delay, frame_stride=args.fake_frame_stride),
            host="127.0.0.1", port=0,
        )
        port = fake_server.start()
        threading.Thread(target=fake_server.serve_forever, name="fake-policy-server", daemon=True).start()
        server_host, server_port = "127.0.0.1", port
        log.info("fake policy server (hold + slow circle) on port %d", port)
    else:
        server_host, port_txt = args.server.rsplit(":", 1)
        server_port = int(port_txt)
    client = PolicyClient(server_host, server_port, jpeg_quality=args.jpeg_quality, plan_timeout_s=args.plan_timeout)
    log.info("connecting to the policy server at %s:%d ...", server_host, server_port)
    info = client.connect()
    rate = float(args.rate or info["policy_fps"])
    exec_steps = int(args.exec_steps or info["n_action_steps"])
    zero_state = tuple(info.get("zero_state_indices") or REACHY2_ZERO_STATE_INDICES)
    info_brief = {k: v for k, v in info.items() if k not in ("start_states", "start_episodes")}  # for logs and JSON outputs
    if info.get("start_states"):
        info_brief["start_poses"] = len(info["start_states"])
    stride = max(1, int(info.get("frame_stride") or 1))  # server-side choice: the tracker gets every stride-th control frame
    if stride > 1:
        log.info("frame stride %d: the tracker receives one frame in %d (%.2f Hz, no drops); the server rescales its frame-counted features", stride, stride, rate / stride)
    queue_required = info.get("observe_mode_required") == "queue"  # a memory stepped on every frame: never drop one
    if queue_required:
        log.info("the policy steps its memory on every frame: frames are queued, never dropped (watch 'frames behind' in the status line)")
    log.info(
        "policy: %s (%s) trained at %.2f Hz, chunk %d/%d steps, %s | executing at %.2f Hz, %d steps per plan",
        info.get("model"), info.get("checkpoint"), info["policy_fps"], info.get("n_action_steps"), info.get("horizon"),
        f"{info.get('num_inference_steps')} {info.get('scheduler')} steps" if info.get("num_inference_steps") else "no diffusion info",
        rate, exec_steps,
    )
    if abs(rate - float(info["policy_fps"])) > 0.05 * float(info["policy_fps"]):
        log.warning("--rate %.2f differs from the training cadence %.2f Hz: the motion plays %.0f%% faster/slower than demonstrated", rate, info["policy_fps"], 100 * (rate / info["policy_fps"] - 1))
    if info.get("image_key") and "torso" not in cameras:
        raise SystemExit(f"the policy needs the torso camera ({info['image_key']}); add torso to --cameras")

    # ------------------------------------------------------------------ start poses / instruction
    reset_root = args.reset_dataset
    if reset_root is None and info.get("dataset_name"):
        reset_root = os.path.join(args.dataset_root_dir, info["dataset_name"])
    poses: Optional[StartPoses] = None
    if args.reset_pose != "none":
        if args.reset_dataset and os.path.isdir(args.reset_dataset):
            poses = StartPoses.from_dataset(args.reset_dataset)
            log.info("start poses: %d demonstration starts from %s (mode %s, noise +-%.1f deg)", len(poses), args.reset_dataset, args.reset_pose, args.reset_noise_deg)
        elif info.get("start_states"):
            poses = StartPoses.from_states(info["start_states"], source=f"server ({info.get('dataset_name')})")
            log.info("start poses: %d demonstration starts sent by the server from its copy of %s (mode %s, noise +-%.1f deg)", len(poses), info.get("dataset_name"), args.reset_pose, args.reset_noise_deg)
        elif reset_root and os.path.isdir(reset_root):
            poses = StartPoses.from_dataset(reset_root)
            log.info("start poses: %d demonstration starts from %s (mode %s, noise +-%.1f deg)", len(poses), reset_root, args.reset_pose, args.reset_noise_deg)
        else:
            log.warning("no start poses (no --reset-dataset, none from the server, %s not found): Enter in IDLE will not move the robot", reset_root or "no dataset name")
    if args.instruction is not None:
        instruction = args.instruction
    elif args.reset_dataset and dataset_instruction(args.reset_dataset):
        instruction = dataset_instruction(args.reset_dataset)
    elif info.get("instruction"):
        instruction = str(info["instruction"])
    else:
        instruction = dataset_instruction(reset_root) if reset_root else ""

    # ------------------------------------------------------------------ env + recorder
    env = Reachy2Env(
        robot, safety=safety, control_rate_hz=rate, dry_run=args.dry_run, camera_fps=30.0, cameras=cameras,
        torso_fit=args.torso_fit, camera_fetchers=args.camera_fetchers, frame_size=(frame_w, frame_h),
    )
    env.start()
    snap = env.observe()
    for side, arm in (("left", snap.left), ("right", snap.right)):
        log.info("%s arm on=%s joints=%s tip=(%.3f, %.3f, %.3f) gripper=%.0f%%", side, arm.is_on, [round(float(q), 1) for q in arm.joints_deg], *arm.ee_pose[:3, 3], arm.gripper_opening_pct)
    if not (snap.left.is_on and snap.right.is_on):
        log.warning("arms are OFF: nothing will move (--turn-on or the dashboard)")

    recorder = None
    frame_builder = None
    tag = str(info.get("checkpoint") or info.get("model") or "policy").replace("/", "_")
    record_name = args.record_name or f"eval_{tag}_{time.strftime('%Y%m%d')}"
    record_dir = os.path.join(args.dataset_root_dir, record_name)
    if args.record:
        from reachy2_teleop.recording import LeRobotRecorder

        cams_available = tuple(k for k in ("head_left", "head_right", "torso") if (("head" in cameras and k.startswith("head")) or (k == "torso" and "torso" in cameras)))
        frame_builder = DatasetFrameBuilder(image_size=(frame_w, frame_h), task_name=args.task_name, instruction=instruction, cameras_available=cams_available)
        session_info = {
            "kind": "policy_evaluation",
            "robot_mode": robot.mode,
            "host": args.host or "fake",
            "dry_run": args.dry_run,
            "control_rate_hz": rate,
            "exec_steps": exec_steps,
            "policy_server": info_brief,
            "speed_limit_pct_requested": None if str(args.speed_limit).lower() == "keep" else int(args.speed_limit),
            "robot_reported_limits": robot.get_limits(),
            "max_ee_speed_mps": safety.max_ee_speed_mps,
            "max_deviation_m": safety.max_deviation_m,
            "reset_dataset": reset_root,
            "reset_pose": args.reset_pose,
            "reset_noise_deg": args.reset_noise_deg,
            "cameras": list(cameras),
            "dataset_image_size": [frame_w, frame_h],
            "task_name": args.task_name,
            "instruction": instruction,
        }
        recorder = LeRobotRecorder(
            repo_id=f"tavis-benchmark/{record_name}", root_dir=record_dir, fps=rate, features=frame_builder.features(),
            description="Reachy 2 policy evaluation rollouts", image_writer_threads=args.image_writer_threads, session_info=session_info,
        )
        log.info("recording rollouts to %s (%d episodes so far)", record_dir, recorder.episodes_saved)
    results_path = args.results or (os.path.join(record_dir, "eval_results.json") if recorder is not None else os.path.join(PROJECT_DIR, "results", f"eval_{tag}_{time.strftime('%Y%m%d_%H%M%S')}.json"))
    results = EvalResults(results_path, header={"policy": info_brief, "server": f"{server_host}:{server_port}", "rate_hz": rate, "exec_steps": exec_steps, "reset_dataset": reset_root, "instruction": instruction, "args": vars(args)})
    results.load_existing()
    log.info("results -> %s (%d episodes already there)", results_path, len(results.episodes))

    streamer = ObservationStreamer(client)
    commands: "collections.deque[str]" = collections.deque()
    start_terminal(commands)
    stop = {"flag": False}

    def on_signal(sig, frame):  # noqa: ARG001
        stop["flag"] = True

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    # ------------------------------------------------------------------ state
    state = IDLE
    chunk: Optional[np.ndarray] = None
    plan_pending: Optional[Any] = None  # PendingPlan while the server computes a chunk
    start_when_saved = False
    watching = False  # --act-after-key: buffering frames, policy not queried yet
    catching_up = False  # --act-after-key: 'g' pressed, waiting for the tracker to process the buffered frames
    acting_started: Optional[float] = None  # when the policy started being queried; --max-episode-s counts from here
    rollout_ticks = 0  # control ticks since the rollout started (frame grid for the stride)
    last_match = ""  # last "hidden -> visible" appearance match reported by the server
    stream_time_offset = 0.0  # seconds excised from the frame timestamps (catch-up gaps of --act-after-key)
    tracker_tick = True  # this tick's frame goes to the tracker
    obs_args: tuple = ()
    k = 0
    stats = RolloutStats()
    ended_at = 0.0
    episode_n = len(results.episodes)
    current_pose = None
    goto_handle: Any = None
    goto_deadline = 0.0
    last_ack: Dict[str, Any] = {}
    rollout_started = 0.0

    use_color = sys.stderr.isatty()  # logging writes to stderr; no escape codes in files/pipes
    colors = {"prompt": "\033[1;33m", "state": "\033[1;36m", "ok": "\033[1;32m", "bad": "\033[1;31m", "dim": "\033[2m"}

    def say(msg: str, kind: str = "state") -> None:
        """Operator-facing line. ``prompt`` = the loop waits for your input (bold yellow), ``state`` = something
        happened (cyan), ``ok``/``bad``/``dim`` = verdicts."""
        if kind == "prompt":
            msg = ">> " + msg
        log.info("%s", f"{colors[kind]}{msg}\033[0m" if use_color else msg)

    def stream_frame() -> None:
        """Send this tick's frame to the tracker (every tick, or one in ``stride`` when the server asked for a stride)."""
        if tracker_tick:
            streamer.submit(*obs_args)

    def begin_reset() -> str:
        nonlocal current_pose, goto_handle, goto_deadline
        env.reset_arm_stream("left")
        env.reset_arm_stream("right")
        if poses is None:
            say("no start poses: READY from the current posture. Enter starts the rollout", "prompt")
            return READY
        current_pose = poses.pick(args.reset_pose, rng, args.reset_noise_deg)
        say(f"reset to start pose ({current_pose.describe()}) in {args.reset_duration:.1f} s")
        if args.dry_run:
            say("dry run: not moving. READY: Enter = start the rollout", "prompt")
            return READY
        goto_handle = robot.goto_joints({"left": current_pose.left, "right": current_pose.right}, current_pose.neck, args.reset_duration)
        for side, pct in zip(("left", "right"), current_pose.grippers):
            robot.set_gripper_opening(side, pct)
        goto_deadline = time.monotonic() + args.reset_duration + 3.0
        return RESETTING

    def begin_rollout() -> str:
        nonlocal chunk, k, stats, last_ack, rollout_started, plan_pending, start_when_saved, watching, catching_up, acting_started, rollout_ticks, stream_time_offset
        start_when_saved = False
        rollout_ticks = 0
        stream_time_offset = 0.0
        if recorder is not None and recorder.saving:
            say("the previous episode is still being saved: the rollout starts as soon as it is done")
            start_when_saved = True
            return READY
        ds_index = recorder.episodes_saved if recorder is not None else None
        try:
            client.reset(episode_n, meta={"dataset_episode_index": ds_index, "instruction": instruction})
        except (PolicyLinkError, PolicyServerError) as e:
            log.error("policy server reset failed: %s", e)
            return READY
        streamer.reset_stats()
        watching, catching_up = bool(args.act_after_key), False
        streamer.set_mode("queue" if (watching or stride > 1 or queue_required) else "latest")  # no drops when the grid or the policy's memory is the cadence
        streamer.set_active(True)
        if recorder is not None:
            recorder.start_episode()
        chunk, k, last_ack, plan_pending = None, 0, {}, None
        stats = RolloutStats()
        rollout_started = time.monotonic()
        acting_started = None if watching else rollout_started
        if watching:
            say(f"ROLLOUT episode {episode_n} started: WATCHING, every frame goes to the tracker; g = scene is final, Enter = stop", "ok")
        else:
            say(f"ROLLOUT episode {episode_n} started (Enter stops)", "ok")
        return ROLLOUT

    def end_rollout(reason: str, snap_now) -> str:
        nonlocal ended_at, plan_pending
        plan_pending = None  # a chunk still being computed is ignored when it arrives
        try:
            env.step(RobotAction(freeze=("left", "right")), snapshot=snap_now)
        except Exception as e:  # noqa: BLE001
            log.error("freeze failed: %r", e)
        streamer.set_active(False)
        streamer.idle(2.0)
        try:
            client.episode_end(episode_n, meta={"reason": reason})  # the server flushes its per-episode outputs (token video)
        except (PolicyLinkError, PolicyServerError) as e:
            log.warning("episode_end not acknowledged by the server: %s", e)
        if recorder is not None:
            recorder.stop_episode()
        stats.stop_reason = reason
        ended_at = time.time()
        s = stats.summary(ended_at, streamer)
        say(
            f"episode {episode_n} stopped ({reason}): {s['length_steps']} steps in {s['length_s']} s, {s['control_hz']} Hz while acting, "
            f"{s['plans']} plans (mean {s['plan_ms_mean']} ms, {s['plan_wait_s_total']} s waiting), "
            f"tracker saw {s['observe_sent']} + {s['plans']} frames ({s['observe_hz']} Hz), {s['observe_dropped']} dropped"
        )
        say("result?  s = success | f = fail | d = discard  (+ optional note), then Enter; the reset follows at once", "prompt")
        return JUDGE

    def finish_episode(verdict: str, note: str) -> str:
        nonlocal episode_n
        entry: Dict[str, Any] = {
            "episode": episode_n,
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stats.started_at)),
            "success": {"s": True, "f": False, "d": None}[verdict],
            "note": note,
            "start_pose_episode": None if current_pose is None else current_pose.episode,
            "dataset_episode_index": None,
            **stats.summary(ended_at, streamer),
        }
        if recorder is not None:
            if verdict == "d":
                recorder.discard_episode()
            else:
                entry["dataset_episode_index"] = recorder.episodes_saved
                recorder.save_episode()
        results.add(entry)
        episode_n += 1
        summ = results.summary()
        word, kind = {"s": ("SUCCESS", "ok"), "f": ("FAIL", "bad"), "d": ("DISCARDED", "dim")}[verdict]
        say(f"{word} | running success rate {summ['success_rate']} ({summ['n_successful']}/{summ['n_episodes']})", kind)
        return begin_reset()  # straight into the next start pose; no idle step

    say("IDLE: Enter = move to a start pose | q = quit", "prompt")
    period = 1.0 / rate
    next_t = time.monotonic()
    last_print = time.monotonic()
    loop_iters = 0
    try:
        while not stop["flag"]:
            now = time.monotonic()
            if now < next_t:
                time.sleep(min(next_t - now, 0.005))
                continue
            next_t += period
            if next_t < now:
                next_t = now
            loop_iters += 1

            snap = env.observe()
            torso, _ = env.get_frames("torso")
            frame = torso[0] if torso is not None else None
            cmd = commands.popleft() if commands else None
            if cmd is not None and cmd.lower() in ("q", "quit", "exit"):
                break

            if state == IDLE:
                if cmd == "":
                    state = begin_reset()
                elif cmd:
                    say("IDLE: Enter = reset to a start pose | q = quit", "prompt")
            elif state == RESETTING:
                if robot.goto_finished(goto_handle) or time.monotonic() > goto_deadline:
                    if time.monotonic() > goto_deadline:
                        log.warning("reset motion did not report completion in time")
                    state = READY
                    say("READY: set up the scene, then Enter = start the rollout (the policy acts at once) | r = another start pose", "prompt")
            elif state == READY:
                if cmd == "" or (start_when_saved and not (recorder is not None and recorder.saving)):
                    state = begin_rollout()
                elif cmd == "r":
                    state = begin_reset()
                elif cmd:
                    say("READY: Enter = start | r = re-reset | q = quit", "prompt")
            elif state == ROLLOUT:
                rollout_ticks += 1
                tracker_tick = (rollout_ticks - 1) % stride == 0
                reason = None
                if cmd == "":
                    reason = "operator"
                elif acting_started is not None and time.monotonic() - acting_started > args.max_episode_s:
                    reason = f"timeout {args.max_episode_s:.0f} s of acting"
                elif time.monotonic() - rollout_started > 10 * 60:
                    reason = "timeout 10 min (watching / catching up included)"
                elif streamer.error is not None:
                    reason = f"policy link: {streamer.error}"
                elif client.error is not None:
                    reason = f"policy link: {client.error}"
                elif plan_pending is not None and time.monotonic() - plan_pending.sent_at > args.plan_timeout:
                    reason = f"plan timeout {args.plan_timeout:.0f} s"
                if reason is not None:
                    state = end_rollout(reason, snap)
                    continue
                # frame timestamps for the server: wall clock minus the catch-up gaps of --act-after-key, so that a
                # time-based tracker memory sees the frames as one continuous stream (as in training), not a scene that
                # stood still for the 30 s our perception needed to catch up
                obs_args = (policy_state(snap, zero_state), frame, eef_dict(snap), time.time() - stream_time_offset, {"episode": episode_n, "step": stats.steps})
                hold_frame = (snap, RobotAction(), StepResult(snapshot=snap), {"torso": frame})  # "hold at the measured pose"
                if watching:
                    # watch-then-act: every frame is buffered for the tracker (training cadence, no drops) and the policy
                    # is not queried; 'g' ends the watch, the backlog is processed, then the first plan is requested
                    if cmd == "g" and not catching_up:
                        catching_up = True
                        stats.watch_s = time.monotonic() - rollout_started
                        per_frame = np.mean(streamer.rtt_ms[-20:]) / 1000 if streamer.rtt_ms else 0.2
                        say(f"go: {streamer.backlog} buffered frames still to be processed by the tracker, about {streamer.backlog * per_frame:.0f} s ...", "state")
                    if catching_up:
                        if streamer.backlog == 0:  # no new frames while draining: the scene is final
                            watching = catching_up = False
                            streamer.set_mode("queue" if (stride > 1 or queue_required) else "latest")
                            stats.catchup_s = time.monotonic() - rollout_started - stats.watch_s
                            stream_time_offset += stats.catchup_s  # the frames resume where the buffered ones stopped
                            acting_started = time.monotonic()
                            say(f"tracker caught up after {stats.catchup_s:.1f} s: the policy acts now (Enter stops)", "ok")
                    else:
                        stats.watch_frames += 1
                        stream_frame()
                    if watching:
                        if recorder is not None and frame_builder is not None:
                            recorder.add_frame(frame_builder.build(*hold_frame))
                        continue
                if plan_pending is not None:
                    if not plan_pending.done():
                        # the model is thinking: the robot holds its last goal, the tracker keeps receiving frames and
                        # the dataset keeps the true timeline
                        stats.wait_frames += 1
                        stream_frame()
                        if recorder is not None and frame_builder is not None:
                            recorder.add_frame(frame_builder.build(*hold_frame))
                        continue
                    try:
                        chunk, reply = plan_pending.result(0)
                    except (PolicyLinkError, PolicyServerError) as e:
                        log.error("plan failed: %s", e)
                        state = end_rollout(f"plan failed: {e}", snap)
                        continue
                    dt_plan = time.monotonic() - plan_pending.sent_at
                    plan_pending = None
                    stats.plan_ms.append(1000 * dt_plan)
                    stats.plan_wall_s += dt_plan
                    for key in ("inference_ms", "prepare_ms"):
                        if reply.get(key) is not None:
                            getattr(stats, key).append(float(reply[key]))
                    last_ack = reply
                    k = 0
                    next_t = time.monotonic() + period  # first action now (below), the next one a period later
                    if chunk.ndim != 2 or chunk.shape[0] == 0:
                        state = end_rollout(f"bad chunk shape {chunk.shape}", snap)
                        continue
                elif chunk is None or k >= exec_steps:
                    if frame is None and info.get("image_key"):
                        if stats.steps == 0:
                            log.warning("waiting for the first camera frame ...")
                        continue
                    if not tracker_tick:  # stride mode: the plan frame must sit on the tracker's frame grid; hold until then
                        if recorder is not None and frame_builder is not None:
                            recorder.add_frame(frame_builder.build(*hold_frame))
                        continue
                    try:
                        plan_pending = client.plan_async(*obs_args)  # this frame goes with the request
                    except PolicyLinkError as e:
                        state = end_rollout(f"plan failed: {e}", snap)
                        continue
                    stats.plans += 1
                    if recorder is not None and frame_builder is not None:
                        recorder.add_frame(frame_builder.build(*hold_frame))
                    continue
                action_vec = chunk[min(k, chunk.shape[0] - 1)]
                k += 1
                action, warns = policy_action_to_robot_action(action_vec, snap)
                if warns:
                    stats.invalid_actions += 1
                    if stats.invalid_actions in (1, 10, 100):
                        log.warning("%s", "; ".join(warns))
                result = env.step(action, snapshot=snap)
                stats.steps += 1
                for side in ("left", "right"):
                    rep = result.arm(side)
                    stats.leashed += int(rep.leashed)
                    stats.at_boundary += int(rep.at_boundary)
                    stats.ik_failures += int(not rep.ik_ok or rep.rejected_joint_jump)
                    stats.joint_slewed += int(rep.joint_slewed)
                if recorder is not None and frame_builder is not None:
                    recorder.add_frame(frame_builder.build(snap, action, result, {"torso": frame}))
                if result.left.deviation_exceeded or result.right.deviation_exceeded:
                    msg = result.left.message or result.right.message
                    if args.dry_run:  # nothing is sent, so the hands never follow: expected, keep watching the policy
                        stats.dry_run_stalls += 1
                        if stats.dry_run_stalls == 1:
                            log.warning("dry run: %s (expected: no command is sent); the rollout continues", msg)
                    else:
                        state = end_rollout(f"safety: {msg}", snap)
                        continue
                stream_frame()
                if streamer.last_ack:
                    last_ack = streamer.last_ack
                match = str(last_ack.get("match", ""))
                if match != last_match:  # a hidden object's appearance now points at another visible one: say so on its own line
                    last_match = match
                    if match:
                        say(f"tokens: hidden -> closest visible by appearance: {match}", "state")
            elif state == JUDGE:
                if cmd:
                    verdict, _, note = cmd.partition(" ")
                    verdict = verdict.lower()
                    if verdict in ("s", "f", "d"):
                        state = finish_episode(verdict, note.strip())
                    else:
                        say("s = success | f = fail | d = discard (+ optional note)", "prompt")
                elif cmd == "":
                    say("s = success | f = fail | d = discard (+ optional note)", "prompt")

            if now - last_print > 1.0:
                hz = loop_iters / (now - last_print)
                last_print = now
                loop_iters = 0
                if state == ROLLOUT:
                    dev = {s: result.arm(s).deviation_m * 100 for s in ("left", "right")} if stats.steps else {"left": 0.0, "right": 0.0}
                    extras = " ".join(f"{k_}={v}" for k_, v in last_ack.items() if k_ not in ("type", "ms", "seq", "prepare_ms", "inference_ms"))
                    srv = f"{np.mean(streamer.server_ms[-10:]):.0f}" if streamer.server_ms else "-"
                    if catching_up:
                        phase = f"CATCHING UP ({streamer.backlog} frames left)"
                    elif watching:
                        phase = f"WATCHING (g = go; tracker {streamer.backlog} frames behind)"
                    else:
                        phase = "PLANNING" if plan_pending is not None else "acting  "
                    if stride > 1 or queue_required:
                        phase += f" | {'stride ' + str(stride) + ', ' if stride > 1 else ''}tracker {streamer.backlog} frames behind"
                        if streamer.backlog > 4:
                            log.warning("the policy's perception does not keep up (%d frames behind): %s", streamer.backlog, "raise --frame-stride on the server" if stride > 1 else "it steps its memory on every frame and falls behind real time")
                    log.info(
                        "ROLLOUT ep %d %5.1f s %s | %4.1f Hz | chunk %d/%d plans %d (%s ms) | tracker %d frames, %d dropped, %s ms/frame | lag L %.1f R %.1f cm | %s",
                        episode_n, time.monotonic() - rollout_started, phase, hz, k, exec_steps, stats.plans,
                        f"{stats.plan_ms[-1]:.0f}" if stats.plan_ms else "-", streamer.sent + stats.plans, streamer.dropped, srv, dev["left"], dev["right"], extras,
                    )
                elif args.debug:
                    log.debug("%s | loop %.1f Hz%s", state, hz, " | SAVING" if recorder is not None and recorder.saving else "")
                if recorder is not None:
                    res = recorder.pop_save_result()
                    if res is not None:
                        (log.info if res[0] else log.error)("%s", res[1])
    finally:
        log.info("shutting down ...")
        if state == ROLLOUT:
            try:
                env.step(RobotAction(freeze=("left", "right")))
                log.info("arms frozen in place")
            except Exception as e:  # noqa: BLE001
                log.error("freeze failed: %r", e)
            if recorder is not None:
                recorder.stop_episode()
        streamer.set_active(False)
        streamer.close()
        if recorder is not None:
            log.info("finalizing dataset ...")
            try:
                recorder.finalize()
            except Exception as e:  # noqa: BLE001
                log.error("dataset finalize failed: %r", e)
        results.write()
        summ = results.summary()
        log.info("results: %s -> success rate %s (%s/%s), %s discarded", results_path, summ["success_rate"], summ["n_successful"], summ["n_episodes"], summ["n_discarded"])
        env.stop()
        client.close()
        if fake_server is not None:
            fake_server.stop()
        if args.exit == "off-smooth" and not args.dry_run:
            log.warning("turn_off_smoothly: moving the arms to the hanging posture, then compliant ...")
            try:
                robot.turn_off_smoothly()
            except Exception as e:  # noqa: BLE001
                log.error("turn_off_smoothly failed: %r", e)
        else:
            log.info("the robot's motors were left ON")
        try:
            robot.disconnect()
        except Exception as e:  # noqa: BLE001
            log.warning("disconnect: %r", e)
        log.info("done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
