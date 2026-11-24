#!/usr/bin/env python3
"""Teleoperate a Reachy 2 (real, Pollen simulator, or in-process fake) from a Meta Quest.

Headset side (TAVIS Quest app, once per session):

    bash scripts/start_quest.sh        # adb port forwards + (re)start the app

Host side:

    # 1) offline rehearsal with the in-process fake robot + headset
    python scripts/teleop_reachy2.py --fake --dataset-name fake_test

    # 2) real robot, first contact: everything computed and displayed, nothing sent
    python scripts/teleop_reachy2.py --host 10.0.42.100 --dry-run --no-record

    # 3) real robot, live, conservative, recording to datasets/<name>
    python scripts/teleop_reachy2.py --host 10.0.42.100 --speed-limit 25 --dataset-name reachy2_pick

Terminal commands while running (type + Enter): stop, align, head, base, quit.

Stop with Ctrl+C: the arms are frozen where they are and left ON (a compliant
Reachy arm falls, so this script never turns motors off), and the dataset is
finalized (like TAVIS: killing the process any other way corrupts it).
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# The control loop shares the interpreter with ~20 threads (camera pollers, PNG writers, headset stream, the
# SDK's 100 Hz state stream). Python's default 5 ms GIL switch interval means the loop waits up to 5 ms every
# time one of them holds the GIL; 1 ms keeps the hand-off latency small at negligible switching cost.
sys.setswitchinterval(0.001)

import cv2  # noqa: E402

# OpenCV parallelises resize/decode over a pool of as many threads as there are CPUs, from *every* thread that
# calls it (camera pollers, PNG writers): a dozen worker threads times a dozen OpenCV threads oversubscribes
# the machine and slows the control thread down. Our own threads are the parallelism; OpenCV stays serial.
cv2.setNumThreads(1)

from reachy2_teleop import cpu_affinity  # noqa: E402

from reachy2_teleop.calibration import DEFAULT_CALIB_PATH, Calibration  # noqa: E402
from reachy2_teleop.quest_stream import FrameBuffer, QuestLink, quest_pose_template  # noqa: E402
from reachy2_teleop.recording import DatasetFrameBuilder, expand_cameras  # noqa: E402
from reachy2_teleop.profiling import LoopProfiler, ProfileWriter  # noqa: E402
from reachy2_teleop.robot_env import Reachy2Env, RobotAction  # noqa: E402
from reachy2_teleop.safety import SafetyConfig  # noqa: E402
from reachy2_teleop.teleop_controller import QuestTeleopController, TeleopState  # noqa: E402

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--host", help="robot IP/hostname")
    src.add_argument("--fake", action="store_true", help="in-process fake robot (no hardware)")

    g = p.add_argument_group("robot")
    g.add_argument("--dry-run", action="store_true", help="never send commands; compute and display everything")
    g.add_argument("--turn-on", action="store_true", help="turn the robot's motors on at start (arms become stiff where they are)")
    g.add_argument("--exit", choices=["leave-on", "off-smooth"], default="leave-on", help="at shutdown: leave motors on (default) or SDK turn_off_smoothly (MOVES the arms to the hanging posture, then compliant)")
    g.add_argument("--speed-limit", default="50", help="arm+head motor speed limit in %% of max, set at start (default 50; 'keep' leaves the robot's current setting; the SDK's turn_on leaves 25)")
    g.add_argument("--torque-limit", type=int, default=None, help="set arm torque limit in %% of max at start")
    g.add_argument("--rate", type=float, default=30.0, help="control loop rate in Hz (default 30)")
    g.add_argument("--robot-ik", action="store_true", help="use the robot's FK/IK services (~15 ms gRPC call each) instead of the local model validated at connect")
    g.add_argument("--no-head", action="store_true", help="start with head tracking off (toggle with a long X press)")
    g.add_argument("--base", action="store_true", help="enable mobile-base control with the thumbsticks (off by default)")
    g.add_argument("--base-max-speed", type=float, default=None, help="m/s cap for the base (default 0.5, Pollen's documented value)")
    g.add_argument("--base-max-rot", type=float, default=None, help="deg/s cap for the base rotation (default 45)")
    g.add_argument("--base-min-speed", type=float, default=None, help="m/s floor: any stick deflection commands at least this (default 0.4: the open-loop wheels do not move below ~0.4 m/s; 0 disables)")
    g.add_argument("--base-min-rot", type=float, default=None, help="deg/s floor for rotation (default 0)")
    g.add_argument("--base-control-mode", choices=["keep", "pid", "open_loop"], default="keep", help="wheel control mode set at start (pid = closed-loop wheel speed, needed for slow velocity commands)")
    g.add_argument("--lidar-distances", default=None, metavar="SLOW,CRIT", help="temporarily set the base LiDAR safety distances in m (robot defaults 0.70,0.55; restored at exit). Only in a cleared area.")

    g = p.add_argument_group("mapping / safety")
    g.add_argument("--engage-threshold-cm", type=float, default=5.0)
    g.add_argument("--scale", type=float, default=None, help="Quest->robot position scale (default: from calibration file or 1.0)")
    g.add_argument("--calib-file", default=DEFAULT_CALIB_PATH)
    g.add_argument("--max-ee-speed", type=float, default=None, help="m/s slew limit on commanded hand position (default 0.4)")
    g.add_argument("--max-ee-rot-speed", type=float, default=None, help="deg/s slew limit on commanded hand orientation (default 120)")
    g.add_argument("--max-deviation-cm", type=float, default=None, help="leash: the command never leads the measured hand by more (default 15)")
    g.add_argument("--stall-timeout-s", type=float, default=None, help="'robot not following' if the sent pose stays > 5 cm from the hand this long without progress (default 1.5)")
    g.add_argument("--stall-progress-cm", type=float, default=None, help="hand progress below this over the stall window counts as stalled (default 1)")
    g.add_argument("--controller-lost-s", type=float, default=None, help="hold this long when a controller is not tracked before stopping (default 1.5)")

    g = p.add_argument_group("cameras / headset")
    g.add_argument(
        "--cameras",
        default="head,torso",
        help="cameras to acquire and record, comma list of: head (BOTH head cameras: OBS_HEAD and OBS_HEAD_RIGHT), head_left (only the left "
        "head camera is recorded; the headset stays stereo unless --mono, which also stops requesting the right eye), torso (RGB only of the "
        "chest RGB-D camera; its depth image is not recorded). Default head,torso",
    )
    g.add_argument("--torso-fit", choices=["crop", "pad", "none"], default="crop", help="bring the 16:9 torso camera to 4:3 for the headset and the dataset (default crop: centre, same scale as the eyes)")
    g.add_argument("--display-camera", choices=["head", "torso", "auto"], default="auto", help="what the headset shows, independent of what is recorded: head or torso is acquired for the headset even if it is not in --cameras (auto only uses the cameras in --cameras); auto = torso cam while head tracking is off. 'torso' also keeps head tracking OFF for the whole run (the operator cannot see through the head cameras, so the head must not follow the headset)")
    g.add_argument("--no-quest", action="store_true", help="run without a headset (idle poses; for smoke tests)")
    g.add_argument("--quest-host", default="127.0.0.1")
    g.add_argument("--video-port", type=int, default=9500)
    g.add_argument("--pose-port", type=int, default=9501)
    g.add_argument("--frame-size", default="640x480", help="WxH of the frames streamed to the headset")
    g.add_argument("--jpeg-quality", type=int, default=80)
    g.add_argument("--mono", action="store_true", help="send only the left head camera to both eyes instead of stereo")
    g.add_argument("--video-fps", type=float, default=30.0)
    g.add_argument("--camera-fetchers", type=int, default=2, help="camera requests kept in flight per source. The robot serves one request in ~45 ms but several at once: 1 caps the torso at ~24 fps and the head at ~20 fps, 2 reaches the sensors' 30 fps (default 2). Each poller is one more thread sharing the interpreter with the control loop; try 1 if the 'prof' line shows the loop waiting")
    g.add_argument("--overlay-inset", type=float, default=0.18, help="fraction of the frame kept free of text on each side (headset edges are hard to read)")
    g.add_argument("--hud-depth-m", type=float, default=0.6, help="depth (m) at which the HUD text appears in the stereo view, so it fuses with the robot's hands and the table rather than at infinity; 0 = no stereo shift")

    g = p.add_argument_group("dataset recording (LeRobot v3, TAVIS buttons: right grip start/stop, A save, B discard)")
    g.add_argument("--dataset-name", default="reachy2_teleop", help="dataset folder name under --dataset-root-dir and repo id suffix")
    g.add_argument("--dataset-repo-id", default=None, help="LeRobot repo id (default tavis-benchmark/<dataset-name>)")
    g.add_argument("--dataset-root-dir", default=os.path.join(PROJECT_DIR, "datasets"))
    g.add_argument("--dataset-description", default="Reachy 2 Quest teleoperation")
    g.add_argument("--task-name", default="reachy2_teleop", help="'task' string stored with every frame")
    g.add_argument("--instruction", default="", help="'language_instruction' stored with every frame")
    g.add_argument("--dataset-image-size", default="640x480", help="WxH of recorded camera images")
    g.add_argument("--no-record", action="store_true", help="disable the episode recorder (no lerobot import)")
    g.add_argument("--record-every", type=int, default=1, metavar="N", help="record one control step out of N: the dataset fps becomes --rate / N (e.g. --rate 30 --record-every 2 controls at 30 Hz and records a 15 fps dataset with half the PNG/encode work; default 1)")
    g.add_argument("--image-writer-threads", type=int, default=4, help="PNG writer threads while recording (default 4; more threads mean more GIL contention with the control loop)")
    g.add_argument("--png-compression", type=int, default=1, help="zlib level of the temporary PNGs lerobot encodes the videos from, 0-9 (default 1). 0 stores them uncompressed: about 4x less CPU per frame for 3x larger temporary files (deleted after encoding); try it when recording three cameras")

    p.add_argument("--debug", action="store_true", help="verbose logging + loop timing statistics (a per-second 'prof' line: stage p50/max ms [cpu ms])")
    p.add_argument("--cpu-pinning", choices=["auto", "off"], default="auto", help="on hybrid CPUs (P + E cores) pin the control thread to the fastest cores and every worker thread to the others (default auto; measured on the robot: 3-camera recording 18 -> 23 Hz, torso-only control-thread CPU 56%% -> 36%%). 'off' leaves scheduling to the OS")
    p.add_argument("--profile-file", default=None, help="per-second loop profile as JSON lines (default: <dataset dir>/loop_profile.jsonl when recording; 'none' disables)")
    return p.parse_args()


def start_terminal_commands(controller, stop_flag, log):
    if not sys.stdin or not sys.stdin.isatty():
        return

    def loop():
        log.info("terminal commands: stop | align | head | base | quit")
        for line in sys.stdin:
            cmd = line.strip().lower()
            if not cmd:
                continue
            if cmd in ("quit", "exit", "q"):
                stop_flag["flag"] = True
                break
            if cmd in ("stop", "align", "head", "base"):
                controller.request(cmd)
            else:
                log.info("unknown command %r (stop | align | head | base | quit)", cmd)

    threading.Thread(target=loop, name="terminal", daemon=True).start()


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("urllib3", "httpx", "httpcore", "huggingface_hub", "filelock", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    log = logging.getLogger("teleop_reachy2")
    pinning = cpu_affinity.plan() if args.cpu_pinning == "auto" else None
    if pinning is not None:
        # every thread created from here on (SDK, gRPC, cameras, PNG writers, headset link) inherits the worker CPUs;
        # the control thread moves to the fast cores right before the loop starts
        if cpu_affinity.pin_workers_now(pinning):
            log.info("CPU pinning: %s", pinning.describe())
        else:
            pinning = None
    elif args.cpu_pinning == "auto":
        log.info("CPU pinning: no hybrid core layout detected, leaving scheduling to the OS")
    frame_w, frame_h = (int(v) for v in args.frame_size.lower().split("x"))
    ds_w, ds_h = (int(v) for v in args.dataset_image_size.lower().split("x"))
    if args.record_every < 1 or abs(args.rate / args.record_every - round(args.rate / args.record_every)) > 1e-9:
        raise SystemExit(f"--record-every {args.record_every} must divide --rate {args.rate:g} into an integer dataset fps")
    dataset_fps = int(round(args.rate / args.record_every))
    cameras = tuple(c.strip() for c in args.cameras.split(",") if c.strip())
    try:
        record_keys = expand_cameras(cameras)  # e.g. ("head_left", "torso")
    except ValueError as e:
        raise SystemExit(f"--cameras: {e}") from None
    # head_left records one eye; the operator still gets the stereo view unless --mono, where the right eye has no use at all
    env_cameras = tuple("head" if c == "head_left" and not args.mono else c for c in cameras)
    # the camera the operator asked to see is acquired for the headset even when it is not recorded
    display_only = None
    if args.display_camera == "head" and not any(c in ("head", "head_left") for c in cameras):
        display_only = "head_left" if args.mono else "head"
    elif args.display_camera == "torso" and "torso" not in cameras:
        display_only = "torso"
    if display_only:
        env_cameras += (display_only,)

    safety = SafetyConfig(engage_threshold_m=args.engage_threshold_cm / 100.0)
    if args.max_ee_speed is not None:
        safety.max_ee_speed_mps = args.max_ee_speed
    if args.max_ee_rot_speed is not None:
        safety.max_ee_rot_speed_dps = args.max_ee_rot_speed
    if args.max_deviation_cm is not None:
        safety.max_deviation_m = args.max_deviation_cm / 100.0
    if args.stall_timeout_s is not None:
        safety.stall_timeout_s = args.stall_timeout_s
    if args.stall_progress_cm is not None:
        safety.stall_min_progress_m = args.stall_progress_cm / 100.0
    if args.controller_lost_s is not None:
        safety.controller_lost_hold_s = args.controller_lost_s
    if args.base_max_speed is not None:
        safety.base_max_lin_mps = args.base_max_speed
    if args.base_max_rot is not None:
        safety.base_max_rot_dps = args.base_max_rot
    if args.base_min_speed is not None:
        safety.base_min_lin_mps = args.base_min_speed
    if args.base_min_rot is not None:
        safety.base_min_rot_dps = args.base_min_rot

    # ---------------------------------------------------------------- robot
    if args.fake:
        from reachy2_teleop.fake_reachy import FakeReachy

        robot = FakeReachy(camera_size=(frame_w, frame_h))
    else:
        from reachy2_teleop.robot_interface import Reachy2SDKRobot

        lidar = None
        if args.lidar_distances:
            slow, crit = (float(v) for v in args.lidar_distances.split(","))
            if crit < 0.2 or slow < crit:
                raise SystemExit("--lidar-distances: need SLOW >= CRIT >= 0.2 m")
            lidar = (slow, crit)
        robot = Reachy2SDKRobot(
            args.host,
            local_fk=not args.robot_ik,
            local_ik=not args.robot_ik,
            base_control_mode=None if args.base_control_mode == "keep" else args.base_control_mode,
            lidar_distances=lidar,
        )
    log.info("connecting to robot ...")
    robot.connect()
    log.info("robot: %s", robot.describe())
    if robot.mode == "REAL" and not args.dry_run:
        log.warning("REAL ROBOT and commands are LIVE. Keep a hand on the emergency stop.")
    if args.turn_on and not args.dry_run:
        log.info("turning motors on ...")
        if not robot.turn_on():
            log.error("could not turn all parts on; continuing (commands to parts that are off are not sent)")
    if str(args.speed_limit).lower() != "keep" and not args.dry_run:
        robot.set_speed_limits(int(args.speed_limit))
        log.info("speed limit set to %d%%", int(args.speed_limit))
    if args.torque_limit is not None and not args.dry_run:
        robot.set_torque_limits(args.torque_limit)
        log.info("torque limit set to %d%%", args.torque_limit)
    for k, v in robot.get_limits().items():
        log.info("limit %s = %s", k, v)

    # the camera threads deliver frames already at the headset size; keep --dataset-image-size equal to
    # --frame-size (the default) so the dataset takes the same frames without a second resize
    if (frame_w, frame_h) != (ds_w, ds_h):
        log.warning("--frame-size %dx%d differs from --dataset-image-size %dx%d: dataset frames are resized again from the headset-size frames", frame_w, frame_h, ds_w, ds_h)
    env = Reachy2Env(
        robot,
        safety=safety,
        control_rate_hz=args.rate,
        dry_run=args.dry_run,
        camera_fps=args.video_fps,
        cameras=env_cameras,
        torso_fit=args.torso_fit,
        camera_fetchers=args.camera_fetchers,
        frame_size=(frame_w, frame_h),
    )
    snap = env.observe()
    for side, arm in (("left", snap.left), ("right", snap.right)):
        p = arm.ee_pose[:3, 3]
        log.info("%s arm on=%s joints=%s tip=(%.3f, %.3f, %.3f) gripper=%.0f%%", side, arm.is_on, [round(float(q), 1) for q in arm.joints_deg], *p, arm.gripper_opening_pct)
    log.info("neck rpy=%s head on=%s", [round(float(v), 1) for v in snap.neck_rpy_deg], snap.head_is_on)
    log.info("mobile base present=%s on=%s odom=%s (stick control %s)", snap.base.present, snap.base.is_on, snap.base.odom.round(3).tolist(), "ENABLED" if args.base else "off")
    if not (snap.left.is_on and snap.right.is_on):
        log.warning("arms are OFF: nothing will move (pass --turn-on, or turn them on from the dashboard)")
    if args.base and not snap.base.present:
        log.warning("--base given but the robot reports no mobile base")
    if args.base and snap.base.present:
        log.warning(
            "base control ON: any stick deflection moves the base at %.2f-%.2f m/s (open-loop wheels do not move slower). Make sure there is room.",
            safety.base_min_lin_mps, safety.base_max_lin_mps,
        )

    calib = Calibration.load(args.calib_file, scale_override=args.scale)
    log.info("calibration: scale=%.3f offset=%s (%s)", calib.scale, [round(v, 3) for v in calib.offset], calib.source)

    controller = QuestTeleopController(
        env,
        calib,
        safety=safety,
        head_tracking=not args.no_head and args.display_camera != "torso",
        calib_path=args.calib_file,
        recorder=None,  # attached below, once the headset is connected (a failed connection must not create a dataset)
        display_camera=args.display_camera,
        base_enabled=args.base,
        overlay_size=(frame_w, frame_h),
        overlay_inset=args.overlay_inset,
        hud_depth_m=args.hud_depth_m,
    )

    # ---------------------------------------------------------------- headset
    frames_out = FrameBuffer()
    link = None
    if args.no_quest:
        idle = quest_pose_template()
        pose_source = lambda: (idle, 0.0)  # noqa: E731
        log.info("--no-quest: using an idle synthetic headset pose (no buttons, no motion)")
    else:
        link = QuestLink(
            frames_out,
            host=args.quest_host,
            video_port=args.video_port,
            pose_port=args.pose_port,
            frame_width=frame_w,
            frame_height=frame_h,
            jpeg_quality=args.jpeg_quality,
            max_video_fps=args.video_fps,
        )
        log.info("connecting to the Quest app on %s:%d/%d (did you run `adb forward`?) ...", args.quest_host, args.video_port, args.pose_port)
        link.connect()
        link.start()
        pose_source = link.get_latest_pose
        log.info("Quest connected")

    env.start()
    log.info("cameras active: %s; headset view: %s", env.active_cameras, args.display_camera)
    if display_only:
        log.info("--display-camera %s is not in --cameras: acquired for the headset only, not recorded", args.display_camera)
    if "head" not in env.active_cameras and args.display_camera != "torso":
        log.warning("no head camera is acquired: the headset shows the torso camera although --display-camera is %s", args.display_camera)
    # a camera the robot does not serve (e.g. the head camera not initialised on the robot) must not go unnoticed
    cam_deadline = time.monotonic() + 3.0
    silent = list(env.active_cameras)
    while silent and time.monotonic() < cam_deadline:
        silent = [c for c in silent if env.get_frames(c)[0] is None]
        time.sleep(0.05)
    for c in silent:
        log.error("the robot delivers NO FRAMES from the %s camera (not initialised on the robot? check its dashboard / restart its camera service)", c)
    if silent:
        controller._say(f"NO FRAMES from the {' and '.join(silent)} camera(s) - see the terminal", (0, 0, 255), 15.0)

    # ---------------------------------------------------------------- dataset (TAVIS / LeRobot)
    recorder = None
    frame_builder = None
    if not args.no_record:
        from reachy2_teleop.recording import LeRobotRecorder

        frame_builder = DatasetFrameBuilder(image_size=(ds_w, ds_h), task_name=args.task_name, instruction=args.instruction, cameras_available=record_keys)
        repo_id = args.dataset_repo_id or f"tavis-benchmark/{args.dataset_name}"
        try:
            import reachy2_sdk

            sdk_version = getattr(reachy2_sdk, "__version__", "?")
        except Exception:  # noqa: BLE001
            sdk_version = "not installed"
        session_info = {
            "robot_mode": robot.mode,
            "host": args.host or "fake",
            "dry_run": args.dry_run,
            "control_rate_hz": args.rate,
            "speed_limit_pct_requested": None if str(args.speed_limit).lower() == "keep" else int(args.speed_limit),
            "torque_limit_pct_requested": args.torque_limit,
            "robot_reported_limits": robot.get_limits(),
            "max_ee_speed_mps": safety.max_ee_speed_mps,
            "max_ee_rot_speed_dps": safety.max_ee_rot_speed_dps,
            "max_deviation_m": safety.max_deviation_m,
            "max_joint_step_deg": safety.max_joint_step_deg,
            "engage_threshold_m": safety.engage_threshold_m,
            "quest_scale": calib.scale,
            "quest_offset": calib.offset,
            "base_enabled": args.base,
            "base_control_mode": args.base_control_mode,
            "lidar_distances": args.lidar_distances,
            "base_max_lin_mps": safety.base_max_lin_mps,
            "base_max_rot_dps": safety.base_max_rot_dps,
            "base_min_lin_mps": safety.base_min_lin_mps,
            "base_min_rot_dps": safety.base_min_rot_dps,
            "cameras": list(cameras),
            "recorded_streams": list(record_keys),
            "camera_fetchers": args.camera_fetchers,
            "image_writer_threads": args.image_writer_threads,
            "png_compression": args.png_compression,
            "cpu_pinning": pinning.describe() if pinning is not None else "off",
            "dataset_image_size": [ds_w, ds_h],
            "record_every": args.record_every,
            "dataset_fps": dataset_fps,
            "task_name": args.task_name,
            "instruction": args.instruction,
            "reachy2_sdk_version": sdk_version,
        }
        recorder = LeRobotRecorder(
            repo_id=repo_id,
            root_dir=os.path.join(args.dataset_root_dir, args.dataset_name),
            fps=dataset_fps,
            features=frame_builder.features(),
            description=args.dataset_description,
            image_writer_threads=args.image_writer_threads,
            png_compression=args.png_compression,
            worker_cpus=cpu_affinity.cpus_of_plan(pinning),
            session_info=session_info,
        )
        log.info("dataset %s at %s (%d episodes so far); features: %s", repo_id, recorder.root_dir, recorder.episodes_saved, sorted(frame_builder.features().keys()))

    controller.recorder = recorder

    profile_path = args.profile_file
    if profile_path is None and recorder is not None:
        profile_path = os.path.join(recorder.root_dir, "loop_profile.jsonl")
    if profile_path is not None and profile_path.lower() == "none":
        profile_path = None
    profile_writer = ProfileWriter(profile_path)
    if profile_path is not None:
        log.info("loop profile (1 JSON line per second) appended to %s", profile_path)
    prof = LoopProfiler()

    stop = {"flag": False}

    def on_signal(sig, frame):  # noqa: ARG001
        stop["flag"] = True

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    start_terminal_commands(controller, stop, log)

    # ---------------------------------------------------------------- loop
    cam_watch = {c: {"seq": 0, "t": time.monotonic(), "frozen": False, "next_say": 0.0} for c in env.active_cameras}
    period = 1.0 / args.rate
    next_t = time.monotonic()
    last_result = None
    last_print = 0.0
    lateness, step_times, obs_times = [], [], []
    iters = 0
    loop_i = 0  # never reset: selects the control steps that are recorded (--record-every)
    slow_warned = False
    if pinning is not None:
        cpu_affinity.pin_control_now(pinning)  # all worker threads exist now: the control thread takes the fast cores
    if recorder is not None:
        log.info("recording 1 control step in %d: dataset fps %d (control %.0f Hz)", args.record_every, dataset_fps, args.rate)
    log.info("running at %.0f Hz. Ctrl+C to stop.", args.rate)
    env.pop_camera_stats()  # profiling windows start with the loop, not with the camera threads
    try:
        while not stop["flag"]:
            now = time.monotonic()
            if now < next_t:
                time.sleep(min(next_t - now, 0.005))
                continue
            lateness.append(now - next_t)
            next_t += period
            if next_t < now:  # cannot keep up: run back-to-back, never accumulate a backlog
                next_t = now
            prof.begin_iteration()

            quest, age = pose_source()
            prof.stage("pose")
            t_obs = time.monotonic()
            snap = env.observe()
            obs_times.append(time.monotonic() - t_obs)
            prof.stage("observe")
            action = controller.compute_action(quest, age, snap, last_result)
            prof.stage("action")
            last_result = env.step(action, snapshot=snap)
            step_times.append(last_result.step_time_s)
            prof.stage("step")
            prof.add("ik_wait", last_result.ik_wait_s)
            prof.add("rpc", last_result.rpc_s)
            iters += 1

            head_frames, head_seq = env.get_frames("head")
            torso_frame, torso_seq = env.get_frames("torso")
            # a camera that stops delivering (e.g. the head camera dropping off USB on the robot) leaves its last
            # frame on screen: tell the operator instead of showing a frozen picture as if it were live
            t_now = time.monotonic()
            for cam_name, cam_seq in (("head", head_seq), ("torso", torso_seq)):
                if cam_name not in cam_watch:
                    continue
                w = cam_watch[cam_name]
                if cam_seq != w["seq"]:
                    if w["frozen"]:
                        log.info("%s camera is delivering frames again", cam_name)
                    w.update(seq=cam_seq, t=t_now, frozen=False)
                elif cam_seq > 0 and t_now - w["t"] > 1.0:
                    if not w["frozen"]:
                        log.error("the %s camera STOPPED delivering frames (the robot's camera service lost it?); the picture is frozen", cam_name)
                        w["frozen"] = True
                    if t_now >= w["next_say"]:
                        controller._say(f"{cam_name.upper()} CAMERA FROZEN {t_now - w['t']:.0f} s - no new frames from the robot", (0, 0, 255), 2.0)
                        w["next_say"] = t_now + 3.0
            prof.stage("frames")

            loop_i += 1
            if recorder is not None and recorder.recording and loop_i % args.record_every == 0:
                images = {
                    "head_left": head_frames[0] if head_frames is not None else None,
                    "head_right": head_frames[1] if head_frames is not None else None,
                    "torso": torso_frame[0] if torso_frame is not None else None,
                }
                recorder.add_frame(frame_builder.build(snap, action, last_result, images))
            prof.stage("record")

            # headset view
            if controller.status.display_camera == "torso" and torso_frame is not None:
                fr = (torso_frame[0], None)
            elif head_frames is not None:
                fr = (head_frames[0], None if args.mono else head_frames[1])
            elif torso_frame is not None:
                fr = (torso_frame[0], None)
            else:
                fr = None
            extra = None
            if args.debug and step_times:
                extra = [f"step {1000*step_times[-1]:.1f} ms  late {1000*lateness[-1]:.1f} ms  age {age*1000:.0f} ms"]
            frames_out.publish(controller.render_overlay(fr, snap, extra_lines=extra))
            prof.stage("hud")
            prof.end_iteration()

            if link is not None and not link.is_running:
                log.error("Quest link dropped (%s); stopping", link.error)
                break

            if now - last_print > 1.0:
                achieved_hz = iters / max(now - last_print, 1e-3) if last_print > 0 else float(args.rate)
                last_print = now
                st = controller.status
                d = {s: (f"{t.dist_m*100:.1f}" if t.valid else "--") for s, t in st.targets.items()}
                msg = (
                    f"{controller.state.value:10s} L {d['left']:>5s} cm R {d['right']:>5s} cm | quest age {age*1000:5.0f} ms"
                    f" | {achieved_hz:.0f} Hz | observe {1000*sum(obs_times)/len(obs_times):.0f} ms step {1000*sum(step_times)/len(step_times):.0f} ms"
                )
                if achieved_hz < 0.6 * args.rate and not slow_warned:
                    slow_warned = True
                    log.warning(
                        "control loop runs at %.0f Hz instead of %.0f: the robot backend is slow (lower --rate). "
                        "Slew limits use real time, so motion speed is unaffected.",
                        achieved_hz, args.rate,
                    )
                iters = 0
                if recorder is not None and recorder.recording:
                    msg += f" | REC {recorder.buffered_frames}"
                if recorder is not None and recorder.saving:
                    msg += " | SAVING"
                if link is not None:
                    msg += f" | poses {link.stats['poses_received']} frames {link.stats['video_frames_sent']}"
                if st.message and time.monotonic() < st.message_until:
                    msg += f" | {st.message}"
                log.info(msg)

                # profiling: per-stage timings of the last second, cameras, PNG writer backlog
                summary = prof.summary()
                cams = {}
                for name, (n_frames, fetch_s) in env.pop_camera_stats().items():
                    window = summary["window_s"]
                    cams[name] = {"fps": round(n_frames / window, 1), "fetch_ms": round(1000 * fetch_s / n_frames, 1) if n_frames else None}
                backlog = recorder.image_writer_backlog if recorder is not None else 0
                if args.debug:
                    cam_txt = " ".join(f"{k} {v['fps']:.0f}fps/{v['fetch_ms'] or 0:.0f}ms" for k, v in cams.items())
                    log.info("%s | late %.0f/%.0f ms | cams %s | png backlog %d", LoopProfiler.format_line(summary), 1000 * sum(lateness) / max(len(lateness), 1), 1000 * max(lateness, default=0.0), cam_txt, backlog)
                profile_writer.write(
                    {
                        "t": round(time.time(), 3),
                        "state": controller.state.value,
                        "recording": bool(recorder is not None and recorder.recording),
                        "saving": bool(recorder is not None and recorder.saving),
                        "episodes_saved": recorder.episodes_saved if recorder is not None else None,
                        "quest_age_ms": round(1000 * age, 1),
                        "late_ms_mean": round(1000 * sum(lateness) / max(len(lateness), 1), 2),
                        "late_ms_max": round(1000 * max(lateness, default=0.0), 2),
                        "png_backlog": backlog,
                        "cams": cams,
                        **summary,
                    }
                )
                lateness.clear()
                step_times.clear()
                obs_times.clear()
    finally:
        log.info("shutting down ...")
        if controller.state == TeleopState.ENGAGED:
            try:
                env.step(RobotAction(freeze=("left", "right")))
                log.info("arms frozen in place")
            except Exception as e:  # noqa: BLE001
                log.error("freeze failed: %r", e)
        if recorder is not None:
            log.info("finalizing dataset ...")
            try:
                recorder.finalize()
            except Exception as e:  # noqa: BLE001
                log.error("dataset finalize failed: %r", e)
        env.stop()
        profile_writer.close()
        if link is not None:
            link.close()
        if args.exit == "off-smooth" and not args.dry_run:
            log.warning("turn_off_smoothly: moving the arms to the hanging posture, then compliant ...")
            try:
                ok = robot.turn_off_smoothly()
                log.info("motors off: %s", ok)
            except Exception as e:  # noqa: BLE001
                log.error("turn_off_smoothly failed: %r", e)
        else:
            log.info("the robot's motors were left ON (--exit off-smooth to park and release them)")
        try:
            robot.disconnect()
        except Exception as e:  # noqa: BLE001
            log.warning("disconnect: %r", e)
        log.info("done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
