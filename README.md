# Reachy 2 teleoperation with the TAVIS Quest app, plus LeRobot dataset recording

Teleoperate a Pollen Robotics Reachy 2 from a Meta Quest through the TAVIS Quest app, and record
LeRobot v3 datasets while doing it. Both arms follow the controllers, the head follows the
headset, the triggers drive the grippers and the thumbsticks can drive the mobile base. Episodes
are started, stopped and saved or discarded from the controllers, so a whole collection session
happens without touching the computer.

What this adds to the existing tools:

* The [TAVIS](https://github.com/spiglerg/tavis) Quest app only streams controller and headset
  poses out and a video feed in; TAVIS drives a simulated robot with it. This package is the
  robot side for a real Reachy 2, with dataset recording integrated in the same control loop.
* LeRobot's `lerobot-record` runs a fixed episode timer and reset timer, with keyboard shortcuts
  on the host to stop early or re-record. Here an episode starts and stops on a button, is saved
  or discarded on the spot, and has no fixed length; the reset phase lasts as long as you need.
* Full cross-platform compatibility (tested on Linux, but the code should work seamlessly on 
  Windows and macOS too).

Limitations to keep in mind:

* Recording is synchronous: one frame per control step, no asynchronous camera streams. The
  frames stored for a step are the latest ones the camera threads delivered.
* `meta/info.json` holds the frame rate the loop was configured for, not the one it achieved.
  Teleoperating with three cameras at 30 fps is fine; saving all three at that rate is what does
  not keep up on a laptop (one dataset labelled 30 fps was captured at about 13.9 fps). Three
  cameras at 15 fps, or one camera at 30 fps, typically do: `--record-every 2` keeps the 30 Hz
  control loop and records every second step, `--cameras torso` records one camera and
  `--cameras head_left,torso` two (see [Cameras](#cameras)). Every episode
  also gets a `frame_times/episode-XXXXXX.json` file with the wall-clock time of each frame; measure
  the real rate from it before converting seconds into rows anywhere, and check the `fps real`
  figure printed after each save.

## Install

Python 3.10 is recommended (`reachy2-sdk` needs `numpy < 2`).

```bash
python3.10 -m venv .venv
.venv/bin/pip install -e ".[ik,test]"      # reachy2-sdk, opencv, Pollen's analytic IK, pytest
```

Dataset recording uses LeRobot v3. `lerobot 0.4.3` pulls a `numpy >= 2` dependency, so install
it without dependencies and add what the dataset code needs:

```bash
.venv/bin/pip install --no-deps lerobot==0.4.3
.venv/bin/pip install "datasets>=4.0,<4.2" "jsonlines>=4,<5" draccus==0.10.0 "deepdiff>=7,<9" "packaging>=24.2" \
    termcolor einops "imageio[ffmpeg]" "huggingface-hub[cli,hf-transfer]>=0.34.2,<0.36" "gymnasium>=1.1.1" \
    "accelerate>=1.10,<2" av torch torchvision
.venv/bin/python -m pytest tests -q          # runs offline on the in-process fake robot
```

## Headset

The headset app is TAVIS's Quest app. Its source is provided in the TAVIS repository and the APK is
published in TAVIS's releases (currently mirrored in this repository's releases; for now the two
are the same). Install it once with developer mode enabled on the headset:
`adb install -r quest_teleop.apk`. Then, every session, with the Quest connected over USB:

```bash
bash scripts/start_quest.sh      # checks adb, forwards ports 9500/9501, (re)starts the app
```

Put the headset on, face the direction that should be forward for the robot, and re-center the
view (hold the Oculus button).

## Run

```bash
# optional: move the arms to a comfortable start posture (3 s countdown, Ctrl+C aborts)
.venv/bin/python scripts/goto_posture.py --host 10.0.42.100 elbow_90

# teleoperation with recording (--base enables the mobile base on the thumbsticks)
.venv/bin/python scripts/teleop_reachy2.py --host 10.0.42.100 --dataset-name reachy2_pick \
    --instruction "pick up the cup"

# rehearsal without a robot
.venv/bin/python scripts/teleop_reachy2.py --fake --dataset-name fake_test
```

The arms must be on to track (`--turn-on`, or the dashboard). The motor speed limit is set to
50% at start (`--speed-limit`). Stop with Ctrl+C: the arms freeze in place, the dataset is
finalized and the motors stay on.
`--help` lists every option; `scripts/check_robot.py` is a read-only first contact with a robot.

### Controls

| Input | Effect |
|---|---|
| Y (left) | Start tracking when both hands match the robot's hand posture; stop tracking otherwise. |
| X short press | Stop tracking. While not tracking, re-centre: put the midpoint of your controllers on the midpoint of the robot's hands. |
| X long press (0.5 s) | Toggle head tracking. With `--display-camera auto`, also switches the view between head and torso cameras. |
| Right grip | Start / stop recording an episode. |
| A (right) | Save the episode. Tracking continues; the videos are encoded in the background. |
| B (right) | Discard the episode. |
| Triggers | Gripper opening, always active. |
| Thumbsticks (`--base`) | Left stick: forward/back and strafe. Right stick: turn. |

Typed in the terminal: `stop`, `align`, `head`, `base`, `quit`.

Engaging: look at the robot's hands and hold your controllers in the same posture. The headset
shows one distance per hand, green within 5 cm (`--engage-threshold-cm`), with a hint on how to
move each controller. Each distance belongs to its own hand: moving one controller sideways or
forward changes only that hand's number (only the common height of the two hands is taken out, so
your own height does not matter). Bring each hand to green, then press Y: the robot's hands
follow yours 1:1. Press Y or X to rest your arms. If you moved to another spot, recentre the
headset (long press on the Meta button), which also resets the direction you face; the saved
calibration offset then applies again. X is the alternative when the numbers stay far off after
that: it moves the saved offset so the midpoint of your controllers is the midpoint of the robot's
hands, but it does not correct the facing direction.

### Collection

Use one command per dataset and keep it identical across sessions: running again with the same
`--dataset-name` appends episodes, and the recorder refuses to resume at another frame rate or
with other cameras. `--rate 30` is the practical maximum on the robot.

### Cameras

`--cameras` is a comma list that selects what is acquired and recorded (default `head,torso`):

| name | records | notes |
|---|---|---|
| `head` | `OBS_HEAD` and `OBS_HEAD_RIGHT` | both head cameras: `head` always means the stereo pair |
| `head_left` | `OBS_HEAD` | the left head camera only. The headset still shows stereo; with `--mono` the right eye is not requested from the robot at all |
| `torso` | `OBS_TORSO` | the RGB image of the chest RGB-D camera only; its depth image is not recorded |

For example `--cameras head_left,torso` records one head camera and the torso camera.

What the headset shows is independent of what is recorded: `--display-camera head` or `torso`
acquires that camera for the headset even when it is not in `--cameras`, without recording it (e.g.
`--cameras torso --display-camera head`). `--display-camera auto` acquires nothing extra: it only
switches between the cameras in `--cameras`.

## Dataset

Written to `datasets/<name>/` as a LeRobot v3 dataset (repo id `tavis-benchmark/<name>` unless
`--dataset-repo-id`).

Control is absolute: each hand is commanded with a target end-effector pose in the robot's torso
frame, made of the controller position after the alignment offset taken at engage and the
controller's orientation change since engage applied to the hand's orientation at engage. The
robot side solves it to joint targets with IK. The dataset stores the pose targets as `action`
and the IK result as `joint_action`, so a policy trained on `action` commands absolute hand poses
rather than joint deltas. Per frame:

| key | shape | content |
|---|---|---|
| `action` | 22 | TAVIS 19-D layout + base: left tip pos (3) and quat wxyz (4), right tip pos and quat, head roll/pitch/yaw, left/right gripper (-1 open, +1 closed), base vx, vy, vtheta. Positions in the SDK torso frame, angles in rad. An arm that is not tracked records its measured pose. |
| `joint_action` | 22 | the joint targets actually sent after IK (7 + 7 rad), neck rpy, grippers, base. Ignored by LeRobot's policies unless a config asks for it. |
| `observation.state` | 25 | arm joints (7 + 7 rad), neck rpy, gripper openings (0..1), base odometry x, y, theta, base velocity vx, vy, vtheta. |
| `observation.{left,right}_eef_{pos,quat}` | 3 / 4 | measured tip poses |
| `observation.images.OBS_HEAD`, `OBS_HEAD_RIGHT`, `OBS_TORSO` | HxWx3 | the cameras selected with `--cameras` |
| `task`, `language_instruction` | str | `--task-name`, `--instruction` |

The joint order is the SDK's (shoulder pitch and roll, elbow yaw and pitch, wrist roll, pitch and
yaw); `reachy2_teleop/action_layout.py` defines the vectors. Next to the dataset:
`teleop_sessions.json` (the settings of every session and the index of its first episode) and
`frame_times/` (see above).

## Running a policy on the robot (optional)

This part is not needed to teleoperate or record. `scripts/eval_policy_reachy2.py` rolls a policy out on the robot, asks for a verdict after each
episode and writes `eval_results.json`; with `--record` the rollouts are stored as a dataset with
the layout above. The model runs on a GPU machine behind a small TCP protocol
(`reachy2_teleop/policy_link.py`), usually through an ssh tunnel. For POUCH the server is
`scripts/serve_policy_reachy2.py` in the POUCH repository; `policy_backends.LeRobotChunkBackend`
runs any LeRobot diffusion policy and is the base class for others.

```bash
# GPU machine
python scripts/serve_policy_reachy2.py --checkpoint checkpoints/<run> --task reachy2_three_cups

# laptop
ssh -N -L 5555:localhost:5555 <gpu machine> &
.venv/bin/python scripts/eval_policy_reachy2.py --host 10.0.42.100

# rehearsal: fake robot and a fake policy that holds the hands
.venv/bin/python scripts/eval_policy_reachy2.py --fake --fake-policy
```

| Input | State | Effect |
|---|---|---|
| Enter | IDLE | move to a start pose taken from the demonstrations |
| Enter | READY | start the rollout; the policy acts at once |
| Enter | ROLLOUT | stop, the arms freeze |
| `s` / `f` / `d` [note] | after a rollout | success / fail / discard, then the next start pose |
| `r` | READY | another start pose |
| `q`, Ctrl+C | any | finalize and quit |

Every frame is streamed to the server so a stateful perception sees the whole episode; a new
action chunk is requested when the previous one is used up, and the robot holds still while it is
computed. Policy actions pass through the same safety layer as the Quest.

## Safety

While not tracking nothing is sent to the arms. While tracking, commands go through a workspace
box, a speed limit on the commanded hand pose, a leash (the command never leads the measured hand
by more than 15 cm), joint-space slewing with rejection of IK branch flips, and stop conditions:
the robot not following, a controller jump, stale headset data, a controller untracked for too
long. Every stop freezes the arms in place; motors are never turned off by this code. The limits
live in `reachy2_teleop/safety.py` and on the command line.

## Layout

```
reachy2_teleop/
  quest_stream.py         TCP client of the TAVIS Quest app (video out, poses in)
  teleop_controller.py    controllers and buttons -> robot action, engage gate, headset overlay
  robot_env.py            fixed-rate step() over the robot, with the safety layer and camera threads
  robot_interface.py      robot abstraction and the reachy2-sdk implementation
  kinematics.py           local FK and Pollen's IK, validated against the robot at connect
  fake_reachy.py          in-process fake robot with synthetic cameras
  recording.py            LeRobot v3 recorder, OpenCV PNG writer, frame_times sidecar
  action_layout.py        action and state vectors
  safety.py, transforms.py, calibration.py, imaging.py, profiling.py, cpu_affinity.py
  policy_link.py, policy_backends.py, policy_rollout.py    running a policy on the robot (optional)
scripts/
  teleop_reachy2.py       teleoperation and recording
  eval_policy_reachy2.py  running a policy on the robot (optional)
  goto_posture.py, check_robot.py, start_quest.sh
tests/                    pytest, offline on the fake robot
```

## License and citation

MIT, see `LICENSE`. The TAVIS Quest app and the TAVIS code this package extends are MIT as well;
`reachy2-sdk` and `reachy2_symbolic_ik` are Pollen's, under their own licenses.

This package extends TAVIS's Quest teleoperation to the Reachy 2. If you use it, please cite
TAVIS, and POUCH, the paper it was built for:

```bibtex
@article{spigler2026tavis,
  title={TAVIS: A Benchmark for Egocentric Active Vision and Anticipatory Gaze in Imitation Learning},
  author={Spigler, Giacomo},
  journal={arXiv preprint arXiv:2605.07943},
  year={2026}
}

@article{pouch2026,
  title   = {POUCH: Persistent Object Memory for Visuomotor Control},
  author  = {Raccagni, William and Silenzi, Simone and Sarto, Sara and Biagiotti, Luigi and Cornia, Marcella and Baraldi, Lorenzo and Cucchiara, Rita and Spigler, Giacomo},
  year    = {2026},
  note    = {under review}
}
```
