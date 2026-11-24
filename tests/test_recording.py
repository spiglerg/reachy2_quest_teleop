import numpy as np
import pytest

pytest.importorskip("reachy2_symbolic_ik")

from reachy2_teleop.action_layout import (  # noqa: E402
    ACTION_DIM,
    JOINT_ACTION_DIM,
    STATE_DIM,
    build_action_vector,
    build_joint_action_vector,
    build_state_vector,
    gripper_pct_to_action,
)
from reachy2_teleop.fake_reachy import FakeReachy  # noqa: E402
from reachy2_teleop.recording import DatasetFrameBuilder  # noqa: E402
from reachy2_teleop.robot_env import ArmCommand, Reachy2Env, RobotAction  # noqa: E402


def _rig():
    fake = FakeReachy()
    fake.connect()
    env = Reachy2Env(fake, control_rate_hz=30.0)
    return fake, env


def test_action_and_state_layout():
    fake, env = _rig()
    snap = env.observe()
    T = snap.right.ee_pose.copy()
    T[0, 3] += 0.01
    act = RobotAction(right=ArmCommand(T), left_gripper_pct=100.0, right_gripper_pct=0.0, neck_rpy_deg=np.array([0.0, 10.0, 0.0]), base_speed=np.array([0.1, 0.0, 10.0]))
    res = env.step(act, snapshot=snap)
    a = build_action_vector(act, res, snap)
    assert a.shape == (ACTION_DIM,) and a.dtype == np.float32
    assert np.allclose(a[0:3], snap.left.ee_pose[:3, 3])  # left not commanded -> hold current pose
    assert np.allclose(a[7:10], T[:3, 3])  # right: the operator's target
    assert np.isclose(np.linalg.norm(a[3:7]), 1.0) and np.isclose(np.linalg.norm(a[10:14]), 1.0)
    assert np.isclose(a[15], np.radians(res.neck_commanded[1]))
    assert a[17] == -1.0 and a[18] == 1.0  # open -> -1, closed -> +1
    assert np.allclose(a[19:22], [0.1, 0.0, np.radians(10.0)])
    s = build_state_vector(snap)
    assert s.shape == (STATE_DIM,) and s.dtype == np.float32
    assert np.allclose(s[0:7], np.radians(snap.left.joints_deg)) and 0 <= s[17] <= 1
    assert gripper_pct_to_action(50.0) == 0.0
    j = build_joint_action_vector(act, res, snap)
    assert j.shape == (JOINT_ACTION_DIM,) and j.dtype == np.float32
    assert np.allclose(j[0:7], np.radians(snap.left.joints_deg))  # left not commanded -> hold measured joints
    assert res.right.commanded_joints is not None and np.allclose(j[7:14], np.radians(res.right.commanded_joints))
    assert np.allclose(j[14:17], a[14:17]) and np.allclose(j[17:22], a[17:22])


def test_frame_builder_matches_features():
    fake, env = _rig()
    fb = DatasetFrameBuilder(image_size=(64, 48), task_name="t", instruction="do it", cameras_available=("head_left", "head_right"))
    feats = fb.features()
    assert "observation.images.OBS_TORSO" not in feats and "observation.images.OBS_HEAD" in feats
    assert "joint_action" in feats and "joint_action" not in DatasetFrameBuilder(joint_action=False).features()
    snap = env.observe()
    act = RobotAction()
    res = env.step(act, snapshot=snap)
    left, right, _ = fake.get_stereo_frames()
    frame = fb.build(snap, act, res, {"head_left": left, "head_right": right})
    for key, spec in feats.items():
        assert key in frame, key
        if spec["dtype"] == "string":
            assert isinstance(frame[key], str)
        else:
            assert tuple(frame[key].shape) == tuple(spec["shape"]), key
    assert frame["task"] == "t" and frame["language_instruction"] == "do it"
    assert frame["observation.images.OBS_HEAD"].dtype == np.uint8
    # missing camera -> black frame of the right size
    frame = fb.build(snap, act, res, {})
    assert frame["observation.images.OBS_HEAD"].shape == (48, 64, 3) and frame["observation.images.OBS_HEAD"].max() == 0


def test_lerobot_recorder_roundtrip(tmp_path):
    pytest.importorskip("lerobot")
    from reachy2_teleop.recording import LeRobotRecorder

    fake, env = _rig()
    fb = DatasetFrameBuilder(image_size=(64, 48), cameras_available=("head_left",))
    rec = LeRobotRecorder("local/test", str(tmp_path / "ds"), fps=30, features=fb.features(), session_info={"speed_limit_pct_requested": 25, "arr": np.zeros(2)})
    rec.start_episode()
    for _ in range(6):
        snap = env.observe()
        act = RobotAction()
        res = env.step(act, snapshot=snap)
        rec.add_frame(fb.build(snap, act, res, {"head_left": fake.get_stereo_frames()[0]}))
    assert rec.buffered_frames == 6
    rec.stop_episode()
    assert rec.save_episode() is not None  # background save
    assert rec.save_episode() is None and rec.buffered_frames == 0  # a second save while saving is refused
    rec.wait_saved(timeout=120)
    assert not rec.saving and rec.episodes_saved == 1
    ok, text = rec.pop_save_result()
    assert ok and "SAVED episode 0" in text and rec.pop_save_result() is None
    rec.start_episode()
    rec.add_frame(fb.build(env.observe(), RobotAction(), env.step(RobotAction()), {}))
    rec.discard_episode()
    assert rec.buffered_frames == 0
    rec.finalize()
    rec2 = LeRobotRecorder("local/test", str(tmp_path / "ds"), fps=30, features=fb.features(), session_info={"speed_limit_pct_requested": 40})  # resume
    assert rec2.episodes_saved == 1
    rec2.finalize()
    import json

    sessions = json.load(open(tmp_path / "ds" / "teleop_sessions.json"))
    assert [s["first_episode_index"] for s in sessions] == [0, 1]
    assert sessions[0]["speed_limit_pct_requested"] == 25 and sessions[1]["speed_limit_pct_requested"] == 40
    # the secondary action must be invisible to lerobot's policy feature selection
    from lerobot.datasets.utils import dataset_to_policy_features

    pf = dataset_to_policy_features(fb.features())
    assert "action" in pf and "joint_action" not in pf and "observation.state" in pf


def test_created_but_empty_dataset_is_recreated_not_resumed(tmp_path):
    pytest.importorskip("lerobot")
    from reachy2_teleop.recording import LeRobotRecorder

    fb = DatasetFrameBuilder(image_size=(64, 48), cameras_available=("head_left",))
    rec = LeRobotRecorder("local/never-on-the-hub", str(tmp_path / "ds"), fps=30, features=fb.features())
    rec.finalize()  # 0 episodes: leaves meta/info.json + teleop_sessions.json behind
    assert (tmp_path / "ds" / "meta" / "info.json").exists()
    rec2 = LeRobotRecorder("local/never-on-the-hub", str(tmp_path / "ds"), fps=30, features=fb.features())  # must not try the hub
    assert rec2.episodes_saved == 0 and not rec2.resumed
    rec2.finalize()


def test_frame_times_sidecar_records_real_fps(tmp_path):
    pytest.importorskip("lerobot")
    import json
    import time

    from reachy2_teleop.recording import FRAME_TIMES_DIR, LeRobotRecorder

    fake, env = _rig()
    fb = DatasetFrameBuilder(image_size=(64, 48), cameras_available=("head_left",))
    rec = LeRobotRecorder("local/test", str(tmp_path / "ds"), fps=30, features=fb.features())
    assert rec.image_writer_backlog == 0
    rec.start_episode()
    for _ in range(5):
        snap = env.observe()
        act = RobotAction()
        res = env.step(act, snapshot=snap)
        rec.add_frame(fb.build(snap, act, res, {"head_left": fake.get_stereo_frames()[0]}))
        time.sleep(0.05)  # ~20 Hz real, nominal 30
    rec.stop_episode()
    rec.save_episode()
    rec.wait_saved(timeout=120)
    ok, text = rec.pop_save_result()
    assert ok and "fps real" in text
    sidecar = json.load(open(tmp_path / "ds" / FRAME_TIMES_DIR / "episode-000000.json"))
    assert sidecar["episode_index"] == 0 and sidecar["frames_in_dataset"] == 5 and sidecar["frames_timed"] == 5
    assert len(sidecar["wall_time"]) == 5 and sidecar["nominal_fps"] == 30
    assert 10 < sidecar["real_fps"] < 25 and rec.last_real_fps == pytest.approx(sidecar["real_fps"], abs=1e-3)
    # a discarded episode leaves no sidecar and does not leak its times into the next one
    rec.start_episode()
    rec.add_frame(fb.build(env.observe(), RobotAction(), env.step(RobotAction()), {}))
    rec.discard_episode()
    rec.start_episode()
    rec.add_frame(fb.build(env.observe(), RobotAction(), env.step(RobotAction()), {}))
    rec.stop_episode()
    rec.save_episode()
    rec.wait_saved(timeout=120)
    sidecar = json.load(open(tmp_path / "ds" / FRAME_TIMES_DIR / "episode-000001.json"))
    assert sidecar["frames_timed"] == 1 and sidecar["real_fps"] is None
    rec.finalize()


def test_cv2_image_writer_keeps_camera_colours(tmp_path):
    import cv2

    from reachy2_teleop.recording import Cv2ImageWriter

    w = Cv2ImageWriter(num_threads=2)
    bgr = np.zeros((48, 64, 3), np.uint8)
    bgr[:, :, 0] = 255  # blue in OpenCV's BGR order
    bgr[:, :32, 1] = 128
    w.save_image(bgr, tmp_path / "sub" / "frame.png")
    w.save_image(bgr.transpose(2, 0, 1), tmp_path / "chw.png")  # lerobot may hand over CHW arrays
    w.save_image(bgr.astype(np.float32) / 255.0, tmp_path / "float.png")
    w.wait_until_done()
    for name in ("sub/frame.png", "chw.png", "float.png"):
        back = cv2.imread(str(tmp_path / name), cv2.IMREAD_COLOR)
        assert back is not None and np.array_equal(back, bgr), name
    from PIL import Image

    rgb = np.asarray(Image.open(tmp_path / "sub" / "frame.png").convert("RGB"))
    assert rgb[0, 40].tolist() == [0, 0, 255] and rgb[0, 0].tolist() == [0, 128, 255]  # stored as blue pixels, not red
    assert w.errors == 0
    w.stop()
    w.stop()  # idempotent


def test_lerobot_recorder_uses_cv2_writer_and_frames_are_bgr_passthrough(tmp_path):
    pytest.importorskip("lerobot")
    from reachy2_teleop.recording import Cv2ImageWriter, LeRobotRecorder

    fake, env = _rig()
    fb = DatasetFrameBuilder(image_size=(64, 48), cameras_available=("head_left",))
    rec = LeRobotRecorder("local/test", str(tmp_path / "ds"), fps=30, features=fb.features(), image_writer_threads=2)
    assert isinstance(rec.dataset.image_writer, Cv2ImageWriter) and rec.dataset.image_writer.num_threads == 2
    snap = env.observe()
    res = env.step(RobotAction(), snapshot=snap)
    img = np.zeros((48, 64, 3), np.uint8)
    img[:, :, 0] = 200  # blue, BGR
    frame = fb.build(snap, RobotAction(), res, {"head_left": img})
    assert frame["observation.images.OBS_HEAD"] is img  # no copy, no colour swap on the control thread
    rec.start_episode()
    rec.add_frame(frame)
    rec.stop_episode()
    rec.dataset.image_writer.wait_until_done()
    import cv2

    pngs = sorted((tmp_path / "ds" / "images").rglob("*.png"))
    assert len(pngs) == 1 and np.array_equal(cv2.imread(str(pngs[0])), img)
    rec.discard_episode()
    rec.finalize()
    # resumed datasets get the OpenCV writer too
    rec2 = LeRobotRecorder("local/test", str(tmp_path / "ds2"), fps=30, features=fb.features())
    rec2.start_episode()
    rec2.add_frame(fb.build(snap, RobotAction(), res, {"head_left": img}))
    rec2.stop_episode()
    rec2.save_episode()
    rec2.wait_saved(timeout=120)
    rec2.finalize()
    rec3 = LeRobotRecorder("local/test", str(tmp_path / "ds2"), fps=30, features=fb.features())
    assert isinstance(rec3.dataset.image_writer, Cv2ImageWriter) and rec3.episodes_saved == 1
    rec3.finalize()


def test_temporary_png_folder_is_marked_dropbox_ignored(tmp_path):
    import os

    from reachy2_teleop.recording import DROPBOX_IGNORE_XATTR, mark_dropbox_ignored

    d = tmp_path / "ds" / "images"
    assert mark_dropbox_ignored(str(d)) in (True, False)  # False only where the file system has no xattrs
    assert d.is_dir()
    try:
        value = os.getxattr(str(d), DROPBOX_IGNORE_XATTR)
    except OSError:
        pytest.skip("file system without user xattrs")
    assert value == b"1"
    assert mark_dropbox_ignored(str(d)) is True  # idempotent


def test_resuming_with_another_fps_is_refused(tmp_path):
    pytest.importorskip("lerobot")
    from reachy2_teleop.recording import LeRobotRecorder

    fake, env = _rig()
    fb = DatasetFrameBuilder(image_size=(64, 48), cameras_available=("head_left",))
    rec = LeRobotRecorder("local/test", str(tmp_path / "ds"), fps=15, features=fb.features())
    rec.start_episode()
    rec.add_frame(fb.build(env.observe(), RobotAction(), env.step(RobotAction()), {"head_left": fake.get_stereo_frames()[0]}))
    rec.stop_episode()
    rec.save_episode()
    rec.wait_saved(timeout=120)
    rec.finalize()
    with pytest.raises(ValueError, match="15 fps"):
        LeRobotRecorder("local/test", str(tmp_path / "ds"), fps=30, features=fb.features())
    LeRobotRecorder("local/test", str(tmp_path / "ds"), fps=15, features=fb.features()).finalize()  # same rate resumes fine


def test_expand_cameras():
    from reachy2_teleop.recording import expand_cameras

    assert expand_cameras(("head", "torso")) == ("head_left", "head_right", "torso")
    assert expand_cameras(("torso", "head_left")) == ("head_left", "torso")
    assert expand_cameras(("head", "head_left")) == ("head_left", "head_right")
    with pytest.raises(ValueError):
        expand_cameras(("torso_depth",))
    fb = DatasetFrameBuilder(image_size=(64, 48), cameras_available=expand_cameras(("head_left", "torso")))
    assert {k for k in fb.features() if k.startswith("observation.images.")} == {"observation.images.OBS_HEAD", "observation.images.OBS_TORSO"}
