"""Policy action -> robot action, start poses from a dataset, the joint-space reset on the fake robot, results file."""

import json
import os
import time

import numpy as np
import pytest

pytest.importorskip("reachy2_symbolic_ik")

from reachy2_teleop.action_layout import build_action_vector  # noqa: E402
from reachy2_teleop.fake_reachy import FakeReachy  # noqa: E402
from reachy2_teleop.policy_rollout import (  # noqa: E402
    EvalResults,
    StartPoses,
    dataset_instruction,
    eef_dict,
    gripper_action_to_pct,
    policy_action_to_robot_action,
    policy_state,
)
from reachy2_teleop.robot_env import Reachy2Env, RobotAction  # noqa: E402


def _rig():
    fake = FakeReachy()
    fake.connect()
    env = Reachy2Env(fake, control_rate_hz=30.0)
    return fake, env


def test_dataset_action_roundtrip_to_robot_action():
    fake, env = _rig()
    snap = env.observe()
    # the dataset action of "hold + grippers" as the recorder writes it
    hold = RobotAction(left_gripper_pct=100.0, right_gripper_pct=0.0)
    res = env.step(hold, snapshot=snap)
    vec = build_action_vector(hold, res, snap)
    action, warns = policy_action_to_robot_action(vec, snap)
    assert not warns
    assert np.allclose(action.left.pose, snap.left.ee_pose, atol=1e-6)
    assert np.allclose(action.right.pose, snap.right.ee_pose, atol=1e-6)
    assert action.left_gripper_pct == 100.0 and action.right_gripper_pct == 0.0
    assert action.neck_rpy_deg is None and action.base_speed is None  # never commanded
    # the env accepts it and sends both arms
    res2 = env.step(action, snapshot=snap)
    assert res2.left.active and res2.right.active and res2.sent


def test_invalid_pose_holds_and_warns():
    fake, env = _rig()
    snap = env.observe()
    vec = np.zeros(22, np.float32)  # zero quaternions
    vec[3:7] = [1, 0, 0, 0]
    vec[10:14] = [np.nan, 0, 0, 0]
    action, warns = policy_action_to_robot_action(vec, snap)
    assert len(warns) == 1 and "right" in warns[0]
    assert np.allclose(action.right.pose, snap.right.ee_pose)
    assert np.allclose(action.left.pose[:3, 3], 0)  # the (clamped later) left target is what the policy said


def test_gripper_and_state_helpers():
    assert gripper_action_to_pct(-1.0) == 100.0 and gripper_action_to_pct(1.0) == 0.0 and gripper_action_to_pct(0.0) == 50.0
    fake, env = _rig()
    snap = env.observe()
    s = policy_state(snap, zero_indices=(14, 15, 16, 19, 20, 21, 22, 23, 24))
    assert s.shape == (25,) and np.all(s[14:17] == 0) and np.all(s[19:25] == 0) and np.any(s[:14] != 0)
    e = eef_dict(snap)
    assert set(e) == {"left_pos", "left_quat_wxyz", "right_pos", "right_quat_wxyz", "left_gripper_pct", "right_gripper_pct"}
    assert np.allclose(e["left_pos"], snap.left.ee_pose[:3, 3])
    json.dumps(e)  # JSON-friendly


def _write_fake_dataset(root, n_episodes=3, frames=4):
    import pyarrow as pa
    import pyarrow.parquet as pq

    os.makedirs(os.path.join(root, "data", "chunk-000"), exist_ok=True)
    rows = {"episode_index": [], "frame_index": [], "observation.state": []}
    for e in range(n_episodes):
        for f in range(frames):
            s = np.zeros(25, np.float32)
            s[0:14] = np.radians(10.0 * e + f)  # first frame = 10*e deg on every arm joint
            s[14:17] = np.radians([1.0, 2.0, 3.0])
            s[17:19] = [1.0, 0.5]
            rows["episode_index"].append(e)
            rows["frame_index"].append(f)
            rows["observation.state"].append(s.tolist())
    pq.write_table(pa.table(rows), os.path.join(root, "data", "chunk-000", "file-000.parquet"))
    with open(os.path.join(root, "teleop_sessions.json"), "w") as fh:
        json.dump([{"instruction": "old"}, {"instruction": "point at the cup"}, {"instruction": ""}], fh)


def test_start_poses_from_dataset(tmp_path):
    root = str(tmp_path / "ds")
    _write_fake_dataset(root)
    poses = StartPoses.from_dataset(root)
    assert len(poses) == 3
    p1 = poses.get(1)
    assert np.allclose(p1.left, 10.0) and np.allclose(p1.right, 10.0) and np.allclose(p1.neck, [1, 2, 3])
    assert p1.grippers == (100.0, 50.0)
    assert np.allclose(poses.mean().left, 10.0)
    rng = np.random.default_rng(0)
    picked = poses.pick("sample", rng)
    assert picked.episode in (0, 1, 2)
    noisy = poses.pick("episode:2", rng, noise_deg=2.0)
    assert noisy.episode == 2 and np.all(np.abs(noisy.left - 20.0) <= 2.0) and np.any(noisy.left != 20.0)
    assert np.allclose(noisy.neck, [1, 2, 3])  # noise on the arms only
    with pytest.raises(ValueError):
        poses.pick("bogus", rng)
    assert dataset_instruction(root) == "point at the cup"
    assert dataset_instruction(str(tmp_path / "nowhere")) == ""
    # the same poses via the server path: first-frame states shipped in the policy info
    from reachy2_teleop.policy_backends import dataset_start_info

    info = dataset_start_info(root)
    assert len(info["start_states"]) == 3 and info["start_episodes"] == [0, 1, 2] and info["instruction"] == "point at the cup"
    remote = StartPoses.from_states(info["start_states"])
    assert np.allclose(remote.get(1).left, p1.left) and remote.get(1).grippers == p1.grippers
    assert dataset_start_info(str(tmp_path / "nowhere")) == {} and dataset_start_info(None) == {}


def test_fake_goto_joints_moves_arms_and_neck():
    fake = FakeReachy()
    fake.connect()
    q0 = fake.get_arm_joints("left")
    target_l = q0 + np.array([5.0, -3.0, 4.0, 6.0, -5.0, 2.0, 1.0])
    target_r = fake.get_arm_joints("right") + 3.0
    h = fake.goto_joints({"left": target_l, "right": target_r}, np.array([2.0, -4.0, 6.0]), duration_s=0.2)
    assert not fake.goto_finished(h)
    time.sleep(0.3)
    assert fake.goto_finished(h)
    assert np.allclose(fake.get_arm_joints("left"), target_l, atol=1e-6)
    assert np.allclose(fake.get_arm_joints("right"), target_r, atol=1e-6)
    assert np.allclose(fake.get_neck_rpy(), [2.0, -4.0, 6.0], atol=1e-6)
    with pytest.raises(ValueError):
        fake.goto_joints({"left": np.zeros(6)}, None, 1.0)


def test_eval_results_summary(tmp_path):
    path = str(tmp_path / "r" / "eval_results.json")
    res = EvalResults(path, header={"policy": {"model": "x"}})
    res.add({"episode": 0, "success": True, "length_s": 10.0})
    res.add({"episode": 1, "success": False, "length_s": 12.0})
    res.add({"episode": 2, "success": None, "length_s": 1.0})
    with open(path) as f:
        data = json.load(f)
    assert data["summary"] == {"n_episodes": 2, "n_successful": 1, "success_rate": 0.5, "avg_length_s_successful": 10.0, "n_discarded": 1}
    assert data["policy"] == {"model": "x"} and len(data["episodes"]) == 3
    again = EvalResults(path)
    again.load_existing()
    assert len(again.episodes) == 3
