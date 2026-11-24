import numpy as np
import pytest

pytest.importorskip("reachy2_symbolic_ik")

from reachy2_teleop.fake_reachy import FakeReachy  # noqa: E402
from reachy2_teleop.robot_env import ArmCommand, Reachy2Env, RobotAction  # noqa: E402
from reachy2_teleop.safety import SafetyConfig  # noqa: E402
from reachy2_teleop.transforms import pose_pos  # noqa: E402

RATE = 30.0


def make_env(dry_run=False, joint_speed=1000.0, **safety_kw):
    fake = FakeReachy(joint_speed_dps=joint_speed)
    fake.connect()
    env = Reachy2Env(fake, SafetyConfig(**safety_kw), control_rate_hz=RATE, dry_run=dry_run)
    return fake, env


def shifted(pose, dx=0.0, dy=0.0, dz=0.0):
    T = pose.copy()
    T[:3, 3] += [dx, dy, dz]
    return T


def test_slew_limits_commanded_position():
    fake, env = make_env(max_ee_speed_mps=0.3)
    snap = env.observe()
    target = shifted(snap.right.ee_pose, dx=0.3)
    res = env.step(RobotAction(right=ArmCommand(target)), snapshot=snap)
    rep = res.right
    assert rep.active and rep.ik_ok and res.sent
    moved = np.linalg.norm(pose_pos(rep.commanded_pose) - pose_pos(snap.right.ee_pose))
    assert moved <= 0.3 / RATE + 1e-6 and moved > 0.5 * 0.3 / RATE
    # left arm untouched
    assert not res.left.active and env._cmd_pose["left"] is None


def test_workspace_clamp():
    fake, env = make_env()
    snap = env.observe()
    target = shifted(snap.right.ee_pose, dz=5.0)
    res = env.step(RobotAction(right=ArmCommand(target)), snapshot=snap)
    assert res.right.clamped
    # left arm may not cross to the right beyond the margin
    target = shifted(snap.left.ee_pose)
    target[1, 3] = -0.5
    res = env.step(RobotAction(left=ArmCommand(target)), snapshot=env.observe())
    assert res.left.clamped


def test_stall_guard_when_robot_does_not_follow():
    import time

    # an (almost) blocked robot: the sent pose stays far from the hand while the hand does not move
    fake, env = make_env(joint_speed=0.5, stall_error_m=0.03, stall_timeout_s=0.3, max_ee_speed_mps=1.0)
    exceeded = False
    t0 = time.time()
    while time.time() - t0 < 3.0:
        snap = env.observe()
        target = shifted(snap.right.ee_pose, dx=0.3)
        res = env.step(RobotAction(right=ArmCommand(target)), snapshot=snap)
        if res.right.deviation_exceeded:
            exceeded = True
            assert not res.sent
            break
        time.sleep(0.02)
    assert exceeded


def test_leash_and_progress_through_infeasible_zone():
    # max_joint_step_deg=90: no joint-space slew here, so the Cartesian command is observable on its own
    fake, env = make_env(max_deviation_m=0.10, max_ee_speed_mps=100.0, max_joint_step_deg=90.0)
    snap = env.observe()
    far = shifted(snap.right.ee_pose, dx=0.5)
    res = env.step(RobotAction(right=ArmCommand(far)), snapshot=snap)
    assert res.right.leashed
    assert np.isclose(np.linalg.norm(pose_pos(res.right.commanded_pose) - pose_pos(snap.right.ee_pose)), 0.10)
    # IK failing for a while must not trap the command: it keeps advancing and is sent once IK works again
    fake2, env2 = make_env(max_ee_speed_mps=0.3, max_joint_step_deg=90.0)
    calls = {"n": 0}
    real_ik = fake2.arm_ik

    def flaky_ik(side, pose, q0_deg=None):
        calls["n"] += 1
        if calls["n"] <= 3:
            from reachy2_teleop.robot_interface import IKError

            raise IKError("unreachable (Backward pose)")
        return real_ik(side, pose, q0_deg)

    fake2.arm_ik = flaky_ik
    snap = env2.observe()
    target = shifted(snap.right.ee_pose, dx=0.05, dz=0.05)
    sent = []
    for _ in range(6):
        res = env2.step(RobotAction(right=ArmCommand(target)), snapshot=env2.observe())
        sent.append(res.sent)
    assert sent[:3] == [False, False, False] and sent[3] is True
    assert np.linalg.norm(pose_pos(res.right.commanded_pose) - pose_pos(snap.right.ee_pose)) > 0.03  # advanced meanwhile


def test_ik_failure_is_reported_and_held():
    fake, env = make_env(max_ee_speed_mps=100.0, max_deviation_m=10.0)  # no slew/deviation guard: hit IK directly
    fake.kin._control_ik = None  # exercise the hard-failure path (the search fallback does not project)
    snap = env.observe()
    target = shifted(snap.right.ee_pose)
    target[:3, 3] = [0.74, -0.2, -0.7]  # inside the box, beyond the arm's reach
    res = env.step(RobotAction(right=ArmCommand(target)), snapshot=snap)
    assert res.right.active and not res.right.ik_ok and res.right.consecutive_failures == 1
    assert not res.sent
    res = env.step(RobotAction(right=ArmCommand(target)), snapshot=env.observe())
    assert res.right.consecutive_failures == 2


def test_dry_run_sends_nothing():
    fake, env = make_env(dry_run=True)
    snap = env.observe()
    goal_before = fake._goal["right"].copy()
    res = env.step(RobotAction(right=ArmCommand(shifted(snap.right.ee_pose, dx=0.05)), right_gripper_pct=20.0, neck_rpy_deg=np.array([0, 10, 0])), snapshot=snap)
    assert res.would_send and not res.sent
    assert fake.sent_commands == 0
    assert np.allclose(fake._goal["right"], goal_before)
    assert fake._grip_goal["right"] == 100.0


def test_freeze_sends_measured_joints():
    fake, env = make_env(joint_speed=5.0)
    snap = env.observe()
    for _ in range(5):
        snap = env.observe()
        env.step(RobotAction(right=ArmCommand(shifted(snap.right.ee_pose, dx=0.1))), snapshot=snap)
    assert not np.allclose(fake._goal["right"], fake.get_arm_joints("right"))
    snap = env.observe()
    res = env.step(RobotAction(freeze=("right",)), snapshot=snap)
    assert res.right.frozen and res.sent
    assert np.allclose(fake._goal["right"], snap.right.joints_deg)
    assert env._cmd_pose["right"] is None


def test_gripper_throttling_and_neck_clamp():
    fake, env = make_env(gripper_min_change_pct=2.0, neck_pitch_limits_deg=(-30, 30), max_neck_speed_dps=1000)
    snap = env.observe()
    env.step(RobotAction(right_gripper_pct=50.0), snapshot=snap)
    assert fake._grip_goal["right"] == 50.0
    env.step(RobotAction(right_gripper_pct=50.9), snapshot=env.observe())
    assert fake._grip_goal["right"] == 50.0  # below the change threshold: not resent
    env.step(RobotAction(right_gripper_pct=0.0), snapshot=env.observe())
    assert fake._grip_goal["right"] == 0.0
    res = env.step(RobotAction(neck_rpy_deg=np.array([0.0, 80.0, 0.0])), snapshot=env.observe())
    assert np.allclose(res.neck_commanded, [0, 30, 0])


def test_arm_off_is_not_commanded():
    fake, env = make_env()
    fake._on["r_arm"] = False
    snap = env.observe()
    res = env.step(RobotAction(right=ArmCommand(shifted(snap.right.ee_pose, dx=0.05))), snapshot=snap)
    assert res.right.active and "off" in res.right.message and not res.sent


def test_camera_workers_deliver_both_sources():
    import time

    fake, env = make_env()
    env.start()
    try:
        deadline = time.monotonic() + 3.0
        head = torso = None
        while time.monotonic() < deadline and (head is None or torso is None):
            head, _ = env.get_frames("head")
            torso, _ = env.get_frames("torso")
            time.sleep(0.05)
        assert head is not None and head[0].shape[2] == 3 and head[1].shape == head[0].shape
        assert torso is not None and torso[0].shape[2] == 3
        assert set(env.active_cameras) == {"head", "torso"}
    finally:
        env.stop()


def test_base_speed_is_clamped_and_fake_odometry_integrates():
    import time

    fake, env = make_env(base_max_lin_mps=0.2, base_max_rot_dps=30.0)
    snap = env.observe()
    res = env.step(RobotAction(base_speed=np.array([1.0, 1.0, 500.0])), snapshot=snap)
    assert np.isclose(np.linalg.norm(res.base_commanded[:2]), 0.2) and res.base_commanded[2] == 30.0
    time.sleep(0.1)
    snap = env.observe()
    assert snap.base.present and snap.base.odom[0] > 0.005 and snap.base.odom[2] > 1.0
    # dry run sends nothing to the base
    fake2, env2 = make_env(dry_run=True)
    env2.step(RobotAction(base_speed=np.array([0.1, 0, 0])), snapshot=env2.observe())
    assert fake2.base_commands == 0


def test_joint_slew_and_branch_flip_rejection():
    fake, env = make_env(max_joint_step_deg=8.0, max_joint_jump_deg=45.0, max_ee_speed_mps=10.0)
    snap = env.observe()
    q0 = snap.right.joints_deg.copy()
    target = shifted(snap.right.ee_pose, dx=0.01)
    # IK that re-orients the arm a lot while the hand barely moves (singularity-like): slewed, not rejected
    fake.arm_ik = lambda side, pose, q0_deg=None: np.asarray(q0_deg) + np.array([30.0, 0, 0, 0, 0, 0, 0])
    res = env.step(RobotAction(right=ArmCommand(target)), snapshot=snap)
    rep = res.right
    assert rep.joint_slewed and not rep.rejected_joint_jump and res.sent
    assert np.isclose(rep.commanded_joints[0] - q0[0], 8.0)
    assert np.allclose(pose_pos(rep.commanded_pose), pose_pos(snap.right.ee_pose))  # Cartesian command held
    # a genuine branch flip is still rejected
    fake.arm_ik = lambda side, pose, q0_deg=None: np.asarray(q0_deg) + np.array([0, 0, 90.0, 0, 0, 0, 0])
    res = env.step(RobotAction(right=ArmCommand(target)), snapshot=env.observe())
    assert res.right.rejected_joint_jump and not res.sent


def test_slew_uses_real_elapsed_time():
    import time

    fake, env = make_env(max_ee_speed_mps=0.3, max_joint_step_deg=90.0)
    snap = env.observe()
    target = shifted(snap.right.ee_pose, dx=0.3)
    env.step(RobotAction(right=ArmCommand(target)), snapshot=snap)  # first step: nominal dt
    p1 = pose_pos(env._cmd_pose["right"])
    env._last_step_time = time.monotonic() - 0.1  # pretend the loop stalled for 100 ms
    res = env.step(RobotAction(right=ArmCommand(target)), snapshot=env.observe())
    moved = np.linalg.norm(pose_pos(res.right.commanded_pose) - p1)
    assert 0.028 < moved < 0.035  # 0.3 m/s * 0.1 s, not 0.3 m/s * 1/30 s
    assert abs(env.last_dt - 0.1) < 0.01


def test_out_of_reach_command_follows_the_boundary():
    fake, env = make_env(max_ee_speed_mps=1.0, max_deviation_m=10.0)
    snap = env.observe()
    target = shifted(snap.right.ee_pose)
    shoulder = np.array([0.0, -0.2, 0.0])
    ray = target[:3, 3] - shoulder
    target[:3, 3] = shoulder + ray / np.linalg.norm(ray) * 0.72  # 6 cm beyond the 0.66 m reach, same direction
    hit = None
    for _ in range(150):  # the command approaches at 1 m/s (3.3 cm/step); the joints follow with the joint slew
        res = env.step(RobotAction(right=ArmCommand(target)), snapshot=env.observe())
        if res.right.at_boundary and res.sent and np.linalg.norm(pose_pos(res.right.commanded_pose) - target[:3, 3]) < 0.02:
            hit = res
            break
    assert hit is not None, res.right.message
    achieved = fake.kin.fk("right", hit.right.commanded_joints)[:3, 3]
    assert np.linalg.norm(achieved - target[:3, 3]) < 0.15  # a close reachable neighbour, not garbage
    assert hit.right.boundary_gap_m > 0.01


def _wait_frames(env, sources, timeout=3.0):
    import time

    deadline = time.monotonic() + timeout
    out = {}
    while time.monotonic() < deadline and len(out) < len(sources):
        for s in sources:
            fr, _ = env.get_frames(s)
            if fr is not None:
                out[s] = fr
        time.sleep(0.05)
    return out


def test_head_left_source_skips_the_right_eye():
    fake = FakeReachy()
    fake.connect()
    calls = []
    fake.get_stereo_frames = lambda: calls.append("stereo")  # must not be used
    env = Reachy2Env(fake, control_rate_hz=RATE, cameras=("head_left",), frame_size=(64, 48))
    env.start()
    try:
        fr = _wait_frames(env, ["head"])["head"]
        assert fr[0].shape == (48, 64, 3) and fr[1] is None and not calls
        assert env.active_cameras == ("head",)
    finally:
        env.stop()
    # 'head' wins when both are given: stereo
    assert Reachy2Env(fake, cameras=("head_left", "head")).camera_sources == ("head",)
    with pytest.raises(ValueError):
        Reachy2Env(fake, cameras=("head_right",))
