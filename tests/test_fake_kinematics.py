import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

pytest.importorskip("reachy2_symbolic_ik")

from reachy2_teleop.fake_reachy import POSTURES, FakeReachy, fk  # noqa: E402
from reachy2_teleop.robot_interface import IKError  # noqa: E402
from reachy2_teleop.transforms import rotation_between_deg, wrap_deg  # noqa: E402


@pytest.fixture
def fake():
    f = FakeReachy(joint_speed_dps=90.0)
    f.connect()
    return f


def test_default_posture_matches_sdk_convention():
    # arms along the body: tip ~0.66 m below the shoulder, tip frame ~ identity (fingers pointing down = -z)
    for side, y_sign in (("right", -1), ("left", 1)):
        T = fk(side, POSTURES["default"][side])
        assert abs(T[2, 3] + 0.657) < 0.01
        assert np.sign(T[1, 3]) == y_sign and abs(abs(T[1, 3]) - 0.257) < 0.01
        assert rotation_between_deg(R.identity(), R.from_matrix(T[:3, :3])) < 6.0


def test_elbow_90_points_forward():
    for side in ("right", "left"):
        T = fk(side, POSTURES["elbow_90"][side])
        fingers = -T[:3, 2]
        assert fingers[0] > 0.98  # fingers along +x (forward)
        assert T[0, 3] > 0.35 and abs(T[2, 3] + 0.27) < 0.02


def test_ik_roundtrip_near_working_posture(fake):
    rng = np.random.default_rng(3)
    n_ok = 0
    recovery = []
    for i in range(80):
        side = "right" if i % 2 == 0 else "left"
        q = np.array(POSTURES["elbow_90"][side], dtype=float) + rng.uniform(-20, 20, 7)
        T = fk(side, q)
        try:
            sol = fake.kin.ik(side, T, q, mode="fresh")  # unrelated random poses: not a continuous stream
        except IKError:
            continue  # random perturbation outside the wrist cone: fine
        n_ok += 1
        T2 = fk(side, sol)
        assert np.linalg.norm(T2[:3, 3] - T[:3, 3]) < 1e-3
        assert rotation_between_deg(R.from_matrix(T[:3, :3]), R.from_matrix(T2[:3, :3])) < 0.5
        recovery.append(np.max(np.abs(wrap_deg(sol - q))))
    assert n_ok > 40
    # with q0 = truth the solver comes back close to the truth: ControlIK re-initializes the elbow angle from a
    # 20-sample search, so ~1 deg of elbow-circle drift is normal (the pose itself is exact, asserted above)
    assert np.median(recovery) < 2.0


def test_ik_streaming_is_continuous(fake):
    """Small target motions must give small joint motions (what teleop actually needs)."""
    for side in ("right", "left"):
        q = np.array(POSTURES["elbow_90"][side], dtype=float)
        T0 = fk(side, q)
        max_step = 0.0
        n = 0
        for k in range(1, 80):
            T = T0.copy()
            T[:3, 3] += [0.002 * k, 0.001 * k * (1 if side == "left" else -1), 0.0015 * k]
            T[:3, :3] = (R.from_euler("z", 0.2 * k, degrees=True) * R.from_matrix(T0[:3, :3])).as_matrix()
            try:
                q_new = fake.arm_ik(side, T, q0_deg=q)
            except IKError:
                break  # drifted out of the wrist cone: end of the path
            n += 1
            max_step = max(max_step, float(np.max(np.abs(wrap_deg(q_new - q)))))
            q = q_new
        assert n >= 40, (side, n)
        assert max_step < 3.0, (side, max_step)


def test_ik_unreachable_raises(fake):
    T = np.eye(4)
    T[:3, 3] = [1.5, -0.2, 0.0]
    with pytest.raises(IKError):
        fake.arm_ik("right", T)


def test_servo_motion_is_speed_limited(fake):
    q0 = fake.get_arm_joints("right")
    goal = q0 + np.array([30, 0, 0, 0, 0, 0, 0.0])
    fake.stage_arm_goal("right", goal)
    fake.send_staged()
    import time

    time.sleep(0.1)
    q1 = fake.get_arm_joints("right")
    moved = q1[0] - q0[0]
    assert 5 < moved < 15  # 90 deg/s * 0.1 s = 9 deg (with timing slack)


def test_goto_posture_completes(fake):
    import time

    h = fake.goto_posture("default", 0.2)
    assert not fake.goto_finished(h)
    time.sleep(0.3)
    assert fake.goto_finished(h)
    assert np.allclose(fake.get_arm_joints("right"), POSTURES["default"]["right"], atol=1e-6)


def test_projection(fake):
    uv = fake.project_points(np.array([[0.6, 0.0, -0.3], [-1.0, 0.0, 0.0]]), "left")
    W, H = fake.camera_size
    assert 0 <= uv[0, 0] <= W and 0 <= uv[0, 1] <= H
    assert np.all(np.isnan(uv[1]))
    left, right, ts = fake.get_stereo_frames()
    assert left.shape == (H, W, 3) and right.shape == (H, W, 3)
