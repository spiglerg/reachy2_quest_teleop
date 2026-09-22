import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

pytest.importorskip("reachy2_symbolic_ik")

from reachy2_teleop.kinematics import POSTURES, ArmKinematics  # noqa: E402
from reachy2_teleop.robot_interface import IKError  # noqa: E402
from reachy2_teleop.transforms import rotation_between_deg  # noqa: E402


def test_fk_ik_roundtrip():
    kin = ArmKinematics()
    rng = np.random.default_rng(7)
    n_ok = 0
    for i in range(60):
        side = "right" if i % 2 == 0 else "left"
        q = np.array(POSTURES["elbow_90"][side], dtype=float) + rng.uniform(-20, 20, 7)
        T = kin.fk(side, q)
        try:
            sol = kin.ik(side, T, q, mode="fresh")  # unrelated random poses: not a continuous stream
        except IKError:
            continue
        n_ok += 1
        T2 = kin.fk(side, sol)
        assert np.linalg.norm(T2[:3, 3] - T[:3, 3]) < 1e-3
        assert rotation_between_deg(R.from_matrix(T[:3, :3]), R.from_matrix(T2[:3, :3])) < 0.5
    assert n_ok > 30


def test_realistic_path_from_hanging_arms():
    """From hanging arms only up-and-forward motions are solvable (full extension + IK backward limit);
    an operator lifts forward first, then tilts the gripper. That path must solve almost everywhere."""
    kin = ArmKinematics()
    q = np.array(POSTURES["default"]["right"], dtype=float)
    T0 = kin.fk("right", q)
    path = [([0.008 * k, 0.0, 0.012 * k], 0.0) for k in range(1, 16)]
    path += [([0.12, 0.0, 0.18 + 0.005 * k], -3.0 * k) for k in range(1, 16)]
    failures = 0
    for d, tilt in path:
        T = T0.copy()
        T[:3, 3] += d
        T[:3, :3] = (R.from_euler("y", tilt, degrees=True) * R.from_matrix(T0[:3, :3])).as_matrix()
        try:
            q = kin.ik("right", T, q)
        except IKError:
            failures += 1
    # out-of-reach steps are followed along the reach boundary (projection), so hard failures are rare
    assert failures <= 5, failures
    T_end = kin.fk("right", q)
    assert T_end[2, 3] > T0[2, 3] + 0.2 and T_end[0, 3] > T0[0, 3] + 0.1
