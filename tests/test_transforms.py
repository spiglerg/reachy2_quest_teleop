import numpy as np
from scipy.spatial.transform import Rotation as R

from reachy2_teleop.transforms import (
    UNITY_TO_REACHY,
    rotation_between_deg,
    rpy_extrinsic_deg_from_R,
    step_position_towards,
    step_rotation_towards,
    unity_pos_to_reachy,
    unity_quat_wxyz_to_R,
    wrap_deg,
)


def test_axis_map_is_an_improper_orthonormal_matrix():
    M = UNITY_TO_REACHY
    assert np.allclose(M @ M.T, np.eye(3))
    assert np.isclose(np.linalg.det(M), -1.0)  # left-handed -> right-handed


def test_position_mapping():
    # unity: 0.1 right, 1.2 up, 0.5 forward  ->  reachy: 0.5 forward, -0.1 (right), 1.2 up
    assert np.allclose(unity_pos_to_reachy([0.1, 1.2, 0.5]), [0.5, -0.1, 1.2])


def _unity_quat_wxyz(axis, angle_deg):
    """Unity quaternion (w,x,y,z) for a rotation of angle about axis in Unity's own (left-handed) convention."""
    a = np.radians(angle_deg) / 2
    ax = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    return [np.cos(a), *(np.sin(a) * ax)]


def test_unity_yaw_right_becomes_negative_yaw_in_reachy():
    # In Unity a positive rotation about +y (up) turns the view to the right.
    rot = unity_quat_wxyz_to_R(_unity_quat_wxyz([0, 1, 0], 30))
    rpy = rpy_extrinsic_deg_from_R(rot)
    assert np.allclose(rpy, [0, 0, -30], atol=1e-6)  # right-handed: yaw right is negative about z(up)


def test_unity_pitch_down_becomes_positive_pitch_in_reachy():
    # Unity positive rotation about +x (right) = looking down. Reachy: positive pitch about +y (left) = looking down.
    rot = unity_quat_wxyz_to_R(_unity_quat_wxyz([1, 0, 0], 20))
    rpy = rpy_extrinsic_deg_from_R(rot)
    assert np.allclose(rpy, [0, 20, 0], atol=1e-6)
    forward = rot.apply([1, 0, 0])
    assert forward[2] < 0  # forward axis tilted down


def test_unity_roll_left_is_negative_roll_in_reachy():
    # Unity positive rotation about +z (forward) tilts the top of the head to the LEFT (TAVIS: "roll pos tilt left").
    # In Reachy's right-handed frame a tilt to the left (+y) is a *negative* roll about +x (forward).
    rot = unity_quat_wxyz_to_R(_unity_quat_wxyz([0, 0, 1], 15))
    rpy = rpy_extrinsic_deg_from_R(rot)
    assert np.allclose(rpy, [-15, 0, 0], atol=1e-6)
    up = rot.apply([0, 0, 1])
    assert up[1] > 0  # top of the head moved towards +y (left)


def test_delta_rotation_is_independent_of_a_constant_body_frame_correction():
    rng = np.random.default_rng(0)
    for _ in range(20):
        ra, rb, c = (R.from_rotvec(rng.normal(size=3)) for _ in range(3))
        delta_plain = ra * rb.inv()
        delta_corr = (ra * c) * (rb * c).inv()
        assert rotation_between_deg(delta_plain, delta_corr) < 1e-9


def test_step_limits():
    p = step_position_towards([0, 0, 0], [1, 0, 0], 0.1)
    assert np.allclose(p, [0.1, 0, 0])
    p = step_position_towards([0, 0, 0], [0.05, 0, 0], 0.1)
    assert np.allclose(p, [0.05, 0, 0])
    r = step_rotation_towards(R.identity(), R.from_euler("z", 90, degrees=True), np.radians(10))
    assert np.isclose(np.degrees(np.linalg.norm(r.as_rotvec())), 10)
    r = step_rotation_towards(R.identity(), R.from_euler("z", 5, degrees=True), np.radians(10))
    assert np.isclose(np.degrees(np.linalg.norm(r.as_rotvec())), 5)


def test_wrap_deg():
    assert np.allclose(wrap_deg([179, 181, -181, 360, 0]), [179, -179, 179, 0, 0])
