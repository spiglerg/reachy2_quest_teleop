"""Reachy2SDKRobot against a mock of the reachy2_sdk object model (no robot needed)."""

import types

import numpy as np

from reachy2_teleop.robot_interface import Reachy2SDKRobot


class _Joint:
    def __init__(self, pos):
        self.present_position = pos
        self.goal_position = None


def _mock_arm(offset):
    arm = types.SimpleNamespace()
    arm.shoulder = types.SimpleNamespace(pitch=_Joint(offset + 1), roll=_Joint(offset + 2))
    arm.elbow = types.SimpleNamespace(yaw=_Joint(offset + 3), pitch=_Joint(offset + 4))
    arm.wrist = types.SimpleNamespace(roll=_Joint(offset + 5), pitch=_Joint(offset + 6), yaw=_Joint(offset + 7))
    arm.gripper = types.SimpleNamespace(present_position=_Joint(99), opening=42.0, is_on=lambda: True)
    # what the SDK's `arm.joints` returns: the 7 arm joints AND the gripper (8 entries)
    arm.joints = {
        "shoulder.pitch": arm.shoulder.pitch,
        "shoulder.roll": arm.shoulder.roll,
        "elbow.yaw": arm.elbow.yaw,
        "elbow.pitch": arm.elbow.pitch,
        "wrist.roll": arm.wrist.roll,
        "wrist.pitch": arm.wrist.pitch,
        "wrist.yaw": arm.wrist.yaw,
        "gripper": arm.gripper,
    }
    return arm


def test_arm_joints_exclude_the_gripper_and_keep_sdk_order():
    robot = Reachy2SDKRobot("mock")
    robot._arms = {"left": _mock_arm(0), "right": _mock_arm(10)}
    q = robot.get_arm_joints("right")
    assert q.shape == (7,) and np.allclose(q, [11, 12, 13, 14, 15, 16, 17])
    robot.stage_arm_goal("left", np.arange(7, dtype=float))
    staged = [j.goal_position for j in robot._arm_joint_objects(robot._arms["left"])]
    assert staged == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert robot._arms["left"].gripper.present_position.goal_position is None  # gripper untouched


def test_base_speed_keeper_streams_continuously_and_zeroes_when_stale():
    import time

    from reachy2_teleop.robot_interface import _BaseSpeedKeeper

    sent = []
    keeper = _BaseSpeedKeeper(lambda vx, vy, vt: sent.append((vx, vy, vt)), period_s=0.02, stale_s=0.15)
    keeper.start()
    try:
        keeper.set(0.1, 0.0, 5.0)
        time.sleep(0.12)
        assert sum(1 for c in sent if c[0] == 0.1) >= 4  # refreshed while fresh
        time.sleep(0.25)  # control loop silent: zeros keep flowing (base stays in cmd_vel at velocity 0)
        recent = sent[-3:]
        assert all(c == (0.0, 0.0, 0.0) for c in recent)
        keeper.set(0.0, 0.0, 0.0)  # sticks at rest: still streaming zeros
        time.sleep(0.06)
        assert len(sent) > 10 and sent[-1] == (0.0, 0.0, 0.0)
    finally:
        keeper.stop()
    assert sent[-1] == (0.0, 0.0, 0.0)  # final zero on stop


def _mock_stereo_camera(fx, baseline, width, rectified=True):
    P_l = np.array([[fx, 0, width / 2, 0], [0, fx, 360, 0], [0, 0, 1, 0]], float)
    P_r = P_l.copy()
    if rectified:
        P_r[0, 3] = -fx * baseline  # OpenCV/ROS convention for the right camera of a rectified pair
    K = P_l[:, :3].copy()
    T = {"LEFT": np.eye(4), "RIGHT": np.eye(4)}
    T["RIGHT"][1, 3] = -baseline

    def params(view):
        return (720, width, "plumb_bob", np.zeros(5), K, np.eye(3), P_l if view.name == "LEFT" else P_r)

    return types.SimpleNamespace(get_parameters=params, get_extrinsics=lambda view: T[view.name])


def test_stereo_disparity_from_the_camera_calibration():
    fx, baseline, width = 500.0, 0.065, 960
    for rectified in (True, False):  # baseline from P_right, or from the extrinsics when P carries none
        robot = Reachy2SDKRobot("mock")
        robot.reachy = types.SimpleNamespace(cameras=types.SimpleNamespace(teleop=_mock_stereo_camera(fx, baseline, width, rectified)))
        d = robot.stereo_disparity_px(0.6, 640)
        assert d is not None and abs(d - fx * baseline / 0.6 * (640 / width)) < 1e-6
        assert robot.stereo_disparity_px(0.0, 640) is None
    robot = Reachy2SDKRobot("mock")
    robot.reachy = types.SimpleNamespace(cameras=None)
    assert robot.stereo_disparity_px(0.6, 640) is None


def test_sdk_inactivity_reminder_is_disabled_after_connect_side_effects():
    import threading

    calls = []

    class _Sdk:
        def __init__(self):
            self._inactivity_timer = threading.Timer(60.0, lambda: None)
            self._inactivity_timer.start()

        def _check_inactivity_from_user(self, timeout=60.0):
            calls.append(timeout)

    robot = Reachy2SDKRobot("mock")
    robot.reachy = _Sdk()
    timer = robot.reachy._inactivity_timer
    robot._disable_sdk_inactivity_reminder()
    robot.reachy._check_inactivity_from_user()  # what the SDK's __getattribute__ hook calls on every access
    assert calls == [] and timer.finished.is_set()
    # a reachy object without the hook is left alone
    robot.reachy = types.SimpleNamespace()
    robot._disable_sdk_inactivity_reminder()


def test_camera_frames_are_decoded_from_the_sdk_compressed_jpeg():
    import cv2

    from reachy2_sdk.media.camera import CameraView

    img = np.zeros((48, 64, 3), np.uint8)
    img[:, :32, 2] = 200  # red left half, BGR order
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert ok
    seen = []

    class _Cam:
        def get_compressed_frame(self, view=None):
            seen.append(view)
            return bytes(jpg), 123_000_000

        def get_frame(self, *a, **k):  # the SDK's decode+copy path is not used
            raise AssertionError("get_frame should not be called")

    robot = Reachy2SDKRobot("mock")
    robot._cams = types.SimpleNamespace(teleop=_Cam(), depth=_Cam())
    left, right, ts = robot.get_stereo_frames()
    assert left.shape == (48, 64, 3) and right.shape == (48, 64, 3) and ts == 123_000_000
    assert left[10, 5].argmax() == 2 and left[10, 50].max() < 40  # colours survive the round trip in BGR
    assert set(seen) == {CameraView.LEFT, CameraView.RIGHT}
    torso, ts2 = robot.get_torso_frame()
    assert torso.shape == (48, 64, 3) and ts2 == 123_000_000 and seen[-1] is None
    # no camera manager (fake robot without cameras): None, no crash
    robot._cams = None
    assert robot.get_stereo_frames() is None and robot.get_torso_frame() is None
