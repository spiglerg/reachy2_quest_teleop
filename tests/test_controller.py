import os
import tempfile
import time

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

pytest.importorskip("reachy2_symbolic_ik")

from reachy2_teleop.calibration import Calibration  # noqa: E402
from reachy2_teleop.fake_reachy import FakeReachy  # noqa: E402
from reachy2_teleop.quest_stream import quest_pose_template  # noqa: E402
from reachy2_teleop.robot_env import Reachy2Env  # noqa: E402
from reachy2_teleop.safety import SafetyConfig  # noqa: E402
from reachy2_teleop.teleop_controller import QuestTeleopController, TeleopState  # noqa: E402
from reachy2_teleop.transforms import UNITY_TO_REACHY, pose_R, pose_pos, rotation_between_deg  # noqa: E402

RATE = 30.0


class Rig:
    """Fake robot + env + controller + a synthetic headset whose controllers we place in *robot* coordinates."""

    def __init__(self, dry_run=False, **safety_kw):
        self.fake = FakeReachy(joint_speed_dps=2000.0)
        self.fake.connect()
        self.safety = SafetyConfig(**safety_kw)
        self.env = Reachy2Env(self.fake, self.safety, control_rate_hz=RATE, dry_run=dry_run)
        self.calib = Calibration(scale=1.0, offset=[0.0, 0.0, 0.0])
        self.tmp = tempfile.mkdtemp()
        self.ctrl = QuestTeleopController(self.env, self.calib, self.safety, calib_path=os.path.join(self.tmp, "calib.json"))
        self.last = None
        self.quat = {"left": [1, 0, 0, 0], "right": [1, 0, 0, 0]}
        self.pos_reachy = {"left": None, "right": None}
        self.buttons = {}
        self.trigger = {"left": 0.0, "right": 0.0}
        self.head_quat = [1, 0, 0, 0]
        self.true_offset = np.zeros(3)  # where the Quest origin really is (robot frame); calib.offset is the *belief*
        self.place_at_hands()

    def place_at_hands(self, offset=(0, 0, 0)):
        snap = self.env.observe()
        for side, arm in (("left", snap.left), ("right", snap.right)):
            self.pos_reachy[side] = pose_pos(arm.ee_pose) + np.asarray(offset, float)

    def quest(self, **buttons):
        q = quest_pose_template()
        for side, key in (("left", "leftController"), ("right", "rightController")):
            p_unity = UNITY_TO_REACHY.T @ ((self.pos_reachy[side] - self.true_offset) / self.calib.scale)
            q[key]["pos_xyz"] = p_unity.tolist()
            q[key]["quat_wxyz"] = list(self.quat[side])
            q[key]["trigger"] = self.trigger[side]
        q["leftController"]["X"] = bool(buttons.get("X", False))
        q["leftController"]["Y"] = bool(buttons.get("Y", False))
        q["rightController"]["A"] = bool(buttons.get("A", False))
        q["rightController"]["B"] = bool(buttons.get("B", False))
        q["leftController"]["grip"] = 1.0 if buttons.get("LG", False) else 0.0
        q["rightController"]["grip"] = 1.0 if buttons.get("RG", False) else 0.0
        q["head"]["quat_wxyz"] = list(self.head_quat)
        return q

    def tick(self, age=0.0, quest=None, **buttons):
        snap = self.env.observe()
        q = self.quest(**buttons) if quest is None else quest
        action = self.ctrl.compute_action(q, age, snap, self.last)
        self.last = self.env.step(action, snapshot=snap)
        return action, self.last

    def press(self, name):
        """Press + release a button (two ticks) and return the action of the press tick."""
        a, _ = self.tick(**{name: True})
        self.tick()
        return a


def test_y_is_ignored_when_a_hand_is_off_and_each_hand_has_its_own_distance():
    rig = Rig()
    rig.place_at_hands()
    rig.pos_reachy["right"] = rig.pos_reachy["right"] + np.array([0.2, 0, 0])  # one hand forward: only that hand is off
    rig.tick()  # first message: no edges
    assert np.isclose(rig.ctrl.status.targets["left"].dist_m, 0.0, atol=1e-6)
    assert np.isclose(rig.ctrl.status.targets["right"].dist_m, 0.20, atol=1e-6)
    rig.press("Y")
    assert rig.ctrl.state == TeleopState.DISENGAGED
    assert "NOT ALIGNED" in rig.ctrl.status.message
    assert rig.ctrl.status.within["left"] and not rig.ctrl.status.within["right"]
    # height is shared: one hand 10 cm higher shows as 5 cm on each
    rig.place_at_hands()
    rig.pos_reachy["right"] = rig.pos_reachy["right"] + np.array([0, 0, 0.1])
    rig.tick()
    assert np.isclose(rig.ctrl.status.targets["left"].dist_m, 0.05, atol=1e-6) and np.isclose(rig.ctrl.status.targets["right"].dist_m, 0.05, atol=1e-6)


def test_height_offset_is_absorbed_at_engage_and_x_recentres_horizontally():
    rig = Rig()
    rig.calib.offset = [0.3, -0.1, 0.25]  # operator standing somewhere else and at a different height
    rig.tick()
    assert not rig.ctrl.status.within["left"] and not rig.ctrl.status.within["right"]  # x/y are absolute
    assert np.isclose(rig.ctrl.status.targets["left"].dist_m, np.hypot(0.3, 0.1), atol=1e-6)  # height already taken out
    rig.press("Y")
    assert rig.ctrl.state == TeleopState.DISENGAGED
    rig.press("X")  # re-centre on where the operator stands
    assert np.allclose(rig.calib.offset, [0, 0, 0], atol=1e-9)
    rig.calib.offset = [0.0, 0.0, 0.25]  # a height error alone does not block engaging
    rig.tick()
    assert rig.ctrl.status.within["left"] and rig.ctrl.status.within["right"]
    snap = rig.env.observe()
    action = rig.press("Y")
    assert rig.ctrl.state == TeleopState.ENGAGED
    assert np.allclose(rig.calib.offset, [0, 0, 0], atol=1e-9)  # offset re-aligned
    for side, arm in (("left", snap.left), ("right", snap.right)):
        pose = action.left.pose if side == "left" else action.right.pose
        assert np.linalg.norm(pose_pos(pose) - pose_pos(arm.ee_pose)) < 5e-3  # no jump
    # re-engage from a different place: robot continues from where it is
    rig.press("Y")
    assert rig.ctrl.state == TeleopState.DISENGAGED
    rig.true_offset = np.array([0.5, 0.2, -0.3])  # operator moved: controllers now report other Unity positions
    rig.tick()
    rig.press("X")  # re-centre
    tip_before = pose_pos(rig.env.observe().right.ee_pose)
    action = rig.press("Y")
    assert rig.ctrl.state == TeleopState.ENGAGED and action.right is not None
    assert np.linalg.norm(pose_pos(action.right.pose) - tip_before) < 5e-3
    for _ in range(5):
        action, _ = rig.tick()
    assert np.linalg.norm(pose_pos(action.right.pose) - tip_before) < 5e-3  # no drift while the hands stay still


def test_engage_when_matched_and_first_command_has_no_jump():
    rig = Rig()
    rig.tick()
    snap = rig.env.observe()
    action = rig.press("Y")
    assert rig.ctrl.state == TeleopState.ENGAGED
    assert action.left is not None and action.right is not None
    for side, arm in (("left", snap.left), ("right", snap.right)):
        pose = action.left.pose if side == "left" else action.right.pose
        assert np.linalg.norm(pose_pos(pose) - pose_pos(arm.ee_pose)) < 5e-3
        assert rotation_between_deg(pose_R(pose), pose_R(arm.ee_pose)) < 5e-3


def test_position_tracking_and_orientation_delta():
    rig = Rig()
    rig.tick()
    snap0 = rig.env.observe()  # the pose the orientation offset is locked to, at engage time
    ee0 = snap0.left.ee_pose
    rig.press("Y")
    # move the left controller 5 cm forward (robot x) and yaw it 30 deg to the right (unity +y)
    rig.pos_reachy["left"] = pose_pos(ee0) + np.array([0.05, 0, 0])
    a = np.radians(30) / 2
    rig.quat["left"] = [np.cos(a), 0, np.sin(a), 0]
    action, _ = rig.tick()
    assert np.allclose(pose_pos(action.left.pose), pose_pos(ee0) + [0.05, 0, 0], atol=1e-6)
    expected_R = R.from_euler("z", -30, degrees=True) * pose_R(ee0)  # world-frame delta applied to the wrist
    assert rotation_between_deg(pose_R(action.left.pose), expected_R) < 0.3  # the hold command may drift the elbow ~1 deg
    # the fake follows: after some steps the tip is where the controller is
    for _ in range(20):
        rig.tick()
    tip = pose_pos(rig.env.observe().left.ee_pose)
    assert np.linalg.norm(tip - rig.pos_reachy["left"]) < 0.005


def test_stale_headset_data_disengages_and_freezes():
    rig = Rig()
    rig.tick()
    rig.press("Y")
    assert rig.ctrl.state == TeleopState.ENGAGED
    action, res = rig.tick(age=2.0)
    assert rig.ctrl.state == TeleopState.DISENGAGED
    assert action.freeze == ("left", "right") and res.left.frozen and res.right.frozen


def test_target_jump_disengages():
    rig = Rig()
    rig.tick()
    rig.press("Y")
    rig.pos_reachy["left"] = rig.pos_reachy["left"] + np.array([0.5, 0, 0])
    action, _ = rig.tick()
    assert rig.ctrl.state == TeleopState.DISENGAGED
    assert action.freeze == ("left", "right")
    assert "jumped" in rig.ctrl.status.last_disengage_reason


def test_x_short_press_stops_while_tracking_and_b_does_not():
    rig = Rig()
    rig.tick()
    rig.press("Y")
    rig.press("B")  # dataset button: must not affect tracking
    assert rig.ctrl.state == TeleopState.ENGAGED
    rig.tick(X=True)
    assert rig.ctrl.state == TeleopState.ENGAGED  # short press acts on release
    action, res = rig.tick()
    assert rig.ctrl.state == TeleopState.DISENGAGED and action.freeze == ("left", "right") and res.left.frozen


def test_terminal_stop_request():
    rig = Rig()
    rig.tick()
    rig.press("Y")
    rig.ctrl.request("stop")
    action, res = rig.tick()
    assert rig.ctrl.state == TeleopState.DISENGAGED and res.left.frozen and res.right.frozen


def test_x_align_is_optional_and_saves_calibration():
    rig = Rig()
    rig.calib.offset = [0.1, 0.2, -0.3]  # operator standing elsewhere
    rig.tick()
    rig.press("X")  # short press: apply the alignment without engaging
    assert "ALIGNED" in rig.ctrl.status.message
    assert np.allclose(rig.calib.offset, [0, 0, 0], atol=1e-9)
    assert os.path.exists(rig.ctrl.calib_path)
    assert rig.ctrl.state == TeleopState.DISENGAGED


def test_controller_lost_holds_then_disengages():
    rig = Rig(controller_lost_hold_s=0.15)
    rig.tick()
    rig.press("Y")
    q = rig.quest()
    q["leftController"]["pos_xyz"] = [0, 0, 0]
    q["leftController"]["quat_wxyz"] = [0, 0, 0, 0]
    action, _ = rig.tick(quest=q)
    assert rig.ctrl.state == TeleopState.ENGAGED and action.left is not None  # holding the last target
    time.sleep(0.2)
    action, _ = rig.tick(quest=q)
    assert rig.ctrl.state == TeleopState.DISENGAGED


def test_head_and_gripper_mapping_and_head_toggle():
    rig = Rig()
    a = np.radians(20) / 2
    rig.head_quat = [np.cos(a), np.sin(a), 0, 0]  # unity pitch down 20 deg
    rig.trigger["right"] = 0.3
    action, _ = rig.tick()
    assert np.allclose(action.neck_rpy_deg, [0, 20, 0], atol=1e-6)
    assert np.isclose(action.right_gripper_pct, 70.0)
    # long press X toggles head tracking
    rig.tick(X=True)
    time.sleep(0.55)
    action, _ = rig.tick(X=True)
    rig.tick()
    assert rig.ctrl.status.head_tracking is False
    action, _ = rig.tick()
    assert action.neck_rpy_deg is None


def test_recording_buttons_follow_tavis_semantics():
    from reachy2_teleop.recording import MemoryRecorder

    rig = Rig()
    rec = MemoryRecorder()
    rig.ctrl.recorder = rec
    rig.tick()
    rig.tick(RG=True)  # right grip: start
    rig.tick()
    assert rec.recording
    for i in range(5):
        rec.add_frame({"action": np.zeros(22), "task": "t"})
    rig.tick(RG=True)  # right grip: stop
    rig.tick()
    assert not rec.recording and rec.buffered_frames == 5
    rig.press("A")  # save
    assert rec.episodes_saved == 1 and rec.buffered_frames == 0
    rig.tick(RG=True)
    rig.tick()
    rec.add_frame({"action": np.zeros(22), "task": "t"})
    rig.press("B")  # discard
    assert rec.buffered_frames == 0 and rec.episodes_saved == 1
    assert rig.ctrl.state == TeleopState.DISENGAGED  # none of this touched tracking


def test_saving_while_tracking_keeps_tracking():
    from reachy2_teleop.recording import MemoryRecorder

    rig = Rig()
    rec = MemoryRecorder()
    rig.ctrl.recorder = rec
    rig.tick()
    rig.press("Y")
    assert rig.ctrl.state == TeleopState.ENGAGED
    rig.tick(RG=True)
    rig.tick()
    rec.add_frame({"action": np.zeros(22)})
    action, res = rig.tick(A=True)  # the save runs in the background: no freeze, no disengage
    assert rig.ctrl.state == TeleopState.ENGAGED and not action.freeze
    assert rec.episodes_saved == 1 and "SAVING" in rig.ctrl.status.message


def test_base_control_from_sticks_only_when_enabled():
    rig = Rig()
    q = rig.quest()
    q["leftController"]["thumbstick"] = [0.0, 1.0]  # full forward
    q["rightController"]["thumbstick"] = [0.5, 0.0]  # turn right
    action, res = rig.tick(quest=q)
    assert action.base_speed is None and res.base_commanded is None
    rig.ctrl.base_enabled = True
    action, res = rig.tick(quest=q)
    assert np.isclose(action.base_speed[0], rig.safety.base_max_lin_mps)
    assert action.base_speed[1] == 0.0 and action.base_speed[2] < 0  # stick right = clockwise = negative
    assert res.base_commanded is not None and rig.fake.base_commands == 1
    # minimum-speed floor: a small deflection is raised to the floor, direction kept
    rig.safety.base_min_lin_mps = 0.4
    q["leftController"]["thumbstick"] = [0.0, 0.3]
    action, _ = rig.tick(quest=q)
    assert np.isclose(action.base_speed[0], 0.4) and action.base_speed[1] == 0.0
    rig.safety.base_min_lin_mps = 0.0
    # deadzone
    q["leftController"]["thumbstick"] = [0.05, -0.1]
    q["rightController"]["thumbstick"] = [0.0, 0.0]
    action, res = rig.tick(quest=q)
    assert np.allclose(action.base_speed, 0.0)
    # disabling stops the base explicitly once
    rig.ctrl.base_enabled = True
    q["leftController"]["thumbstick"] = [0.0, 1.0]
    rig.tick(quest=q)
    rig.ctrl.base_enabled = False
    action, res = rig.tick(quest=q)
    assert action.base_speed is None and np.allclose(res.base_commanded, 0.0)
    action, res = rig.tick(quest=q)
    assert res.base_commanded is None


def test_display_camera_follows_head_tracking_in_auto_mode():
    rig = Rig()
    assert rig.ctrl.status.display_camera == "head"
    rig.tick()
    rig.tick(X=True)
    time.sleep(0.55)
    rig.tick(X=True)
    rig.tick()
    assert rig.ctrl.status.head_tracking is False and rig.ctrl.status.display_camera == "torso"


def test_stall_report_disengages_controller():
    rig = Rig(stall_error_m=0.02, stall_timeout_s=0.2, max_ee_speed_mps=2.0)
    rig.fake.joint_speed_dps = 0.5  # robot barely moves
    rig.tick()
    rig.press("Y")
    rig.pos_reachy["right"] = rig.pos_reachy["right"] + np.array([0.06, 0, 0])
    t0 = time.time()
    while time.time() - t0 < 2.0 and rig.ctrl.state == TeleopState.ENGAGED:
        rig.tick()
        time.sleep(0.02)
    assert rig.ctrl.state == TeleopState.DISENGAGED
    assert "not following" in rig.ctrl.status.last_disengage_reason


def test_overlay_renders():
    rig = Rig(dry_run=True)
    rig.tick()
    frames = rig.fake.get_stereo_frames()[:2]
    imgs = rig.ctrl.render_overlay(frames, rig.env.observe())
    assert isinstance(imgs, list) and imgs[0].shape == (480, 640, 3)
    torso = rig.fake.get_torso_frame()
    rig.ctrl.status.display_camera = "torso"
    mono = rig.ctrl.render_overlay((torso[0], None), rig.env.observe())
    assert mono.shape == (480, 640, 3)
    assert rig.ctrl.render_overlay(None, rig.env.observe())[1].shape == (480, 640, 3)


def test_hud_text_is_drawn_at_a_depth():
    rig = Rig(dry_run=True)
    rig.tick()
    grey = np.full((480, 640, 3), 60, np.uint8)
    left, right = rig.ctrl.render_overlay((grey, grey.copy()), None)  # no snapshot: no per-eye markers, text only
    half = rig.ctrl._hud_shifts()[0]
    assert half >= 5 and abs(half - rig.fake.stereo_disparity_px(0.6, 640) / 2) <= 1
    # the right eye's text is the left eye's text moved left by the full disparity
    cols_l = np.nonzero(np.any(left != 60, axis=2))[1]
    cols_r = np.nonzero(np.any(right != 60, axis=2))[1]
    assert abs((cols_l.mean() - cols_r.mean()) - 2 * half) < 1.5
    # depth 0: flat text, identical in both eyes
    rig.ctrl.hud_depth_m = 0.0
    rig.ctrl._hud_shift = None
    l2, r2 = rig.ctrl.render_overlay((grey, grey.copy()), None)
    assert np.array_equal(l2, r2)


def test_recording_buttons_are_refused_while_saving():
    from reachy2_teleop.recording import MemoryRecorder

    class SavingRecorder(MemoryRecorder):
        saving = property(lambda self: True)

    rig = Rig(dry_run=True)
    rec = SavingRecorder()
    rig.ctrl.recorder = rec
    rig.tick()
    rig.tick(RG=True)  # right grip: would start a recording
    rig.tick()
    assert not rec.recording and "still saving" in rig.ctrl.status.message
    rec.buffer = [{"x": 1}]
    rig.tick(B=True)  # discard refused
    rig.tick()
    assert len(rec.buffer) == 1 and "cannot discard" in rig.ctrl.status.message
    rig.tick(A=True)  # save refused
    rig.tick()
    assert "already saving" in rig.ctrl.status.message


def test_torso_display_blocks_head_tracking():
    rig = Rig()
    rig.ctrl = QuestTeleopController(rig.env, rig.calib, rig.safety, head_tracking=True, display_camera="torso", calib_path=os.path.join(rig.tmp, "calib.json"))
    assert rig.ctrl.status.head_tracking is False and rig.ctrl.status.display_camera == "torso"
    a = np.radians(20) / 2
    rig.head_quat = [np.cos(a), np.sin(a), 0, 0]  # the operator looks down: the head must not follow
    action, _ = rig.tick()
    assert action.neck_rpy_deg is None
    # a long X press cannot turn it on either
    rig.tick(X=True)
    time.sleep(0.55)
    rig.tick(X=True)
    action, _ = rig.tick()
    assert rig.ctrl.status.head_tracking is False and action.neck_rpy_deg is None
    assert "torso camera" in rig.ctrl.status.message
