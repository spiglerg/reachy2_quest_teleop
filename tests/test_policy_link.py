"""Robot <-> policy-server link: framing, request/reply, the fake backend, the background observation streamer."""

import socket
import threading
import time

import numpy as np
import pytest

from reachy2_teleop.policy_link import (
    HoldBackend,
    Observation,
    ObservationStreamer,
    PolicyBackend,
    PolicyClient,
    PolicyServer,
    PolicyServerError,
    decode_jpeg_rgb,
    encode_jpeg,
    recv_message,
    send_message,
)


def test_framing_roundtrip():
    a, b = socket.socketpair()
    payload = bytes(range(256)) * 10
    send_message(a, {"type": "x", "v": [1.5, 2]}, payload)
    header, got = recv_message(b)
    assert header == {"type": "x", "v": [1.5, 2]} and got == payload
    send_message(a, {"type": "empty"})
    assert recv_message(b) == ({"type": "empty"}, b"")
    a.close()
    b.close()


def test_jpeg_roundtrip_is_rgb():
    bgr = np.zeros((48, 64, 3), np.uint8)
    bgr[:, :, 2] = 200  # red in BGR
    rgb = decode_jpeg_rgb(encode_jpeg(bgr, 95))
    assert rgb.shape == (48, 64, 3)
    assert rgb[..., 0].mean() > 150 and rgb[..., 2].mean() < 40  # red ends up in the R channel


class _CountingBackend(PolicyBackend):
    def __init__(self):
        self.resets = []
        self.ended = []
        self.observed = []
        self.planned = 0

    def episode_end(self, meta):
        self.ended.append(meta)

    def info(self):
        return {"model": "count", "policy_fps": 10.0, "n_action_steps": 3, "action_dim": 22, "state_dim": 25, "zero_action_indices": [], "zero_state_indices": []}

    def reset(self, meta):
        self.resets.append(meta)

    def observe(self, obs: Observation):
        self.observed.append(obs)
        return {"seen": len(self.observed)}

    def plan(self, obs: Observation):
        self.planned += 1
        if obs.meta.get("boom"):
            raise RuntimeError("kaboom")
        chunk = np.tile(np.arange(22, dtype=np.float32), (3, 1)) + obs.state[0]
        return chunk, {"n": self.planned}


def _serve(backend):
    server = PolicyServer(backend, host="127.0.0.1", port=0)
    port = server.start()
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, port


def test_client_server_roundtrip_and_errors():
    backend = _CountingBackend()
    server, port = _serve(backend)
    client = PolicyClient("127.0.0.1", port, timeout_s=5.0, plan_timeout_s=5.0)
    info = client.connect()
    assert info["model"] == "count" and info["n_action_steps"] == 3 and info["type"] == "info"

    client.reset(7, {"instruction": "x"})
    assert backend.resets == [{"instruction": "x", "episode": 7}]
    client.episode_end(7, {"reason": "operator"})
    assert backend.ended == [{"reason": "operator", "episode": 7}]

    state = np.arange(25, dtype=np.float32)
    img = np.full((30, 40, 3), 90, np.uint8)
    ack = client.observe(state, img, {"left_pos": [1, 2, 3]}, t=123.0, meta={"step": 1})
    assert ack["seen"] == 1 and "ms" in ack
    obs = backend.observed[0]
    assert obs.t == 123.0 and obs.image_rgb.shape == (30, 40, 3) and obs.eef == {"left_pos": [1, 2, 3]} and obs.meta == {"step": 1}
    assert np.allclose(obs.state, state)

    ack = client.observe(state, None)  # no camera frame yet
    assert backend.observed[1].image_rgb is None

    actions, reply = client.plan(state + 1, img)
    assert actions.shape == (3, 22) and actions.dtype == np.float32 and reply["n"] == 1
    assert np.allclose(actions[0], np.arange(22) + 1)

    with pytest.raises(PolicyServerError, match="kaboom"):
        client.plan(state, img, meta={"boom": True})
    # the link survives a backend error
    actions, _ = client.plan(state, img)
    assert actions.shape == (3, 22)

    client.close()
    server.stop()


def test_hold_backend_holds_measured_pose():
    b = HoldBackend(policy_fps=10.0, n_action_steps=4)
    b.reset({})
    eef = {"left_pos": [0.3, 0.2, -0.3], "left_quat_wxyz": [0.7, 0.0, 0.7, 0.0], "right_pos": [0.3, -0.2, -0.3], "right_quat_wxyz": [1, 0, 0, 0]}
    chunk, extra = b.plan(Observation(t=1.0, state=np.ones(25, np.float32), image_rgb=None, eef=eef))
    assert chunk.shape == (4, 22) and extra["planned"] == 1
    assert np.allclose(chunk[:, 0:3], [0.3, 0.2, -0.3]) and np.allclose(chunk[:, 7:10], [0.3, -0.2, -0.3])
    assert np.allclose(chunk[:, 3:7], [0.7, 0.0, 0.7, 0.0])
    assert np.all(chunk[:, 17:19] == -1.0)  # open
    assert np.all(chunk[:, 14:17] == 0) and np.all(chunk[:, 19:22] == 0)  # head / base never commanded
    assert b.info()["zero_action_indices"] == [14, 15, 16, 19, 20, 21]


class _SlowInferBackend(_CountingBackend):
    """Fast perception, slow model: frames sent during inference must still be processed and acknowledged."""

    def __init__(self):
        super().__init__()
        self.prepared = []

    def prepare(self, obs):
        self.prepared.append(obs.t)
        return obs

    def infer(self, obs):
        time.sleep(0.6)
        return super().plan(obs)


def test_frames_are_processed_while_the_model_thinks():
    backend = _SlowInferBackend()
    server, port = _serve(backend)
    client = PolicyClient("127.0.0.1", port, timeout_s=5.0, plan_timeout_s=5.0)
    client.connect()
    client.reset(0)
    state = np.zeros(25, np.float32)
    t0 = time.monotonic()
    pending = client.plan_async(state, None, t=100.0)
    acks = [client.observe(state, None, t=101.0 + i) for i in range(3)]  # each blocks only on its own reply
    t_acks = time.monotonic() - t0
    assert not pending.done() and t_acks < 0.5, "observes must be answered before the slow inference finishes"
    assert [a["seen"] for a in acks] == [1, 2, 3]
    actions, reply = pending.result(5.0)
    assert actions.shape == (3, 22) and reply["prepare_ms"] >= 0 and reply["ms"] >= 600
    assert backend.prepared == [100.0]  # the plan frame was consumed once, first, in order
    assert [o.t for o in backend.observed] == [101.0, 102.0, 103.0]

    # a backend error inside infer is reported on the pending plan and the link survives
    with pytest.raises(PolicyServerError, match="kaboom"):
        client.plan(state, None, meta={"boom": True})
    actions, _ = client.plan(state, None)
    assert actions.shape == (3, 22)
    client.close()
    server.stop()


class _SlowBackend(_CountingBackend):
    def observe(self, obs):
        time.sleep(0.05)
        return super().observe(obs)


def test_observation_streamer_keeps_one_in_flight_and_drops_the_rest():
    backend = _SlowBackend()
    server, port = _serve(backend)
    client = PolicyClient("127.0.0.1", port)
    client.connect()
    streamer = ObservationStreamer(client)
    streamer.submit(np.zeros(25), None, {}, 0.0)  # inactive: ignored
    assert streamer.idle(1.0) and streamer.sent == 0 and streamer.dropped == 0

    streamer.set_active(True)
    n = 30
    for i in range(n):
        streamer.submit(np.full(25, i, np.float32), None, {}, float(i))
        time.sleep(0.005)
    assert streamer.idle(5.0)
    assert streamer.sent + streamer.dropped == n
    assert 2 <= streamer.sent < n  # slow server -> most frames dropped, but the stream kept going
    assert streamer.error is None and streamer.last_ack["seen"] == streamer.sent
    # the last submitted observation is the one that got through last
    assert backend.observed[-1].t == float(n - 1)
    assert len(streamer.rtt_ms) == streamer.sent

    # plan and observe share the socket without interleaving problems
    streamer.submit(np.zeros(25, np.float32), None, {}, 99.0)
    actions, _ = client.plan(np.zeros(25, np.float32), None)
    assert actions.shape == (3, 22)
    assert streamer.idle(2.0)

    streamer.set_active(False)
    streamer.close()
    client.close()
    server.stop()


def test_observation_streamer_queue_mode_keeps_every_frame_in_order():
    backend = _SlowBackend()
    server, port = _serve(backend)
    client = PolicyClient("127.0.0.1", port)
    client.connect()
    streamer = ObservationStreamer(client, mode="queue")
    streamer.set_active(True)
    for i in range(12):
        streamer.submit(np.full(25, i, np.float32), None, {}, float(i))
    assert streamer.backlog >= 8  # the slow server falls behind instead of frames being dropped
    assert streamer.idle(5.0)
    assert streamer.sent == 12 and streamer.dropped == 0 and streamer.backlog == 0
    assert [o.t for o in backend.observed] == [float(i) for i in range(12)]

    streamer.set_mode("latest")  # back to newest-wins: a burst keeps only its last frame
    for i in range(5):
        streamer.submit(np.zeros(25, np.float32), None, {}, 100.0 + i)
    assert streamer.idle(5.0)
    assert streamer.dropped > 0 and backend.observed[-1].t == 104.0

    streamer.set_active(False)
    streamer.close()
    client.close()
    server.stop()
