import threading
import time

import numpy as np

from reachy2_teleop.robot_env import _CameraWorker, _ImmediateResult


def test_camera_worker_resizes_once_and_publishes_in_timestamp_order():
    calls = []
    lock = threading.Lock()

    def fetch():
        with lock:
            calls.append(time.monotonic())
            n = len(calls)
        img = np.full((720, 960, 3), n % 255, np.uint8)
        # the 2nd request returns an OLDER frame after the 3rd one has been published
        if n == 2:
            time.sleep(0.15)
            return img, 1_000
        return img, 10_000 * n

    w = _CameraWorker("head", fetch, fps=30.0, fetchers=2, output_size=(640, 480))
    w.start()
    time.sleep(0.4)
    frames, seq = w.get()
    w.stop()
    w.join(timeout=2.0)
    assert not w.is_alive()
    assert frames is not None and frames[0].shape == (480, 640, 3) and frames[0].flags.c_contiguous
    assert frames[-1] >= 30_000  # the stale frame (ts 1000) never replaced a newer one
    assert seq >= 3
    n, t = w.pop_stats()
    assert n >= 3 and t > 0 and w.pop_stats() == (0, 0.0)


def test_camera_worker_without_output_size_passes_frames_through():
    src = np.zeros((48, 64, 3), np.uint8)
    w = _CameraWorker("torso", lambda: (src, time.time_ns()), fps=100.0)
    w.start()
    time.sleep(0.1)
    frames, _ = w.get()
    w.stop()
    w.join(timeout=1.0)
    assert frames is not None and frames[0] is src


def test_immediate_result_runs_lazily_and_propagates_errors():
    seen = []
    r = _ImmediateResult(lambda a, b: seen.append((a, b)) or a + b, 1, 2)
    assert seen == []
    assert r.result() == 3 and seen == [(1, 2)]

    def boom():
        raise ValueError("x")

    try:
        _ImmediateResult(boom).result()
    except ValueError as e:
        assert str(e) == "x"
    else:
        raise AssertionError("expected ValueError")
