"""TCP link to the TAVIS Quest teleoperation app.

Protocol (unchanged from TAVIS, see ``quest_app/README.md`` there):

* **Video, port 9500 (host -> headset)**: per frame a little-endian header
  ``<IQBI`` = (frame_id, timestamp_ms, num_cams=1, jpeg_size) followed by the
  JPEG, or ``<IQBII`` = (frame_id, timestamp_ms, num_cams=2, left_size,
  right_size) followed by the two JPEGs for stereo.
* **Pose, port 9501 (headset -> host)**: ``<I`` size prefix + UTF-8 JSON with
  keys ``head``, ``leftController``, ``rightController`` (each ``pos_xyz``,
  ``quat_wxyz`` in Unity axes) plus buttons ``X``/``Y`` (left), ``A``/``B``
  (right), analog ``trigger``/``grip`` and ``thumbstick`` on both controllers.

Both ports are reached through ``adb forward`` on 127.0.0.1. The Quest app is
the TCP *server*; this module is the client (same as TAVIS).
"""

from __future__ import annotations

import json
import socket
import struct
import threading
import time
from typing import Callable, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

Frame = Union[np.ndarray, Sequence[np.ndarray]]


class FrameBuffer:
    """Thread-safe holder for the latest frame(s) to stream to the headset.

    Frames are BGR uint8 (OpenCV convention). Pass a single image for mono or
    a ``[left, right]`` pair for stereo.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame: Optional[Frame] = None
        self._seq = 0

    def publish(self, frame: Frame) -> None:
        with self._lock:
            self._frame = frame
            self._seq += 1

    def get(self) -> Tuple[Optional[Frame], int]:
        with self._lock:
            return self._frame, self._seq


class QuestLink:
    """Client for the Quest app: streams frames out, receives poses in.

    Usage::

        link = QuestLink(frame_buffer)
        link.connect()          # blocks until both sockets connect (or raises)
        link.start()
        ...
        data, age_s = link.get_latest_pose()
        ...
        link.close()
    """

    def __init__(
        self,
        frame_buffer: FrameBuffer,
        host: str = "127.0.0.1",
        video_port: int = 9500,
        pose_port: int = 9501,
        frame_width: int = 640,
        frame_height: int = 480,
        jpeg_quality: int = 80,
        max_video_fps: float = 30.0,
        connect_timeout_s: float = 10.0,
    ) -> None:
        self.frame_buffer = frame_buffer
        self.host = host
        self.video_port = video_port
        self.pose_port = pose_port
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.jpeg_quality = jpeg_quality
        self.max_video_fps = max_video_fps
        self.connect_timeout_s = connect_timeout_s

        self._video_socket: Optional[socket.socket] = None
        self._pose_socket: Optional[socket.socket] = None
        self._running = False
        self._threads: list[threading.Thread] = []

        self._pose_lock = threading.Lock()
        self._last_pose: Optional[dict] = None
        self._last_pose_time: float = 0.0  # time.monotonic() of reception
        self._pose_count = 0
        self._video_frames_sent = 0
        self._video_bytes_sent = 0
        self.error: Optional[str] = None

    # ------------------------------------------------------------------ lifecycle
    def connect(self) -> None:
        self._video_socket = socket.create_connection((self.host, self.video_port), timeout=self.connect_timeout_s)
        self._video_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._video_socket.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 65536)
        self._video_socket.settimeout(None)

        self._pose_socket = socket.create_connection((self.host, self.pose_port), timeout=self.connect_timeout_s)
        self._pose_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._pose_socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
        self._pose_socket.settimeout(1.0)

    def start(self) -> None:
        if self._video_socket is None or self._pose_socket is None:
            raise RuntimeError("call connect() first")
        self._running = True
        self._threads = [
            threading.Thread(target=self._video_send_loop, name="quest-video", daemon=True),
            threading.Thread(target=self._pose_receive_loop, name="quest-pose", daemon=True),
        ]
        for t in self._threads:
            t.start()

    def close(self) -> None:
        self._running = False
        for s in (self._video_socket, self._pose_socket):
            if s is not None:
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    s.close()
                except OSError:
                    pass
        self._video_socket = None
        self._pose_socket = None
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []

    @property
    def is_running(self) -> bool:
        return self._running and all(t.is_alive() for t in self._threads)

    # ------------------------------------------------------------------ pose access
    def get_latest_pose(self) -> Tuple[Optional[dict], float]:
        """Return (latest pose dict or None, age in seconds since it was received)."""
        with self._pose_lock:
            if self._last_pose is None:
                return None, float("inf")
            return self._last_pose, time.monotonic() - self._last_pose_time

    @property
    def stats(self) -> dict:
        return {
            "poses_received": self._pose_count,
            "video_frames_sent": self._video_frames_sent,
            "video_MB_sent": self._video_bytes_sent / 1e6,
        }

    # ------------------------------------------------------------------ threads
    def _encode(self, img: np.ndarray) -> bytes:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if img.shape[1] != self.frame_width or img.shape[0] != self.frame_height:
            img = cv2.resize(img, (self.frame_width, self.frame_height), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.jpeg_quality)])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        return buf.tobytes()

    def _video_send_loop(self) -> None:
        frame_id = 0
        last_seq = -1
        min_period = 1.0 / self.max_video_fps if self.max_video_fps > 0 else 0.0
        try:
            while self._running:
                t0 = time.monotonic()
                frame, seq = self.frame_buffer.get()
                if frame is None or seq == last_seq:
                    time.sleep(0.002)
                    continue
                last_seq = seq
                frame_id += 1
                timestamp_ms = int(time.time() * 1000)

                if isinstance(frame, (list, tuple)):
                    if len(frame) == 2:
                        left = self._encode(frame[0])
                        right = self._encode(frame[1])
                        payload = struct.pack("<IQBII", frame_id, timestamp_ms, 2, len(left), len(right)) + left + right
                    elif len(frame) == 1:
                        jpg = self._encode(frame[0])
                        payload = struct.pack("<IQBI", frame_id, timestamp_ms, 1, len(jpg)) + jpg
                    else:
                        raise ValueError("frame list must have 1 or 2 images")
                else:
                    jpg = self._encode(frame)
                    payload = struct.pack("<IQBI", frame_id, timestamp_ms, 1, len(jpg)) + jpg

                sock = self._video_socket
                if sock is None:
                    break
                sock.sendall(payload)
                self._video_frames_sent += 1
                self._video_bytes_sent += len(payload)

                elapsed = time.monotonic() - t0
                if min_period > elapsed:
                    time.sleep(min_period - elapsed)
        except Exception as e:  # noqa: BLE001 - report and stop the link
            if self._running:
                self.error = f"video send error: {e!r}"
                print(f"[QuestLink] {self.error}")
        finally:
            self._running = False

    def _pose_receive_loop(self) -> None:
        buffer = bytearray()
        try:
            while self._running:
                sock = self._pose_socket
                if sock is None:
                    break
                try:
                    data = sock.recv(65536)
                except socket.timeout:
                    continue
                if not data:
                    raise ConnectionError("pose socket closed by the headset")
                buffer.extend(data)
                while len(buffer) >= 4:
                    size = struct.unpack("<I", buffer[:4])[0]
                    if size > 1_000_000:
                        raise ValueError(f"implausible pose message size {size}; protocol desync")
                    if len(buffer) < 4 + size:
                        break
                    msg = bytes(buffer[4 : 4 + size])
                    del buffer[: 4 + size]
                    try:
                        pose = json.loads(msg.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        continue
                    if not isinstance(pose, dict) or "leftController" not in pose:
                        continue
                    with self._pose_lock:
                        self._last_pose = pose
                        self._last_pose_time = time.monotonic()
                        self._pose_count += 1
        except Exception as e:  # noqa: BLE001
            if self._running:
                self.error = f"pose receive error: {e!r}"
                print(f"[QuestLink] {self.error}")
        finally:
            self._running = False


def quest_pose_template() -> dict:
    """A neutral pose message in the app's JSON layout (handy for tests and simulators)."""
    ctrl = {
        "pos_xyz": [0.0, 0.0, 0.0],
        "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
        "trigger": 0.0,
        "grip": 0.0,
        "thumbstick": [0.0, 0.0],
    }
    left = dict(ctrl, X=False, Y=False)
    right = dict(ctrl, A=False, B=False)
    return {
        "head": {"pos_xyz": [0.0, 1.6, 0.0], "quat_wxyz": [1.0, 0.0, 0.0, 0.0]},
        "leftController": left,
        "rightController": right,
        "timestamp": int(time.time() * 1000),
    }


PoseSource = Callable[[], Tuple[Optional[dict], float]]
