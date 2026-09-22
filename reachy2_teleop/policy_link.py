"""Robot <-> policy-server link: observations out at the control rate, action chunks back on demand.

The robot side (:class:`PolicyClient`, in the control loop on the laptop) and the model side
(:class:`PolicyServer` + a :class:`PolicyBackend`, on the GPU machine behind an ssh tunnel) share
one TCP connection. Everything here is stdlib + numpy (+ OpenCV or PIL for JPEG), so the module is
importable in any environment.

Wire format, one message at a time::

    uint32 header_len | uint32 payload_len | header (UTF-8 JSON) | payload (raw bytes)

Every request carries a ``seq`` number and every reply echoes it, so replies may come back out of
order: an ``observe`` sent while a ``plan`` is being computed is acknowledged before the chunk.

======== ======================================================= ========================================
request  header fields (+ payload)                               reply
======== ======================================================= ========================================
hello    protocol                                                info: model, policy_fps, n_action_steps,
                                                                 action_dim, state_dim, zero_*_indices, ...
reset    episode, meta                                           ok
episode_end  episode, meta                                       ok (server flushes per-episode outputs)
observe  t, state[], eef{}, image{encoding} + JPEG payload       ack {ms, ...backend extras}
plan     same as observe                                         chunk {actions [[...]...], ms, prepare_ms, ...}
======== ======================================================= ========================================

Any failure inside the backend is returned as ``{"type": "error", "message": ...}`` and raised on
the client as :class:`PolicyServerError`; the connection stays usable.

Semantics (the backend contract, see :class:`PolicyBackend`): the client sends *every* observation
it can (``observe``), so a stateful perception stack (a tracker with temporal memory) sees the whole
episode, and asks for a new action chunk (``plan``) only when the previous one is exhausted. The
server processes frames strictly in the order they were sent, on one *perception* thread; the
model inference of a ``plan`` runs on a second thread, so the frames sent while the model thinks
are still tracked. The robot holds still meanwhile; that pause is the usual price of chunked
policies.
"""

from __future__ import annotations

import collections
import json
import logging
import queue
import socket
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)

PROTOCOL = 2
_HEADER = struct.Struct("!II")
DEFAULT_PORT = 5555

# what a Reachy 2 policy trained by POUCH's train_policy.py never sees and never controls
REACHY2_ZERO_ACTION_INDICES = (14, 15, 16, 19, 20, 21)  # head rpy, base velocity
REACHY2_ZERO_STATE_INDICES = (14, 15, 16, 19, 20, 21, 22, 23, 24)  # neck rpy, base odometry + velocity


class PolicyLinkError(RuntimeError):
    """Transport problem (connection lost, timeout, malformed message)."""


class PolicyServerError(RuntimeError):
    """The server processed the request but the backend raised; the message is the server's."""


# ----------------------------------------------------------------------------------------- framing
def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(n - len(buf), 1 << 20))
        if not chunk:
            raise PolicyLinkError("connection closed")
        buf += chunk
    return bytes(buf)


def send_message(sock: socket.socket, header: Dict[str, Any], payload: bytes = b"") -> None:
    h = json.dumps(header, separators=(",", ":")).encode("utf-8")
    sock.sendall(_HEADER.pack(len(h), len(payload)) + h + payload)


def recv_message(sock: socket.socket) -> Tuple[Dict[str, Any], bytes]:
    hlen, plen = _HEADER.unpack(_recv_exact(sock, _HEADER.size))
    if hlen > (1 << 24) or plen > (1 << 28):
        raise PolicyLinkError(f"implausible message size (header {hlen} B, payload {plen} B)")
    header = json.loads(_recv_exact(sock, hlen).decode("utf-8"))
    payload = _recv_exact(sock, plen) if plen else b""
    return header, payload


# ----------------------------------------------------------------------------------------- images
def encode_jpeg(image_bgr: np.ndarray, quality: int = 90) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(image_bgr), [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise PolicyLinkError("JPEG encoding failed")
    return buf.tobytes()


def decode_jpeg_rgb(data: bytes) -> np.ndarray:
    """JPEG bytes -> RGB uint8 (H, W, 3). OpenCV if available, otherwise PIL."""
    try:
        import cv2

        img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise PolicyLinkError("JPEG decoding failed")
        return np.ascontiguousarray(img[:, :, ::-1])
    except ImportError:
        import io

        from PIL import Image

        return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


# ----------------------------------------------------------------------------------------- data
@dataclass
class Observation:
    """One control-tick observation as the backend receives it (already decoded)."""

    t: float  # client wall-clock time (time.time()) of the observation
    state: np.ndarray  # (state_dim,) float32, lerobot ``observation.state`` layout (zeroed dims applied)
    image_rgb: Optional[np.ndarray]  # (H, W, 3) uint8 or None when the camera was not ready
    eef: Dict[str, Any] = field(default_factory=dict)  # measured tip poses: {left,right}_{pos,quat_wxyz} (+ grippers)
    meta: Dict[str, Any] = field(default_factory=dict)  # anything else the client attached (episode, step, ...)


class PolicyBackend:
    """What a model has to provide. One episode at a time.

    * :meth:`info` describes the policy (cadence, chunk length, dims, zeroed indices); the client sizes its loop
      from it.
    * :meth:`reset` starts an episode (clear queues, tracker memory, ...).
    * :meth:`observe` receives one frame and returns nothing but diagnostics. Stateful perception goes here.
    * :meth:`prepare` receives the frame a chunk is requested from and returns whatever :meth:`infer` needs;
      like ``observe`` it runs on the perception thread, in frame order, so a stateful perception consumes
      this frame exactly once here.
    * :meth:`infer` turns that into the next chunk ``(n, action_dim)`` in the dataset's action layout, executed
      by the client at ``policy_fps``. It runs on a second thread, concurrently with the ``observe`` / ``prepare``
      calls of the frames that arrive meanwhile, so it must not touch the perception state.
    * :meth:`plan` is the one-call form (perception + inference) that the defaults route to: a stateless backend
      can implement only ``plan``; a stateful one implements ``observe`` + ``prepare`` + ``infer``.
    """

    def info(self) -> Dict[str, Any]:
        raise NotImplementedError

    def reset(self, meta: Dict[str, Any]) -> None:  # noqa: B027
        pass

    def episode_end(self, meta: Dict[str, Any]) -> None:  # noqa: B027
        """The client stopped the rollout (or disconnected): flush per-episode outputs such as debug videos."""

    def observe(self, obs: Observation) -> Dict[str, Any]:
        return {}

    def prepare(self, obs: Observation) -> Any:
        return obs

    def infer(self, prepared: Any) -> Tuple[np.ndarray, Dict[str, Any]]:
        return self.plan(prepared)

    def plan(self, obs: Observation) -> Tuple[np.ndarray, Dict[str, Any]]:
        raise NotImplementedError

    def close(self) -> None:  # noqa: B027
        pass


class HoldBackend(PolicyBackend):
    """Fake policy for rehearsals without a model: holds the measured hand poses (plus an optional slow circle
    of radius ``wiggle_m`` and a gripper sweep so that motion is visible), zero head/base. Any state dim works."""

    def __init__(self, policy_fps: float = 13.9, n_action_steps: int = 8, action_dim: int = 22, state_dim: int = 25, wiggle_m: float = 0.0, plan_delay_s: float = 0.0, observe_delay_s: float = 0.0, frame_stride: int = 1) -> None:
        self.policy_fps = float(policy_fps)
        self.n_action_steps = int(n_action_steps)
        self.action_dim = int(action_dim)
        self.state_dim = int(state_dim)
        self.wiggle_m = float(wiggle_m)
        self.plan_delay_s = float(plan_delay_s)  # fake "inference" time
        self.observe_delay_s = float(observe_delay_s)  # fake per-frame perception time
        self.frame_stride = int(frame_stride)  # ask the client for one frame in N (see PouchBackend --frame-stride)
        self.observed = 0
        self.planned = 0
        self._t0: Optional[float] = None

    def info(self) -> Dict[str, Any]:
        return {
            "model": "hold",
            "checkpoint": None,
            "policy_fps": self.policy_fps,
            "n_action_steps": self.n_action_steps,
            "horizon": 2 * self.n_action_steps,
            "n_obs_steps": 1,
            "action_dim": self.action_dim,
            "state_dim": self.state_dim,
            "zero_action_indices": list(REACHY2_ZERO_ACTION_INDICES),
            "zero_state_indices": list(REACHY2_ZERO_STATE_INDICES),
            "image_key": None,
            "dataset_name": None,
            "frame_stride": self.frame_stride,
        }

    def reset(self, meta: Dict[str, Any]) -> None:
        self.observed = 0
        self.planned = 0
        self._t0 = None

    def observe(self, obs: Observation) -> Dict[str, Any]:
        if self.observe_delay_s > 0:
            time.sleep(self.observe_delay_s)
        self.observed += 1
        return {"observed": self.observed}

    def prepare(self, obs: Observation) -> Observation:
        if self.observe_delay_s > 0:
            time.sleep(self.observe_delay_s)
        self.observed += 1  # the plan frame is a frame like any other
        return obs

    def infer(self, obs: Observation) -> Tuple[np.ndarray, Dict[str, Any]]:
        self.planned += 1
        if self._t0 is None:
            self._t0 = obs.t
        if self.plan_delay_s > 0:
            time.sleep(self.plan_delay_s)
        a = np.zeros(self.action_dim, dtype=np.float32)
        eef = obs.eef or {}
        n = self.n_action_steps
        chunk = np.zeros((n, self.action_dim), dtype=np.float32)
        for k in range(n):
            tk = obs.t - self._t0 + (k + 1) / self.policy_fps
            for i, side in enumerate(("left", "right")):
                pos = np.asarray(eef.get(f"{side}_pos", [0.3, 0.2 if side == "left" else -0.2, -0.3]), dtype=np.float64)
                quat = np.asarray(eef.get(f"{side}_quat_wxyz", [1.0, 0.0, 0.0, 0.0]), dtype=np.float64)
                if self.wiggle_m > 0:
                    w = 2 * np.pi / 6.0  # one circle every 6 s in the y-z plane
                    pos = pos + self.wiggle_m * np.array([0.0, np.sin(w * tk), np.cos(w * tk) - 1.0])
                a[7 * i : 7 * i + 3] = pos
                a[7 * i + 3 : 7 * i + 7] = quat
            grip = -np.cos(2 * np.pi * tk / 8.0) if self.wiggle_m > 0 else -1.0  # -1 open ... +1 closed
            a[17] = a[18] = grip
            chunk[k] = a
        return chunk, {"planned": self.planned}

    def plan(self, obs: Observation) -> Tuple[np.ndarray, Dict[str, Any]]:
        return self.infer(self.prepare(obs))


# ----------------------------------------------------------------------------------------- server
class PolicyServer:
    """Serves one :class:`PolicyBackend` to one client at a time (a robot). ``port=0`` picks a free port.

    Per connection: the socket thread only reads; a *perception* thread handles every request in arrival order
    (``observe`` and the ``prepare`` half of ``plan``); the ``infer`` half of a ``plan`` runs on its own thread
    and answers when done, while the perception thread already works on the next frames."""

    def __init__(self, backend: PolicyBackend, host: str = "127.0.0.1", port: int = DEFAULT_PORT) -> None:
        self.backend = backend
        self.host = host
        self.port = port
        self._sock: Optional[socket.socket] = None
        self._stop = threading.Event()
        self.connections = 0

    def start(self) -> int:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((self.host, self.port))
        s.listen(1)
        s.settimeout(0.5)
        self._sock = s
        self.port = s.getsockname()[1]
        return self.port

    def stop(self) -> None:
        self._stop.set()

    def serve_forever(self) -> None:
        if self._sock is None:
            self.start()
        assert self._sock is not None
        log.info("policy server listening on %s:%d (%s)", self.host, self.port, type(self.backend).__name__)
        try:
            while not self._stop.is_set():
                try:
                    conn, addr = self._sock.accept()
                except socket.timeout:
                    continue
                self.connections += 1
                log.info("client connected from %s:%d", *addr)
                try:
                    self._serve_connection(conn)
                finally:
                    conn.close()
                    log.info("client disconnected")
        finally:
            self._sock.close()
            self.backend.close()

    def _serve_connection(self, conn: socket.socket) -> None:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.settimeout(0.5)
        inbox: "queue.Queue[Optional[Tuple[Dict[str, Any], bytes]]]" = queue.Queue()
        send_lock = threading.Lock()
        worker = threading.Thread(target=self._perception_loop, args=(conn, inbox, send_lock), name="policy-perception", daemon=True)
        worker.start()
        try:
            while not self._stop.is_set():
                try:
                    inbox.put(recv_message(conn))
                except socket.timeout:
                    continue
                except (PolicyLinkError, ConnectionError, OSError):
                    return
        finally:
            inbox.put(None)
            worker.join(timeout=30.0)
            try:
                self.backend.episode_end({"reason": "disconnect"})  # flush whatever the last episode produced
            except Exception as e:  # noqa: BLE001
                log.warning("episode_end on disconnect failed: %r", e)

    def _send(self, conn: socket.socket, lock: threading.Lock, reply: Dict[str, Any]) -> None:
        try:
            with lock:
                send_message(conn, reply)
        except (ConnectionError, OSError) as e:
            log.debug("reply could not be sent: %r", e)

    def _perception_loop(self, conn: socket.socket, inbox: "queue.Queue", send_lock: threading.Lock) -> None:
        infer_thread: Optional[threading.Thread] = None
        while True:
            item = inbox.get()
            if item is None:
                break
            header, payload = item
            seq = header.get("seq")
            kind = header.get("type")
            t0 = time.monotonic()
            try:
                if kind == "plan":
                    if infer_thread is not None and infer_thread.is_alive():
                        infer_thread.join()  # the client waits for a chunk before asking for the next one; be safe anyway
                    obs = self._decode_observation(header, payload)
                    prepared = self.backend.prepare(obs)
                    prepare_ms = round(1000 * (time.monotonic() - t0), 1)

                    def run_inference(prepared=prepared, seq=seq, t0=t0, prepare_ms=prepare_ms) -> None:
                        try:
                            actions, extra = self.backend.infer(prepared)
                            actions = np.asarray(actions, dtype=np.float32)
                            if actions.ndim != 2:
                                raise PolicyServerError(f"backend returned shape {actions.shape}, expected (n, action_dim)")
                            reply = {"type": "chunk", "seq": seq, "actions": actions.tolist(), "prepare_ms": prepare_ms}
                            reply.update({k: v for k, v in (extra or {}).items() if not k.startswith("_")})
                            reply["ms"] = round(1000 * (time.monotonic() - t0), 1)
                        except Exception as e:  # noqa: BLE001
                            log.exception("backend error in infer")
                            reply = {"type": "error", "seq": seq, "message": f"{type(e).__name__}: {e}"}
                        self._send(conn, send_lock, reply)

                    infer_thread = threading.Thread(target=run_inference, name="policy-inference", daemon=True)
                    infer_thread.start()
                    continue
                if kind in ("reset", "episode_end") and infer_thread is not None and infer_thread.is_alive():
                    infer_thread.join()
                reply = self._dispatch(header, payload)
                reply["seq"] = seq
                reply["ms"] = round(1000 * (time.monotonic() - t0), 1)
            except Exception as e:  # noqa: BLE001 - the backend's problem is reported, the link survives
                log.exception("backend error on %r", kind)
                reply = {"type": "error", "seq": seq, "message": f"{type(e).__name__}: {e}"}
            self._send(conn, send_lock, reply)
        if infer_thread is not None and infer_thread.is_alive():
            infer_thread.join()

    def _dispatch(self, header: Dict[str, Any], payload: bytes) -> Dict[str, Any]:
        kind = header.get("type")
        if kind == "hello":
            if int(header.get("protocol", -1)) != PROTOCOL:
                raise PolicyServerError(f"protocol mismatch: client {header.get('protocol')}, server {PROTOCOL}")
            info = dict(self.backend.info())
            info.update({"type": "info", "protocol": PROTOCOL})
            return info
        if kind == "reset":
            self.backend.reset(dict(header.get("meta") or {}, episode=header.get("episode")))
            return {"type": "ok"}
        if kind == "episode_end":
            self.backend.episode_end(dict(header.get("meta") or {}, episode=header.get("episode")))
            return {"type": "ok"}
        if kind == "observe":
            extra = self.backend.observe(self._decode_observation(header, payload)) or {}
            reply = {"type": "ack"}
            reply.update({k: v for k, v in extra.items() if not k.startswith("_")})
            return reply
        raise PolicyServerError(f"unknown request type {kind!r}")

    @staticmethod
    def _decode_observation(header: Dict[str, Any], payload: bytes) -> Observation:
        image = None
        img_hdr = header.get("image")
        if img_hdr and payload:
            enc = img_hdr.get("encoding", "jpeg")
            if enc == "jpeg":
                image = decode_jpeg_rgb(payload)
            elif enc == "raw_rgb":
                image = np.frombuffer(payload, dtype=np.uint8).reshape(img_hdr["shape"])
            else:
                raise PolicyServerError(f"unknown image encoding {enc!r}")
        return Observation(
            t=float(header.get("t", time.time())),
            state=np.asarray(header.get("state", []), dtype=np.float32),
            image_rgb=image,
            eef=dict(header.get("eef") or {}),
            meta=dict(header.get("meta") or {}),
        )


# ----------------------------------------------------------------------------------------- client
class PendingReply:
    """A reply that has not arrived yet (filled by the client's reader thread)."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.sent_at = time.monotonic()
        self._event = threading.Event()
        self._header: Optional[Dict[str, Any]] = None
        self._error: Optional[Exception] = None

    def _set(self, header: Optional[Dict[str, Any]], error: Optional[Exception] = None) -> None:
        self._header, self._error = header, error
        self._event.set()

    def done(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout: Optional[float]) -> Dict[str, Any]:
        if not self._event.wait(timeout):
            raise PolicyLinkError(f"policy server did not answer {self.kind!r} within {timeout} s")
        if self._error is not None:
            raise self._error
        assert self._header is not None
        if self._header.get("type") == "error":
            raise PolicyServerError(str(self._header.get("message", "unknown server error")))
        return self._header


class PendingPlan:
    """A ``plan`` in flight; :meth:`result` gives ``(actions, reply)``."""

    def __init__(self, reply: PendingReply) -> None:
        self._reply = reply
        self.sent_at = reply.sent_at

    def done(self) -> bool:
        return self._reply.done()

    def result(self, timeout: Optional[float] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        header = dict(self._reply.wait(timeout))
        actions = np.asarray(header.pop("actions"), dtype=np.float32)
        return actions, header


class PolicyClient:
    """Robot-side end of the link. Requests are numbered and answered asynchronously by a reader thread, so a
    background :class:`ObservationStreamer` keeps sending frames while a :meth:`plan_async` is outstanding. The
    blocking calls (:meth:`observe`, :meth:`plan`, ...) are thin wrappers over the same mechanism."""

    def __init__(self, host: str = "127.0.0.1", port: int = DEFAULT_PORT, jpeg_quality: int = 90, timeout_s: float = 5.0, plan_timeout_s: float = 60.0) -> None:
        self.host = host
        self.port = port
        self.jpeg_quality = int(jpeg_quality)
        self.timeout_s = float(timeout_s)
        self.plan_timeout_s = float(plan_timeout_s)
        self._sock: Optional[socket.socket] = None
        self._send_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: Dict[int, PendingReply] = {}
        self._seq = 0
        self._reader: Optional[threading.Thread] = None
        self._closed = False
        self.error: Optional[Exception] = None
        self.info: Dict[str, Any] = {}

    # lifecycle
    def connect(self) -> Dict[str, Any]:
        s = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.settimeout(0.5)
        self._sock = s
        self._closed = False
        self.error = None
        self._reader = threading.Thread(target=self._read_loop, name="policy-reader", daemon=True)
        self._reader.start()
        self.info = self.hello()
        return self.info

    def close(self) -> None:
        self._closed = True
        sock, self._sock = self._sock, None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()
        if self._reader is not None and self._reader is not threading.current_thread():
            self._reader.join(timeout=2.0)
        self._fail_all(PolicyLinkError("connection closed"))

    @property
    def connected(self) -> bool:
        return self._sock is not None and self.error is None

    # transport
    def _fail_all(self, error: Exception) -> None:
        with self._pending_lock:
            pending, self._pending = self._pending, {}
        for rep in pending.values():
            rep._set(None, error)

    def _read_loop(self) -> None:
        sock = self._sock
        while not self._closed and sock is not None:
            try:
                header, _ = recv_message(sock)
            except socket.timeout:
                continue
            except (PolicyLinkError, ConnectionError, OSError) as e:
                if not self._closed:
                    self.error = PolicyLinkError(f"policy link lost: {e}")
                    self._fail_all(self.error)
                return
            with self._pending_lock:
                rep = self._pending.pop(int(header.get("seq", -1)), None)
            if rep is None:
                log.debug("unexpected reply %s", header.get("type"))
                continue
            rep._set(header)

    def _submit(self, header: Dict[str, Any], payload: bytes = b"") -> PendingReply:
        if self._sock is None or self._closed:
            raise PolicyLinkError("not connected")
        if self.error is not None:
            raise self.error
        rep = PendingReply(str(header.get("type")))
        with self._pending_lock:
            seq = self._seq
            self._seq += 1
            header["seq"] = seq
            self._pending[seq] = rep
        try:
            with self._send_lock:
                send_message(self._sock, header, payload)
        except (ConnectionError, OSError) as e:
            self.error = PolicyLinkError(f"policy link failed: {e}")
            self._fail_all(self.error)
            raise self.error from e
        return rep

    def request(self, header: Dict[str, Any], payload: bytes = b"", timeout: Optional[float] = None) -> Dict[str, Any]:
        return self._submit(header, payload).wait(self.timeout_s if timeout is None else timeout)

    # requests
    def hello(self) -> Dict[str, Any]:
        return self.request({"type": "hello", "protocol": PROTOCOL})

    def reset(self, episode: int, meta: Optional[Dict[str, Any]] = None) -> None:
        self.request({"type": "reset", "episode": int(episode), "meta": meta or {}}, timeout=self.plan_timeout_s)

    def episode_end(self, episode: int, meta: Optional[Dict[str, Any]] = None) -> None:
        """Tell the server the rollout is over (it may still be finishing a plan; the reply waits for that)."""
        self.request({"type": "episode_end", "episode": int(episode), "meta": meta or {}}, timeout=self.plan_timeout_s)

    def _obs_header(self, kind: str, state: np.ndarray, image_bgr: Optional[np.ndarray], eef: Optional[Dict[str, Any]], t: Optional[float], meta: Optional[Dict[str, Any]]) -> Tuple[Dict[str, Any], bytes]:
        header: Dict[str, Any] = {
            "type": kind,
            "t": time.time() if t is None else float(t),
            "state": [float(v) for v in np.asarray(state, dtype=np.float32).ravel()],
            "eef": eef or {},
            "meta": meta or {},
        }
        payload = b""
        if image_bgr is not None:
            payload = encode_jpeg(image_bgr, self.jpeg_quality)
            header["image"] = {"encoding": "jpeg", "shape": list(image_bgr.shape)}
        return header, payload

    def observe(self, state: np.ndarray, image_bgr: Optional[np.ndarray], eef: Optional[Dict[str, Any]] = None, t: Optional[float] = None, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        header, payload = self._obs_header("observe", state, image_bgr, eef, t, meta)
        return self.request(header, payload)

    def plan_async(self, state: np.ndarray, image_bgr: Optional[np.ndarray], eef: Optional[Dict[str, Any]] = None, t: Optional[float] = None, meta: Optional[Dict[str, Any]] = None) -> PendingPlan:
        header, payload = self._obs_header("plan", state, image_bgr, eef, t, meta)
        return PendingPlan(self._submit(header, payload))

    def plan(self, state: np.ndarray, image_bgr: Optional[np.ndarray], eef: Optional[Dict[str, Any]] = None, t: Optional[float] = None, meta: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        return self.plan_async(state, image_bgr, eef, t, meta).result(self.plan_timeout_s)


class ObservationStreamer:
    """Background sender of ``observe`` requests, one in flight at a time, in two modes:

    * ``latest`` (default): a frame that arrives while a request is out replaces the waiting one (counted in
      ``dropped``), so a slow perception never builds a backlog and the tokens stay current;
    * ``queue``: every submitted frame is kept and sent in order, so the perception sees the full control-rate
      sequence (the cadence it was trained on) and falls behind real time instead; ``backlog`` says by how much.
    """

    def __init__(self, client: PolicyClient, mode: str = "latest") -> None:
        self.client = client
        self._queue: "collections.deque[tuple]" = collections.deque()
        self.mode = mode
        self._cv = threading.Condition()
        self._active = False
        self._stop = False
        self._in_flight = False
        self.sent = 0
        self.dropped = 0
        self.rtt_ms: list = []
        self.server_ms: list = []
        self.last_ack: Dict[str, Any] = {}
        self.error: Optional[Exception] = None
        self._thread = threading.Thread(target=self._loop, name="policy-observe", daemon=True)
        self._thread.start()

    def set_active(self, active: bool) -> None:
        with self._cv:
            self._active = active
            if not active:
                self._queue.clear()
            self._cv.notify()

    def set_mode(self, mode: str) -> None:
        if mode not in ("latest", "queue"):
            raise ValueError(f"unknown streamer mode {mode!r}")
        with self._cv:
            self.mode = mode
            if mode == "latest" and len(self._queue) > 1:
                self.dropped += len(self._queue) - 1
                last = self._queue[-1]
                self._queue.clear()
                self._queue.append(last)

    def reset_stats(self) -> None:
        with self._cv:
            self.sent = 0
            self.dropped = 0
            self.rtt_ms = []
            self.server_ms = []
            self.last_ack = {}
            self.error = None

    @property
    def backlog(self) -> int:
        """Frames not yet acknowledged by the server (waiting + in flight)."""
        with self._cv:
            return len(self._queue) + int(self._in_flight)

    def submit(self, state: np.ndarray, image_bgr: Optional[np.ndarray], eef: Dict[str, Any], t: float, meta: Optional[Dict[str, Any]] = None) -> None:
        with self._cv:
            if not self._active:
                return
            if self.mode == "latest" and self._queue:
                self.dropped += len(self._queue)
                self._queue.clear()
            self._queue.append((np.array(state, dtype=np.float32), None if image_bgr is None else image_bgr.copy(), dict(eef), float(t), meta))
            self._cv.notify()

    def idle(self, timeout: float = 2.0) -> bool:
        """Wait until nothing is waiting or in flight (True) or ``timeout`` passed (False)."""
        deadline = time.monotonic() + timeout
        with self._cv:
            while (self._queue or self._in_flight) and time.monotonic() < deadline:
                self._cv.wait(0.02)
            return not self._queue and not self._in_flight

    def close(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify()
        self._thread.join(timeout=2.0)

    def _loop(self) -> None:
        while True:
            with self._cv:
                while not self._stop and (not self._queue or not self._active):
                    self._cv.wait()
                if self._stop:
                    return
                item = self._queue.popleft()
                self._in_flight = True
            state, image, eef, t, meta = item
            t0 = time.monotonic()
            try:
                ack = self.client.observe(state, image, eef, t, meta)
                with self._cv:
                    self.sent += 1
                    self.rtt_ms.append(1000 * (time.monotonic() - t0))
                    if "ms" in ack:
                        self.server_ms.append(float(ack["ms"]))
                    for lst in (self.rtt_ms, self.server_ms):
                        if len(lst) > 1000:
                            del lst[: len(lst) - 1000]
                    self.last_ack = ack
            except Exception as e:  # noqa: BLE001 - surfaced to the control loop via .error
                with self._cv:
                    self.error = e
                    self._active = False
                    self._queue.clear()
            finally:
                with self._cv:
                    self._in_flight = False
                    self._cv.notify_all()
