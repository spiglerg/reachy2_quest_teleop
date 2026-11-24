"""Episode recording with the TAVIS button semantics (right grip start/stop, A save, B discard).

``LeRobotRecorder`` is a port of the dataset code in TAVIS's
``AbstractExperimentWrapper`` (LeRobot v3 ``LeRobotDataset``, same create/resume
logic, same feature naming, same clear-buffer/video-cleanup workaround), minus
the IsaacLab/gym parts. ``DatasetFrameBuilder`` turns a control step into the
frame dict the dataset expects, using the layout in :mod:`action_layout`.

``EpisodeRecorder`` is the small interface the teleop controller drives, so a
different backend (or the in-memory one used by the tests) can be plugged in.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import shutil
import sys
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .action_layout import (
    ACTION_DIM,
    ACTION_NAMES,
    JOINT_ACTION_DIM,
    JOINT_ACTION_NAMES,
    STATE_DIM,
    STATE_NAMES,
    build_action_vector,
    build_joint_action_vector,
    build_state_vector,
    eef_features,
)
from .robot_env import RobotAction, StepResult
from .robot_interface import RobotSnapshot

log = logging.getLogger(__name__)

# Same convention as TAVIS: internal observation name -> dataset name (None = same name).
# Images become 'observation.images.<name>', vectors 'observation.<name>'.
DEFAULT_OBS_KEYS_TO_RECORD: Dict[str, Optional[str]] = {
    "head_left": "OBS_HEAD",
    "head_right": "OBS_HEAD_RIGHT",
    "torso": "OBS_TORSO",
    "robot_state": "state",
    "left_eef_pos": None,
    "left_eef_quat": None,
    "right_eef_pos": None,
    "right_eef_quat": None,
}
IMAGE_KEYS = ("head_left", "head_right", "torso")
# --cameras name -> the image streams it records
CAMERA_OPTIONS: Dict[str, Tuple[str, ...]] = {
    "head": ("head_left", "head_right"),
    "head_left": ("head_left",),
    "torso": ("torso",),
}


def expand_cameras(names: Sequence[str]) -> Tuple[str, ...]:
    """``--cameras`` names -> recorded streams, e.g. ("head_left", "torso") -> ("head_left", "torso")."""
    unknown = [n for n in names if n not in CAMERA_OPTIONS]
    if unknown:
        raise ValueError(f"unknown camera(s) {unknown}; choose from {', '.join(CAMERA_OPTIONS)}")
    wanted = {k for n in names for k in CAMERA_OPTIONS[n]}
    return tuple(k for k in IMAGE_KEYS if k in wanted)
JOINT_ACTION_KEY = "joint_action"  # lerobot types keys by prefix: "observation*" -> state, "action*" -> action, anything else is skipped
SESSIONS_FILE = "teleop_sessions.json"
FRAME_TIMES_DIR = "frame_times"  # <root>/frame_times/episode-XXXXXX.json: wall-clock time of every recorded frame


class EpisodeRecorder(ABC):
    @property
    @abstractmethod
    def recording(self) -> bool: ...

    @property
    @abstractmethod
    def buffered_frames(self) -> int: ...

    @property
    @abstractmethod
    def episodes_saved(self) -> int: ...

    @abstractmethod
    def start_episode(self) -> None:
        """Drop any unsaved buffer and start recording a new episode."""

    @abstractmethod
    def add_frame(self, frame: Dict[str, Any]) -> None: ...

    @abstractmethod
    def stop_episode(self) -> None:
        """Stop recording but keep the buffer (to be saved or discarded)."""

    @abstractmethod
    def save_episode(self) -> Optional[str]:
        """Persist the buffer; returns where it went (or None if the buffer was empty)."""

    @abstractmethod
    def discard_episode(self) -> None: ...

    @property
    def saving(self) -> bool:
        """True while a save runs in the background: no new episode can start and nothing can be discarded."""
        return False

    def wait_saved(self, timeout: Optional[float] = None) -> None:  # noqa: B027
        """Block until a background save has finished."""

    def pop_save_result(self) -> Optional[Tuple[bool, str]]:
        """(ok, message) of the most recently finished save, reported once; None if none finished since."""
        return None

    def finalize(self) -> None:  # noqa: B027
        pass


def _jsonable(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays and tuples so json.dump accepts them."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


class MemoryRecorder(EpisodeRecorder):
    """Keeps frames in lists; for tests and dry runs."""

    def __init__(self) -> None:
        self._recording = False
        self.buffer: List[Dict[str, Any]] = []
        self.episodes: List[List[Dict[str, Any]]] = []

    @property
    def recording(self) -> bool:
        return self._recording

    @property
    def buffered_frames(self) -> int:
        return len(self.buffer)

    @property
    def episodes_saved(self) -> int:
        return len(self.episodes)

    def start_episode(self) -> None:
        self.buffer = []
        self._recording = True

    def add_frame(self, frame: Dict[str, Any]) -> None:
        if self._recording:
            self.buffer.append(frame)

    def stop_episode(self) -> None:
        self._recording = False

    def save_episode(self) -> Optional[str]:
        self._recording = False
        if not self.buffer:
            return None
        self.episodes.append(self.buffer)
        self.buffer = []
        return f"memory://episode_{len(self.episodes) - 1}"

    def discard_episode(self) -> None:
        self._recording = False
        self.buffer = []


class DatasetFrameBuilder:
    """Control step -> LeRobot frame dict (keys: action, observation.*, task, language_instruction).

    Image values are the camera frames as acquired (uint8 HxWx3, **BGR**), resized only if the size differs from
    ``image_size``; :class:`LeRobotRecorder` writes them with OpenCV, which takes BGR, so no colour conversion or
    copy happens on the control thread. Anything else consuming these frames must convert to RGB itself.
    """

    def __init__(
        self,
        obs_keys_to_record: Optional[Dict[str, Optional[str]]] = None,
        image_size: Tuple[int, int] = (640, 480),
        task_name: str = "reachy2_teleop",
        instruction: str = "",
        cameras_available: Tuple[str, ...] = ("head_left", "head_right", "torso"),
        joint_action: bool = True,
    ) -> None:
        keys = dict(DEFAULT_OBS_KEYS_TO_RECORD if obs_keys_to_record is None else obs_keys_to_record)
        # drop image keys for cameras that are not acquired
        self.obs_keys = {k: v for k, v in keys.items() if not (k in IMAGE_KEYS and k not in cameras_available)}
        self.image_size = image_size
        self.task_name = task_name
        self.instruction = instruction
        self.joint_action = joint_action

    @staticmethod
    def dataset_key(internal_key: str, dataset_name: Optional[str]) -> str:
        name = dataset_name if dataset_name is not None else internal_key
        return ("observation.images." if internal_key in IMAGE_KEYS else "observation.") + name

    def features(self) -> Dict[str, Dict[str, Any]]:
        """LeRobot feature spec (same structure as TAVIS builds from the env observations)."""
        w, h = self.image_size
        feats: Dict[str, Dict[str, Any]] = {
            "action": {"dtype": "float32", "shape": (ACTION_DIM,), "names": list(ACTION_NAMES)},
        }
        if self.joint_action:
            feats[JOINT_ACTION_KEY] = {"dtype": "float32", "shape": (JOINT_ACTION_DIM,), "names": list(JOINT_ACTION_NAMES)}
        for key, name in self.obs_keys.items():
            dkey = self.dataset_key(key, name)
            if key in IMAGE_KEYS:
                feats[dkey] = {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]}
            elif key == "robot_state":
                feats[dkey] = {"dtype": "float32", "shape": (STATE_DIM,), "names": list(STATE_NAMES)}
            elif key.endswith("_eef_pos"):
                feats[dkey] = {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]}
            elif key.endswith("_eef_quat"):
                feats[dkey] = {"dtype": "float32", "shape": (4,), "names": ["w", "x", "y", "z"]}
        feats["language_instruction"] = {"dtype": "string", "shape": (1,), "names": None}
        return feats

    def build(
        self,
        snap: RobotSnapshot,
        action: RobotAction,
        result: StepResult,
        images_bgr: Dict[str, Optional[np.ndarray]],
    ) -> Dict[str, Any]:
        frame: Dict[str, Any] = {"action": build_action_vector(action, result, snap)}
        if self.joint_action:
            frame[JOINT_ACTION_KEY] = build_joint_action_vector(action, result, snap)
        eef = eef_features(snap)
        w, h = self.image_size
        for key, name in self.obs_keys.items():
            dkey = self.dataset_key(key, name)
            if key in IMAGE_KEYS:
                img = images_bgr.get(key)
                if img is None:
                    img = np.zeros((h, w, 3), dtype=np.uint8)  # camera not ready: black frame, like TAVIS's image_or_zeros
                elif img.shape[1] != w or img.shape[0] != h:
                    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
                # passed through in the cameras' BGR order, no copy: the recorder's OpenCV PNG writer takes BGR
                frame[dkey] = img if img.flags.c_contiguous else np.ascontiguousarray(img)
            elif key == "robot_state":
                frame[dkey] = build_state_vector(snap)
            elif key in eef:
                frame[dkey] = eef[key]
        frame["task"] = self.task_name
        frame["language_instruction"] = self.instruction
        return frame


def _import_lerobot_dataset():
    """Import LeRobotDataset, tolerating a broken torchcodec install.

    torchcodec raises RuntimeError (not ImportError) when its shared libraries do not match the
    installed torch/FFmpeg; lerobot only guards against ImportError. Recording never decodes
    video, so we hide torchcodec and let lerobot use its PyAV backend.
    """
    try:
        import torchcodec  # noqa: F401
    except ImportError:
        pass
    except Exception as e:  # noqa: BLE001
        log.warning("torchcodec cannot be loaded (%s); lerobot will use PyAV for video", str(e).splitlines()[0])
        for name in list(sys.modules):
            if name == "torchcodec" or name.startswith("torchcodec."):
                del sys.modules[name]
        sys.modules["torchcodec"] = None  # type: ignore[assignment]
        try:
            # HF datasets decides at its own import time whether torchcodec is importable and then, seeing the
            # placeholder in sys.modules, tries `from torchcodec.decoders import ...` while casting frames. If
            # it was imported before this point (e.g. by a lerobot policy import), its flag must be cleared too.
            import datasets.config as hf_config

            hf_config.TORCHCODEC_AVAILABLE = False
        except Exception:  # noqa: BLE001
            pass
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    return LeRobotDataset


DROPBOX_IGNORE_XATTR = "user.com.dropbox.ignored"


def mark_dropbox_ignored(path: str) -> bool:
    """Tell a Dropbox client to leave ``path`` (a folder) out of sync while keeping it on disk.

    lerobot writes one PNG per frame and camera under ``<dataset>/images/`` and deletes them after encoding; when
    the dataset lives inside a Dropbox folder the client hashes and uploads every one of them (90 files per
    second with three cameras) on the same machine that runs the control loop. Dropbox's documented ignore
    attribute (``attr -s com.dropbox.ignored -V 1``) excludes the folder without excluding the dataset. A no-op
    on file systems without extended attributes or without a Dropbox client."""
    try:
        os.makedirs(path, exist_ok=True)
        current = None
        try:
            current = os.getxattr(path, DROPBOX_IGNORE_XATTR)
        except OSError:
            pass
        if current == b"1":
            return True
        os.setxattr(path, DROPBOX_IGNORE_XATTR, b"1")
        return True
    except (AttributeError, OSError):
        return False


class Cv2ImageWriter:
    """Drop-in for lerobot's ``AsyncImageWriter`` (same ``save_image`` / ``wait_until_done`` / ``stop`` / ``queue``)
    that encodes PNGs with OpenCV in a few threads.

    lerobot's writer goes through PIL, whose Python-side work (``fromarray``, chunked ``save``) holds the GIL and
    starves the control loop while an episode is recorded. ``cv2.imwrite`` releases the GIL for the whole encode
    and takes BGR frames as the cameras deliver them, so the control thread also skips the colour copy.
    """

    num_processes = 0

    def __init__(self, num_threads: int = 4, png_compression: int = 1, cpus: Optional[List[int]] = None) -> None:
        if num_threads <= 0:
            raise ValueError("num_threads must be > 0")
        self.num_threads = int(num_threads)
        self.png_compression = int(png_compression)
        self.cpus = set(cpus) if cpus else None  # worker CPUs on hybrid machines (see cpu_affinity)
        self.queue: "queue.Queue[Optional[tuple]]" = queue.Queue()
        self.threads = [threading.Thread(target=self._worker, name=f"png-writer-{i}", daemon=True) for i in range(self.num_threads)]
        self._stopped = False
        self.errors = 0
        for t in self.threads:
            t.start()

    def save_image(self, image: Any, fpath: Any, compress_level: int = 1) -> None:  # noqa: ARG002 (lerobot's signature)
        if not isinstance(image, np.ndarray):
            image = image.numpy() if hasattr(image, "numpy") else np.asarray(image)
        self.queue.put((image, Path(fpath)))

    def _worker(self) -> None:
        if self.cpus:
            try:
                os.sched_setaffinity(0, self.cpus)
            except (AttributeError, OSError):
                pass
        while True:
            item = self.queue.get()
            if item is None:
                self.queue.task_done()
                return
            image, fpath = item
            try:
                if image.ndim == 3 and image.shape[0] == 3 and image.shape[-1] != 3:
                    image = image.transpose(1, 2, 0)  # CHW -> HWC
                if image.dtype != np.uint8:
                    image = (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)
                fpath.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(fpath), np.ascontiguousarray(image), [int(cv2.IMWRITE_PNG_COMPRESSION), self.png_compression]):
                    raise OSError(f"cv2.imwrite returned False for {fpath}")
            except Exception as e:  # noqa: BLE001
                self.errors += 1
                if self.errors in (1, 10, 100):
                    log.error("PNG write failed (%d): %r", self.errors, e)
            finally:
                self.queue.task_done()

    def wait_until_done(self) -> None:
        self.queue.join()

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        for _ in self.threads:
            self.queue.put(None)
        for t in self.threads:
            t.join()


class LeRobotRecorder(EpisodeRecorder):
    """LeRobot v3 dataset recorder, ported from TAVIS's AbstractExperimentWrapper."""

    def __init__(
        self,
        repo_id: str,
        root_dir: str,
        fps: float,
        features: Dict[str, Dict[str, Any]],
        description: str = "",
        image_writer_threads: int = 4,
        session_info: Optional[Dict[str, Any]] = None,
        worker_cpus: Optional[List[int]] = None,
        png_compression: int = 1,
    ) -> None:
        """``session_info``: teleop settings of this run (speed limits, slew limits, scale, ...); appended to
        ``<root>/teleop_sessions.json`` together with the index of the first episode recorded in this session.
        ``image_writer_threads``: PNG writer threads of the :class:`Cv2ImageWriter` (4 keep up with 3 x 30 fps).
        ``worker_cpus``: CPUs for the PNG writers and the episode saver on hybrid machines (see cpu_affinity).
        ``png_compression``: zlib level of the temporary PNGs (0 = stored, fastest; 1 = default)."""
        LeRobotDataset = _import_lerobot_dataset()  # heavy import, only when recording is enabled

        self.repo_id = repo_id
        self.root_dir = root_dir
        self.fps = fps
        self.description = description
        self._recording = False
        self._save_thread: Optional[threading.Thread] = None
        self._save_result: Optional[Tuple[bool, str]] = None
        self._frame_times: List[float] = []  # time.time() of every add_frame of the current episode (profiling)
        self.worker_cpus = list(worker_cpus) if worker_cpus else []
        self.png_compression = int(png_compression)
        self.last_real_fps: Optional[float] = None  # real frame rate of the last saved episode

        dataset_path = Path(root_dir)
        if dataset_path.exists() and self._is_empty_dataset(dataset_path):
            # TAVIS's check (`contents == ['meta']`) misses a created-but-never-recorded dataset (info.json with
            # 0 episodes, our teleop_sessions.json); resuming such a directory makes lerobot look for the repo
            # on the Hugging Face hub and fail. Recreate instead.
            log.info("dataset directory %s has no episodes, creating a new dataset", root_dir)
            shutil.rmtree(dataset_path)

        has_cameras = any(f["dtype"] == "video" for f in features.values())
        if os.path.exists(root_dir):
            log.info("resuming dataset %s from %s", repo_id, root_dir)
            self.dataset = LeRobotDataset(repo_id, root=root_dir, force_cache_sync=False)
            self.resumed = True
            existing_fps = int(self.dataset.meta.fps)
            if existing_fps != int(round(fps)):
                # frames are stamped index / fps: appending at another rate would compress or stretch time again
                raise ValueError(
                    f"dataset {root_dir} was recorded at {existing_fps} fps but this session would record at {fps:g} fps "
                    f"(--rate / --record-every); use the same settings as the earlier sessions or a new --dataset-name"
                )
        else:
            log.info("creating new dataset %s in %s", repo_id, root_dir)
            self.dataset = LeRobotDataset.create(
                repo_id=repo_id,
                fps=int(round(fps)),
                root=root_dir,
                features=features,
                image_writer_processes=0,
                image_writer_threads=0,  # no PIL writer: ours is installed below
            )
            self.resumed = False
        if has_cameras:
            self._install_image_writer(image_writer_threads)

        if has_cameras and mark_dropbox_ignored(os.path.join(root_dir, "images")):
            log.info("temporary PNG folder %s marked as ignored for Dropbox (the dataset itself still syncs)", os.path.join(root_dir, "images"))

        self.session_info = dict(session_info or {})
        self._write_session_sidecar()

    def _install_image_writer(self, threads: int) -> None:
        """Replace lerobot's PIL-based image writer (if any) with the OpenCV one; see :class:`Cv2ImageWriter`."""
        old = getattr(self.dataset, "image_writer", None)
        if old is not None:
            old.stop()
        self.dataset.image_writer = Cv2ImageWriter(num_threads=threads, png_compression=self.png_compression, cpus=self.worker_cpus)

    def _write_session_sidecar(self) -> None:
        """Append this session's settings to teleop_sessions.json (datasets are resumed across sessions)."""
        path = os.path.join(self.root_dir, SESSIONS_FILE)
        sessions: List[Dict[str, Any]] = []
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    sessions = json.load(f)
            except (OSError, json.JSONDecodeError) as e:
                log.warning("could not read %s (%s); starting a new list", path, e)
        entry = {
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "first_episode_index": self.episodes_saved,
            "fps": self.fps,
            "description": self.description,
        }
        entry.update(_jsonable(self.session_info))
        sessions.append(entry)
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(sessions, f, indent=2)
        except OSError as e:
            log.warning("could not write %s: %s", path, e)

    @staticmethod
    def _is_empty_dataset(path: Path) -> bool:
        """True when nothing recorded lives there: no data/video files and 0 episodes (or no info.json)."""
        recorded = [p for p in path.rglob("*") if p.is_file() and p.suffix in (".parquet", ".mp4") and p.parts[-3:-1] != ("meta",)]
        recorded = [p for p in recorded if "meta" not in p.relative_to(path).parts]
        if recorded:
            return False
        info = path / "meta" / "info.json"
        if not info.exists():
            return True
        try:
            with open(info, "r", encoding="utf-8") as f:
                return int(json.load(f).get("total_episodes", 0)) == 0
        except (OSError, ValueError):
            return True

    # ------------------------------------------------------------------ properties
    @property
    def recording(self) -> bool:
        return self._recording

    @property
    def buffered_frames(self) -> int:
        if self.saving:
            return 0  # the buffer is being persisted (lerobot pops keys from it while saving)
        buf = self.dataset.episode_buffer
        return int(buf.get("size", 0)) if buf is not None else 0

    @property
    def saving(self) -> bool:
        t = self._save_thread
        return t is not None and t.is_alive()

    @property
    def image_writer_backlog(self) -> int:
        """Images queued for the PNG writer threads but not yet written (profiling; 0 when idle)."""
        w = getattr(self.dataset, "image_writer", None)
        q = getattr(w, "queue", None)
        try:
            return int(q.qsize()) if q is not None else 0
        except (NotImplementedError, AttributeError):
            return 0

    @property
    def episodes_saved(self) -> int:
        return int(self.dataset.meta.total_episodes)

    # ------------------------------------------------------------------ TAVIS workaround
    def _clear_episode_buffer_with_video_cleanup(self) -> None:
        """LeRobot's clear_episode_buffer() leaves temporary PNGs of *video* keys on disk; the next
        (shorter) episode with the same index would encode those leftovers into its video."""
        if self.dataset.episode_buffer is None:
            return
        episode_index = self.dataset.episode_buffer["episode_index"]
        if hasattr(episode_index, "item"):
            episode_index = episode_index.item() if getattr(episode_index, "size", 1) == 1 else int(episode_index[0])
        self.dataset.clear_episode_buffer()
        for cam_key in self.dataset.meta.video_keys:
            img_dir = self.dataset._get_image_file_dir(episode_index, cam_key)
            if img_dir.is_dir():
                shutil.rmtree(img_dir)

    # ------------------------------------------------------------------ lifecycle
    def start_episode(self) -> None:
        if self.saving:
            raise RuntimeError("the previous episode is still being saved")
        if self.buffered_frames > 0:
            self._clear_episode_buffer_with_video_cleanup()
        self._frame_times = []
        self._recording = True

    def add_frame(self, frame: Dict[str, Any]) -> None:
        if self._recording:
            self.dataset.add_frame(frame)
            self._frame_times.append(time.time())

    def stop_episode(self) -> None:
        self._recording = False

    def save_episode(self) -> Optional[str]:
        """Starts persisting the buffer in a background thread; poll :attr:`saving` / :meth:`pop_save_result`.

        The videos are encoded sequentially *in this process*. lerobot's default is a ``ProcessPoolExecutor``,
        i.e. ``fork()`` of a process whose reachy2-sdk gRPC threads are live, which gRPC does not support: the
        children hang ("Other threads are currently calling into gRPC, skipping fork() handlers") and so does
        the save. Encoding in a thread keeps the control loop, cameras and headset view running meanwhile.
        """
        self._recording = False
        if self.saving:
            return None
        n = self.buffered_frames
        if n == 0:
            return None
        frame_times, self._frame_times = self._frame_times, []
        self._save_thread = threading.Thread(target=self._save_worker, args=(n, frame_times), name="episode-save", daemon=False)
        self._save_thread.start()
        return self.root_dir

    def _write_frame_times(self, episode_index: int, n: int, frame_times: List[float]) -> Optional[float]:
        """Sidecar with the wall-clock time of every frame of the episode; returns the real frame rate (Hz).

        The dataset itself stores ``timestamp = frame_index / fps`` (lerobot requires it), which is only true when
        the control loop keeps up with ``fps``; this file records what actually happened."""
        real_fps = None
        if len(frame_times) >= 2:
            span = frame_times[-1] - frame_times[0]
            real_fps = (len(frame_times) - 1) / span if span > 0 else None
        entry = {
            "episode_index": int(episode_index),
            "frames_in_dataset": int(n),
            "frames_timed": len(frame_times),
            "nominal_fps": self.fps,
            "real_fps": None if real_fps is None else round(real_fps, 3),
            "duration_s": None if len(frame_times) < 2 else round(frame_times[-1] - frame_times[0], 3),
            "wall_time": [round(t, 4) for t in frame_times],
        }
        path = os.path.join(self.root_dir, FRAME_TIMES_DIR, f"episode-{int(episode_index):06d}.json")
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(entry, f)
        except OSError as e:
            log.warning("could not write %s: %s", path, e)
        return real_fps

    def _save_worker(self, n: int, frame_times: Optional[List[float]] = None) -> None:
        t0 = time.monotonic()
        try:  # Linux: lower the priority of this thread and of the encoder threads it spawns; the control loop comes first
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
        except (AttributeError, OSError):
            pass
        if self.worker_cpus:  # created from the (fast-core) control thread: move this thread and the encoder to the worker cores
            try:
                os.sched_setaffinity(0, set(self.worker_cpus))
            except (AttributeError, OSError):
                pass
        try:
            try:
                self.dataset.save_episode(parallel_encoding=False)
            except TypeError:  # a lerobot without the flag encodes sequentially anyway
                self.dataset.save_episode()
            if self.dataset.image_writer is not None:
                self.dataset.image_writer.wait_until_done()  # TAVIS: make sure all PNGs are on disk before continuing
            idx = self.dataset.meta.total_episodes - 1
            dt = time.monotonic() - t0
            real_fps = self._write_frame_times(idx, n, frame_times or [])
            self.last_real_fps = real_fps
            fps_txt = f", {real_fps:.1f} fps real" if real_fps is not None else ""
            log.info("saved episode %d with %d frames to %s (%.1f s%s)", idx, n, self.root_dir, dt, fps_txt)
            self._save_result = (True, f"SAVED episode {idx} ({n} frames, {dt:.0f} s{fps_txt})")
        except Exception as e:  # noqa: BLE001
            log.exception("saving the episode failed")
            self._save_result = (False, f"SAVE FAILED ({type(e).__name__}) - see the terminal; B discards the buffer")

    def wait_saved(self, timeout: Optional[float] = None) -> None:
        t = self._save_thread
        if t is not None:
            t.join(timeout)

    def pop_save_result(self) -> Optional[Tuple[bool, str]]:
        res, self._save_result = self._save_result, None
        return res

    def discard_episode(self) -> None:
        self._recording = False
        if self.saving:
            raise RuntimeError("the previous episode is still being saved")
        self._frame_times = []
        self._clear_episode_buffer_with_video_cleanup()

    def finalize(self) -> None:
        """Close video files and write the manifest (TAVIS: call this on Ctrl+C or the dataset is corrupt)."""
        self._recording = False
        if self.saving:
            log.info("waiting for the episode being saved (video encoding) ...")
            self.wait_saved()
        try:
            if self.buffered_frames > 0:
                log.warning("unsaved episode buffer (%d frames) discarded", self.buffered_frames)
                self._clear_episode_buffer_with_video_cleanup()
        finally:
            self.dataset.finalize()
            log.info("dataset finalized: %d episodes in %s", self.dataset.meta.total_episodes, self.root_dir)
