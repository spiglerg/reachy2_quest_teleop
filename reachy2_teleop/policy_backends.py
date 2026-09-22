"""Policy-server backends built on LeRobot's chunked-policy API (``reset`` / ``_queues`` / ``predict_action_chunk``).

:class:`LeRobotChunkBackend` runs any LeRobot policy trained by POUCH's ``train_policy.py`` on a Reachy 2 dataset
(the stock ``DiffusionPolicy`` as is; POUCH by subclassing, see ``scripts/serve_policy_reachy2.py`` in the POUCH
repository). It reproduces the training-time input path: ``observation.state`` with the embodiment's zeroed
indices, the camera frame as float RGB resized to the policy's input size with the same torchvision transform,
the checkpoint's own pre/post-processors, then the chunk is unnormalized and the zeroed action dims are zeroed
again. torch and lerobot are imported lazily so :mod:`reachy2_teleop.policy_link` stays importable everywhere.

Timing comes from the checkpoint's ``training_run.json``: ``effective_metadata_fps`` is the cadence the chunk was
trained at (the real frame rate of the recordings, not the dataset's declared fps).
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from .policy_link import (
    REACHY2_ZERO_ACTION_INDICES,
    REACHY2_ZERO_STATE_INDICES,
    Observation,
    PolicyBackend,
    PolicyServerError,
)

# Threading (see PolicyServer): observe()/prepare() run on the perception thread in frame order; infer() runs on
# the inference thread while later frames are observed. Hence the preprocessor, the extractor and the policy's
# observation queues are only touched by the former, the postprocessor only by the latter, and the sampler only
# reads the network's weights.

log = logging.getLogger(__name__)


def read_training_run(checkpoint: str) -> Dict[str, Any]:
    """``training_run.json`` of a checkpoint dir, or of its parent for a ``step_N`` sub-checkpoint; {} if none."""
    for d in (checkpoint, os.path.dirname(os.path.abspath(checkpoint))):
        p = os.path.join(d, "training_run.json")
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                return json.load(f)
    return {}


def dataset_start_info(dataset_path: Optional[str]) -> Dict[str, Any]:
    """Start poses (first-frame states) and the demonstrations' instruction of the training dataset, when it is
    reachable from this machine: the client then needs no local copy of the dataset. {} otherwise."""
    if not dataset_path or not os.path.isdir(dataset_path):
        return {}
    try:
        from .policy_rollout import dataset_instruction, first_frame_states

        states = first_frame_states(dataset_path)
        return {"start_states": [s for _, s in states], "start_episodes": [e for e, _ in states], "instruction": dataset_instruction(dataset_path)}
    except Exception as e:  # noqa: BLE001 - purely a convenience
        log.warning("could not read start poses from %s: %r", dataset_path, e)
        return {}


def write_contact_sheet(frames: Sequence[np.ndarray], path: str, captions: Optional[Sequence[str]] = None, n: int = 12, cols: int = 4, width: int = 320) -> Optional[str]:
    """``n`` evenly spaced frames of an episode as one PNG grid (a video a reviewer without a video player, or a
    model that reads images, can inspect). Returns the path, or None if nothing could be written."""
    if not len(frames):
        return None
    try:
        from PIL import Image, ImageDraw

        idx = np.unique(np.linspace(0, len(frames) - 1, min(n, len(frames))).round().astype(int))
        h0, w0 = frames[0].shape[:2]
        tw, th = width, int(round(width * h0 / w0))
        rows = int(np.ceil(len(idx) / cols))
        sheet = Image.new("RGB", (cols * tw, rows * (th + 14)), (20, 20, 24))
        draw = ImageDraw.Draw(sheet)
        for j, i in enumerate(idx):
            im = Image.fromarray(np.ascontiguousarray(frames[i])).resize((tw, th))
            x, y = (j % cols) * tw, (j // cols) * (th + 14)
            sheet.paste(im, (x, y + 14))
            draw.text((x + 4, y + 1), captions[i] if captions is not None and i < len(captions) else f"frame {i}", fill=(255, 255, 0))
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        sheet.save(path)
        return path
    except Exception as e:  # noqa: BLE001
        log.warning("could not write the contact sheet %s: %r", path, e)
        return None


class FrameVideoRecorder:
    """Writes the frames a backend received during an episode to ``<video_dir>/episode_<n>.mp4`` (frame index and a
    PLAN mark on the frames a chunk was requested from) plus ``episode_<n>_sheet.png``, a 12-frame contact sheet,
    so what the policy actually saw can be reviewed (also by a reader that handles images but not videos)."""

    def __init__(self, video_dir: str, fps: float) -> None:
        self.video_dir = video_dir
        self.fps = max(1, int(round(fps)))
        self.frames: list = []
        self.captions: list = []
        self.episode: Any = None

    def start(self, episode: Any) -> None:
        self.flush()
        self.episode = episode

    def add(self, image_rgb: Optional[np.ndarray], index: int, planning: bool) -> None:
        if image_rgb is None:
            return
        caption = f"t={index}" + ("  PLAN" if planning else "")
        try:
            from PIL import Image, ImageDraw

            im = Image.fromarray(np.ascontiguousarray(image_rgb))
            ImageDraw.Draw(im).text((6, 6), caption, fill=(255, 255, 0))
            self.frames.append(np.asarray(im))
        except Exception:  # noqa: BLE001 - PIL missing or odd frame: keep the raw frame
            self.frames.append(np.asarray(image_rgb))
        self.captions.append(caption)

    def flush(self) -> None:
        if not self.frames:
            return
        frames, self.frames = self.frames, []
        captions, self.captions = self.captions, []
        stem = os.path.join(self.video_dir, f"episode_{self.episode if self.episode is not None else 'x'}")
        try:
            import imageio.v2 as imageio

            os.makedirs(self.video_dir, exist_ok=True)
            imageio.mimsave(stem + ".mp4", frames, fps=self.fps, macro_block_size=1)
            log.info("wrote %s.mp4 (%d frames)", stem, len(frames))
        except Exception as e:  # noqa: BLE001
            log.warning("could not write the episode video: %r", e)
        write_contact_sheet(frames, stem + "_sheet.png", captions)


class LeRobotChunkBackend(PolicyBackend):
    def __init__(
        self,
        checkpoint: str,
        device: str = "cuda",
        policy_fps: Optional[float] = None,
        num_inference_steps: Optional[int] = None,
        scheduler: Optional[str] = None,
        zero_action_indices: Optional[Sequence[int]] = None,
        zero_state_indices: Optional[Sequence[int]] = None,
        video_dir: Optional[str] = None,
    ) -> None:
        import torch
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.utils.constants import OBS_IMAGES

        self.torch = torch
        self._OBS_IMAGES = OBS_IMAGES
        self.checkpoint = str(checkpoint)
        self.device = device
        self.video_dir = video_dir
        self.video: Optional[FrameVideoRecorder] = None
        self.run = read_training_run(self.checkpoint)

        self.policy = self._load_policy(self.checkpoint)
        self.policy.eval()
        self.policy.to(device)
        overrides = {"device_processor": {"device": device}}  # the saved processors name the training device
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            self.policy.config, pretrained_path=self.checkpoint, preprocessor_overrides=overrides, postprocessor_overrides=overrides
        )
        cfg = self.policy.config
        self.image_keys = list(cfg.image_features.keys())
        if len(self.image_keys) > 1:
            raise ValueError(f"one camera expected, the policy wants {self.image_keys}")
        self.image_hw: Optional[Tuple[int, int]] = tuple(int(v) for v in cfg.image_features[self.image_keys[0]].shape[1:]) if self.image_keys else None
        self._resize = None
        if self.image_hw is not None:
            from torchvision.transforms import v2

            self._resize = v2.Compose([v2.Resize(self.image_hw)])  # the transform train_policy.py applied to every frame

        if scheduler is not None:
            self._swap_scheduler(scheduler)
        if num_inference_steps is not None:
            if not hasattr(self.policy, "diffusion"):
                raise ValueError("--num-inference-steps only applies to diffusion policies")
            self.policy.diffusion.num_inference_steps = int(num_inference_steps)

        fps = policy_fps if policy_fps is not None else self.run.get("effective_metadata_fps")
        if fps is None:
            raise ValueError("the checkpoint has no training_run.json with effective_metadata_fps: pass policy_fps explicitly")
        self.policy_fps = float(fps)
        self.zero_action = tuple(int(i) for i in (zero_action_indices if zero_action_indices is not None else self.run.get("zero_action_indices", REACHY2_ZERO_ACTION_INDICES)))
        self.zero_state = tuple(int(i) for i in (zero_state_indices if zero_state_indices is not None else self.run.get("zero_state_indices", REACHY2_ZERO_STATE_INDICES)))
        self.n_obs_steps = int(cfg.n_obs_steps)
        self.start_info = dataset_start_info(self.run.get("dataset"))
        if self.start_info:
            log.info("start poses for the client: %d demonstration starts from %s", len(self.start_info["start_states"]), self.run.get("dataset"))
        if self.video_dir:
            self.video = FrameVideoRecorder(self.video_dir, self.policy_fps)
        self.frames = 0
        self.plans = 0
        self.policy.reset()

    # --- hooks for subclasses -----------------------------------------------------------------
    def _load_policy(self, checkpoint: str):
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

        return DiffusionPolicy.from_pretrained(checkpoint)

    def extra_inputs(self, obs: Observation, planning: bool) -> Dict[str, Any]:
        """Extra batch entries computed from this frame (e.g. ``observation.environment_state``). Called exactly once
        per frame, always on the perception thread (from ``observe`` or ``prepare``), never concurrently with
        itself. Keys starting with ``_`` are diagnostics returned to the client instead of batch entries."""
        return {}

    def on_reset(self, meta: Dict[str, Any]) -> None:  # noqa: B027
        pass

    # --- PolicyBackend ------------------------------------------------------------------------
    def info(self) -> Dict[str, Any]:
        cfg = self.policy.config
        ckpt = os.path.abspath(self.checkpoint.rstrip("/"))
        name = os.path.basename(ckpt)
        if name.startswith("step_"):
            name = os.path.basename(os.path.dirname(ckpt)) + "/" + name
        info = {
            "model": getattr(cfg, "type", type(self.policy).__name__),
            "checkpoint": name,
            "policy_fps": self.policy_fps,
            "n_action_steps": int(cfg.n_action_steps),
            "horizon": int(getattr(cfg, "horizon", cfg.n_action_steps)),
            "n_obs_steps": self.n_obs_steps,
            "action_dim": int(cfg.action_feature.shape[0]),
            "state_dim": int(cfg.robot_state_feature.shape[0]),
            "zero_action_indices": list(self.zero_action),
            "zero_state_indices": list(self.zero_state),
            "image_key": self.image_keys[0] if self.image_keys else None,
            "image_hw": list(self.image_hw) if self.image_hw else None,
            "dataset_name": os.path.basename(str(self.run["dataset"]).rstrip("/")) if self.run.get("dataset") else None,
            "device": self.device,
            **self.start_info,  # start_states / start_episodes / instruction when the training dataset is on this machine
        }
        if hasattr(self.policy, "diffusion"):
            info["num_inference_steps"] = int(self.policy.diffusion.num_inference_steps)
            info["scheduler"] = type(self.policy.diffusion.noise_scheduler).__name__
        return info

    def reset(self, meta: Dict[str, Any]) -> None:
        self.policy.reset()
        self.frames = 0
        self.plans = 0
        if self.video is not None:
            self.video.start(meta.get("episode"))
        self.on_reset(meta)

    def episode_end(self, meta: Dict[str, Any]) -> None:
        if self.video is not None:
            self.video.flush()

    def close(self) -> None:
        if self.video is not None:
            self.video.flush()

    def record_frame(self, obs: Observation, planning: bool) -> None:
        """Subclasses that override observe/prepare call this once per frame to feed the --video-dir recorder."""
        if self.video is not None:
            self.video.add(obs.image_rgb, self.frames, planning)

    def observe(self, obs: Observation) -> Dict[str, Any]:
        self.frames += 1
        self.record_frame(obs, planning=False)
        extra = self.extra_inputs(obs, planning=False)
        if self.n_obs_steps > 1 and (obs.image_rgb is not None or not self.image_keys):
            # observation history for policies that stack past frames; spacing is the observe cadence, not
            # exactly one policy step (fine for the memoryless baseline, documented in the README)
            from lerobot.policies.utils import populate_queues

            with self.torch.inference_mode():
                populate_queues(self.policy._queues, self._batch(obs, extra))
        return {k[1:]: v for k, v in extra.items() if k.startswith("_")}

    def prepare(self, obs: Observation) -> Dict[str, Any]:
        """Perception thread: consume the frame (tokens, queues) and snapshot the model input for :meth:`infer`."""
        from lerobot.policies.utils import populate_queues

        if self.image_keys and obs.image_rgb is None:
            raise PolicyServerError("plan without a camera frame")
        self.frames += 1
        self.plans += 1
        self.record_frame(obs, planning=True)
        extra = self.extra_inputs(obs, planning=True)
        with self.torch.inference_mode():
            batch = self._batch(obs, extra)
            populate_queues(self.policy._queues, batch)
            # what DiffusionPolicy.predict_action_chunk does before sampling: stack the n_obs_steps history;
            # copied here so that infer() does not touch the queues while later frames are being observed
            stacked = {k: self.torch.stack(list(self.policy._queues[k]), dim=1) for k in batch if k in self.policy._queues}
        return {"batch": stacked, "diag": {k[1:]: v for k, v in extra.items() if k.startswith("_")}}

    def infer(self, prepared: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Inference thread: sample the chunk from the snapshot made by :meth:`prepare`; unnormalize; zero head/base."""
        t0 = time.monotonic()
        with self.torch.inference_mode():
            actions = self.policy.diffusion.generate_actions(prepared["batch"])  # (1, n_action_steps, action_dim), normalized
            actions = self.postprocessor(actions)
        chunk = np.asarray(actions.detach().float().cpu().numpy(), dtype=np.float32)
        if chunk.ndim == 3:
            chunk = chunk[0]
        chunk[:, list(self.zero_action)] = 0.0
        diag = dict(prepared["diag"])
        diag["inference_ms"] = round(1000 * (time.monotonic() - t0), 1)
        return chunk, diag

    def plan(self, obs: Observation) -> Tuple[np.ndarray, Dict[str, Any]]:
        return self.infer(self.prepare(obs))

    # --- internals ------------------------------------------------------------------------------
    def _batch(self, obs: Observation, extra: Dict[str, Any]) -> Dict[str, Any]:
        torch = self.torch
        state = np.array(obs.state, dtype=np.float32)
        if state.shape[0] != self.policy.config.robot_state_feature.shape[0]:
            raise PolicyServerError(f"state has {state.shape[0]} dims, the policy expects {self.policy.config.robot_state_feature.shape[0]}")
        state[list(self.zero_state)] = 0.0
        batch: Dict[str, Any] = {"observation.state": torch.from_numpy(state).unsqueeze(0)}
        if self.image_keys:
            img = torch.from_numpy(np.ascontiguousarray(obs.image_rgb)).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
            if self._resize is not None and tuple(img.shape[-2:]) != self.image_hw:
                img = self._resize(img)
            batch[self.image_keys[0]] = img
        for k, v in extra.items():
            if not k.startswith("_"):
                batch[k] = torch.as_tensor(np.asarray(v, dtype=np.float32)).unsqueeze(0)
        batch = self.preprocessor(batch)
        # lerobot's select_action pops the (empty) action entry before queueing; the processors add it as None
        batch = {k_: v for k_, v in batch.items() if v is not None and k_ != "action"}
        if self.image_keys:
            batch[self._OBS_IMAGES] = torch.stack([batch[k] for k in self.image_keys], dim=-4)
        return batch

    def _swap_scheduler(self, name: str) -> None:
        """Sample with another scheduler than the training one (DDIM with few steps is the usual speed-up)."""
        from lerobot.policies.diffusion.modeling_diffusion import _make_noise_scheduler

        cfg = self.policy.config
        self.policy.diffusion.noise_scheduler = _make_noise_scheduler(
            name.upper(),
            num_train_timesteps=cfg.num_train_timesteps,
            beta_start=cfg.beta_start,
            beta_end=cfg.beta_end,
            beta_schedule=cfg.beta_schedule,
            clip_sample=cfg.clip_sample,
            clip_sample_range=cfg.clip_sample_range,
            prediction_type=cfg.prediction_type,
        )
