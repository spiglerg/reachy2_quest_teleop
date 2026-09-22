"""LeRobotChunkBackend on a tiny randomly initialized lerobot DiffusionPolicy (CPU): the training-time input path
(zeroed state dims, image resize, checkpoint processors), chunk shape, unnormalization, zeroed action dims."""

import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lerobot")

from reachy2_teleop.policy_backends import LeRobotChunkBackend  # noqa: E402
from reachy2_teleop.policy_link import Observation, PolicyServerError  # noqa: E402

IMG_KEY = "observation.images.OBS_TORSO"


def _make_checkpoint(root, n_obs_steps=1):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.policies.factory import make_pre_post_processors

    cfg = DiffusionConfig(
        input_features={
            IMG_KEY: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 48, 64)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(25,)),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(22,))},
        n_obs_steps=n_obs_steps,
        horizon=16,
        n_action_steps=8,
        down_dims=(32, 64, 128),
        diffusion_step_embed_dim=32,
        spatial_softmax_num_keypoints=4,
        crop_shape=None,
        num_train_timesteps=10,
        num_inference_steps=2,
        device="cpu",
    )
    torch.manual_seed(0)
    policy = DiffusionPolicy(cfg)
    stats = {
        IMG_KEY: {"mean": torch.full((3, 1, 1), 0.5), "std": torch.full((3, 1, 1), 0.25), "min": torch.zeros(3, 1, 1), "max": torch.ones(3, 1, 1)},
        "observation.state": {"min": -torch.ones(25), "max": torch.ones(25), "mean": torch.zeros(25), "std": torch.ones(25)},
        "action": {"min": -2 * torch.ones(22), "max": 2 * torch.ones(22), "mean": torch.zeros(22), "std": torch.ones(22)},
    }
    pre, post = make_pre_post_processors(cfg, dataset_stats=stats)
    policy.save_pretrained(root)
    pre.save_pretrained(root)
    post.save_pretrained(root)
    with open(os.path.join(root, "training_run.json"), "w") as f:
        json.dump({"dataset": "/somewhere/reachy2_three_cups", "effective_metadata_fps": 13.9, "zero_action_indices": [14, 15, 16, 19, 20, 21], "zero_state_indices": [14, 15, 16, 19, 20, 21, 22, 23, 24]}, f)
    return cfg


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("ckpt"))
    _make_checkpoint(root)
    return root


def _obs(t=0.0, h=480, w=640, seed=0):
    rng = np.random.default_rng(seed)
    return Observation(t=t, state=rng.normal(size=25).astype(np.float32), image_rgb=rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8), eef={})


def test_backend_info_and_plan(checkpoint):
    b = LeRobotChunkBackend(checkpoint, device="cpu")
    info = b.info()
    assert info["policy_fps"] == 13.9 and info["n_action_steps"] == 8 and info["horizon"] == 16
    assert info["action_dim"] == 22 and info["state_dim"] == 25 and info["image_key"] == IMG_KEY and info["image_hw"] == [48, 64]
    assert info["dataset_name"] == "reachy2_three_cups" and info["num_inference_steps"] == 2 and info["scheduler"] == "DDPMScheduler"
    assert info["zero_state_indices"] == [14, 15, 16, 19, 20, 21, 22, 23, 24]

    b.reset({"episode": 0})
    assert b.observe(_obs()) == {}
    chunk, diag = b.plan(_obs(t=1.0))
    assert chunk.shape == (8, 22) and chunk.dtype == np.float32 and np.all(np.isfinite(chunk))
    assert np.all(chunk[:, [14, 15, 16, 19, 20, 21]] == 0)
    assert np.abs(chunk).max() <= 2.0 + 1e-4  # unnormalized into the action stats' range (clip_sample)
    assert diag["inference_ms"] >= 0 and b.plans == 1 and b.frames == 2

    # a plan without a frame is refused for an image policy
    with pytest.raises(PolicyServerError):
        b.plan(Observation(t=2.0, state=np.zeros(25, np.float32), image_rgb=None))
    # wrong state size is refused
    with pytest.raises(PolicyServerError):
        b.plan(Observation(t=2.0, state=np.zeros(7, np.float32), image_rgb=_obs().image_rgb))


def test_zeroed_state_dims_do_not_change_the_plan(checkpoint):
    b = LeRobotChunkBackend(checkpoint, device="cpu")
    o1 = _obs(seed=1)
    o2 = Observation(t=o1.t, state=o1.state.copy(), image_rgb=o1.image_rgb, eef={})
    o2.state[[14, 15, 16, 19, 20, 21, 22, 23, 24]] = 123.0  # neck / base: must be ignored
    torch.manual_seed(1)
    b.reset({})
    c1, _ = b.plan(o1)
    torch.manual_seed(1)
    b.reset({})
    c2, _ = b.plan(o2)
    assert np.allclose(c1, c2)


def test_scheduler_and_steps_override(checkpoint):
    b = LeRobotChunkBackend(checkpoint, device="cpu", scheduler="ddim", num_inference_steps=3, policy_fps=15.0)
    info = b.info()
    assert info["scheduler"] == "DDIMScheduler" and info["num_inference_steps"] == 3 and info["policy_fps"] == 15.0
    b.reset({})
    chunk, _ = b.plan(_obs())
    assert chunk.shape == (8, 22) and np.all(np.isfinite(chunk))
