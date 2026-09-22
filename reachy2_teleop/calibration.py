"""Quest-space -> Reachy torso-frame position calibration (scale + translation offset).

``p_reachy = scale * UNITY_TO_REACHY @ p_unity + offset``

The offset absorbs where the operator stands relative to the Quest tracking
origin and the height of that origin. It is (re)computed with the X button by
matching both controllers to the robot's current end-effector positions, and it
is persisted so it survives restarts as long as the operator does not move or
re-center the headset. No rotation is calibrated: face the same direction as
when the headset was re-centered.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

DEFAULT_CALIB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "quest_calibration.json")


@dataclass
class Calibration:
    scale: float = 1.0
    # Reachy torso frame is roughly 1.0 m above the floor; a floor-level Quest origin
    # therefore maps to z = -1.0. Only a starting point: use the X button to align.
    offset: list = field(default_factory=lambda: [0.0, 0.0, -1.0])
    source: str = "default"

    def offset_np(self) -> np.ndarray:
        return np.asarray(self.offset, dtype=np.float64)

    def save(self, path: str = DEFAULT_CALIB_PATH) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str = DEFAULT_CALIB_PATH, scale_override: Optional[float] = None) -> "Calibration":
        calib = cls()
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            calib = cls(
                scale=float(data.get("scale", calib.scale)),
                offset=[float(v) for v in data.get("offset", calib.offset)],
                source=str(data.get("source", "file")),
            )
        if scale_override is not None:
            calib.scale = float(scale_override)
        return calib
