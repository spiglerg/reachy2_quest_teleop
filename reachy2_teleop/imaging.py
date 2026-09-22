"""Small image helpers shared by the headset stream and the dataset recorder."""

from __future__ import annotations

import numpy as np


def fit_aspect(img: np.ndarray, aspect: float = 4.0 / 3.0, mode: str = "crop") -> np.ndarray:
    """Bring an image to the given width/height ratio.

    ``crop`` keeps the centre (same pixel scale, less field of view); ``pad`` adds black bars (full field of
    view, smaller content). The Quest app blits whatever it receives onto a 4:3 texture, so wide frames must be
    fitted before streaming or they are stretched.
    """
    if mode in (None, "none"):
        return img
    h, w = img.shape[:2]
    target_w = int(round(h * aspect))
    if abs(target_w - w) <= 1:
        return img
    if mode == "crop":
        if w > target_w:
            x0 = (w - target_w) // 2
            return img[:, x0 : x0 + target_w]
        target_h = int(round(w / aspect))
        y0 = (h - target_h) // 2
        return img[y0 : y0 + target_h, :]
    if mode == "pad":
        if w > target_w:
            target_h = int(round(w / aspect))
            out = np.zeros((target_h, w) + img.shape[2:], dtype=img.dtype)
            y0 = (target_h - h) // 2
            out[y0 : y0 + h] = img
            return out
        out = np.zeros((h, target_w) + img.shape[2:], dtype=img.dtype)
        x0 = (target_w - w) // 2
        out[:, x0 : x0 + w] = img
        return out
    raise ValueError(f"unknown fit mode {mode!r}")
