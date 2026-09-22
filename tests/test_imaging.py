import numpy as np

from reachy2_teleop.imaging import fit_aspect


def test_fit_aspect_crop_and_pad():
    wide = np.zeros((720, 1280, 3), np.uint8)
    wide[:, 160:1120] = 255  # the central 4:3 region
    c = fit_aspect(wide, 4 / 3, "crop")
    assert c.shape == (720, 960, 3) and c.min() == 255
    p = fit_aspect(wide, 4 / 3, "pad")
    assert p.shape == (960, 1280, 3) and p[0].max() == 0 and p[480].max() == 255
    square = fit_aspect(np.zeros((480, 640, 3), np.uint8), 4 / 3, "crop")
    assert square.shape == (480, 640, 3)  # already 4:3: untouched
    assert fit_aspect(wide, 4 / 3, "none").shape == wide.shape
