"""Checks for the colour wheel and for masked evaluation."""

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.ground_truth import valid_mask  # noqa: E402
from evaluation.metrics import compute_epe  # noqa: E402
from visualization.color_wheel import flow_to_rgb  # noqa: E402


def _one_arrow(u, v, max_magnitude=1.0):
    flow = np.zeros((1, 1, 2))
    flow[0, 0] = (u, v)
    rgb, _ = flow_to_rgb(flow, max_magnitude=max_magnitude)
    return rgb[0, 0]


def test_colour_wheel_directions():
    # Right is red, down is green (image coordinates: v grows downwards).
    assert np.allclose(_one_arrow(1, 0), [1, 0, 0], atol=1e-6)
    assert np.allclose(_one_arrow(0, 1), [0.5, 1, 0], atol=1e-6)
    assert np.allclose(_one_arrow(-1, 0), [0, 1, 1], atol=1e-6)


def test_still_pixel_is_black():
    assert np.allclose(_one_arrow(0, 0), [0, 0, 0])


def test_brighter_means_faster():
    slow = _one_arrow(0.25, 0, max_magnitude=1.0)
    fast = _one_arrow(0.75, 0, max_magnitude=1.0)
    assert fast.max() > slow.max()


def test_valid_mask_removes_corrupted_vectors():
    flow = np.zeros((2, 2, 2))
    flow[0, 0] = (2.0, 1.0)
    flow[1, 1] = (1e9, 1e9)  # corrupted ground-truth pixel
    mask = valid_mask(flow)
    assert mask.sum() == 3
    assert not mask[1, 1]


def test_masked_epe_ignores_corrupted_pixels():
    gt = np.zeros((2, 2, 2))
    gt[0, 0] = (2.0, 1.0)
    gt[1, 1] = (1e9, 1e9)
    zero = np.zeros_like(gt)
    mask = valid_mask(gt)
    assert np.isclose(compute_epe(zero, gt, mask=mask), np.sqrt(5) / 3)
