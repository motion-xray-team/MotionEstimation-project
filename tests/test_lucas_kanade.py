"""Acceptance test for Lucas-Kanade on the synthetic pair."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.ground_truth import synthetic_gt  # noqa: E402
from evaluation.metrics import compute_epe  # noqa: E402
from src.lucas_kanade import lucas_kanade  # noqa: E402
from src.preprocessing import load_pair  # noqa: E402

DATA = ROOT / "data" / "synthetic"


def test_lucas_kanade_finds_synthetic_motion():
    I0, I1 = load_pair(DATA / "frame0.png", DATA / "frame1.png")
    flow = lucas_kanade(I0, I1, window=15)

    assert flow.shape == (256, 256, 2)
    assert np.isfinite(flow).all()

    mean = flow.mean(axis=(0, 1))
    assert abs(mean[0] - 2.0) < 0.5
    assert abs(mean[1] - 1.0) < 0.5

    assert compute_epe(flow, synthetic_gt()) < 0.5
