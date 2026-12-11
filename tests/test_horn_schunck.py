"""Unit and acceptance tests for preprocessing, gradients, and Horn-Schunck."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.ground_truth import synthetic_gt  # noqa: E402
from evaluation.metrics import compute_epe  # noqa: E402
from src.gradients import compute_gradients  # noqa: E402
from src.horn_schunck import horn_schunck  # noqa: E402
from src.preprocessing import load_pair  # noqa: E402

DATA = ROOT / "data" / "synthetic"


def test_load_pair_returns_normalized_grayscale():
    I0, I1 = load_pair(DATA / "frame0.png", DATA / "frame1.png")
    assert I0.shape == (256, 256)
    assert I1.shape == (256, 256)
    assert I0.dtype == np.float64
    assert 0.0 <= I0.min() and I0.max() <= 1.0
    assert 0.0 <= I1.min() and I1.max() <= 1.0


def test_gradients_satisfy_brightness_constancy():
    I0, I1 = load_pair(DATA / "frame0.png", DATA / "frame1.png")
    Ix, Iy, It = compute_gradients(I0, I1)
    assert Ix.shape == I0.shape
    assert Iy.shape == I0.shape
    assert It.shape == I0.shape
    # True synthetic motion is (u=2, v=1) => Ix*2 + Iy*1 + It should be ~0.
    residual = np.median(np.abs(Ix * 2.0 + Iy * 1.0 + It))
    assert residual < 0.005


def test_horn_schunck_finds_synthetic_motion():
    I0, I1 = load_pair(DATA / "frame0.png", DATA / "frame1.png")
    flow = horn_schunck(I0, I1)

    assert flow.shape == (256, 256, 2)
    assert np.isfinite(flow).all()

    mean = flow.mean(axis=(0, 1))
    assert abs(mean[0] - 2.0) < 0.5
    assert abs(mean[1] - 1.0) < 0.5

    assert compute_epe(flow, synthetic_gt()) < 0.5


def test_horn_schunck_zero_motion_on_identical_frames():
    I0, _ = load_pair(DATA / "frame0.png", DATA / "frame1.png")
    flow = horn_schunck(I0, I0, alpha=0.02, iters=50)
    assert np.allclose(flow, 0.0)


def test_quiver_renders_without_error():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from visualization.quiver import draw_quiver

    I0, _ = load_pair(DATA / "frame0.png", DATA / "frame1.png")
    gt = synthetic_gt()
    fig, ax = plt.subplots()
    draw_quiver(ax, I0, gt, step=32, title="Smoke test")
    plt.close(fig)
