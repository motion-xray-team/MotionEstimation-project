"""Noise robustness experiment: Horn-Schunck vs Lucas-Kanade under Gaussian noise.

Protocol
--------
1. Load the raw synthetic grayscale pair (no blur yet) in [0, 1].
2. Add zero-mean Gaussian sensor noise N(0, noise_std) to both frames, clipped
   to [0, 1] (fixed random seed for reproducibility).
3. Apply the standard Gaussian pre-smoothing (sigma=1.5) used everywhere else.
4. Run both Horn-Schunck (alpha=0.02, iters=200) and Lucas-Kanade (window=15)
   and compare their EPE and angular error against the exact ground truth.

Outputs:
* experiments/results/noise_robustness.csv
* report/figures/fig_noise_robustness.png
"""

import csv
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.ground_truth import synthetic_gt  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    angular_error,
    bad_pixel_rate,
    compute_epe,
)
from src.horn_schunck import horn_schunck  # noqa: E402
from src.lucas_kanade import lucas_kanade  # noqa: E402
from src.preprocessing import load_pair  # noqa: E402

DATA = ROOT / "data" / "synthetic"
RESULTS = ROOT / "experiments" / "results"
FIGURES = ROOT / "report" / "figures"

NOISE_LEVELS = (0.0, 0.01, 0.02, 0.05, 0.10, 0.15)
PRE_SIGMA = 1.5
SEED = 42


def add_gaussian_noise(image, std, rng):
    """Add zero-mean Gaussian noise of standard deviation `std` to a [0, 1] frame."""
    if std <= 0.0:
        return image.copy()
    noisy = image + rng.normal(0.0, std, size=image.shape)
    return np.clip(noisy, 0.0, 1.0)


def save_noise_plot(rows, path):
    """Plot EPE and angular error versus Gaussian noise level for HS and LK."""
    hs_rows = [r for r in rows if r["method"] == "Horn-Schunck"]
    lk_rows = [r for r in rows if r["method"] == "Lucas-Kanade"]

    sigmas = [r["noise_std"] for r in hs_rows]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    axes[0].plot(
        sigmas,
        [r["epe_px"] for r in hs_rows],
        marker="o",
        linewidth=2,
        label="Horn-Schunck (global)",
    )
    axes[0].plot(
        sigmas,
        [r["epe_px"] for r in lk_rows],
        marker="s",
        linewidth=2,
        label="Lucas-Kanade (local, w=15)",
    )
    axes[0].set_xlabel("Gaussian noise std (on [0, 1] intensity)")
    axes[0].set_ylabel("Mean EPE (pixels)")
    axes[0].set_title("Endpoint Error vs Noise Level")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    axes[1].plot(
        sigmas,
        [r["angular_error_deg"] for r in hs_rows],
        marker="o",
        linewidth=2,
        label="Horn-Schunck (global)",
    )
    axes[1].plot(
        sigmas,
        [r["angular_error_deg"] for r in lk_rows],
        marker="s",
        linewidth=2,
        label="Lucas-Kanade (local, w=15)",
    )
    axes[1].set_xlabel("Gaussian noise std (on [0, 1] intensity)")
    axes[1].set_ylabel("Mean Angular Error (degrees)")
    axes[1].set_title("Angular Error vs Noise Level")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    fig.suptitle("Robustness to Additive Gaussian Noise (Synthetic Pair)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    # Load unblurred [0, 1] frames so noise mimics real camera noise before filtering.
    raw0, raw1 = load_pair(DATA / "frame0.png", DATA / "frame1.png", sigma=0.0)
    gt = synthetic_gt()
    rng = np.random.default_rng(SEED)

    rows = []
    for noise_std in NOISE_LEVELS:
        noisy0 = add_gaussian_noise(raw0, noise_std, rng)
        noisy1 = add_gaussian_noise(raw1, noise_std, rng)

        I0 = gaussian_filter(noisy0, sigma=PRE_SIGMA)
        I1 = gaussian_filter(noisy1, sigma=PRE_SIGMA)

        print(f"[noise_std = {noise_std:.2f}]")
        for method_name, func in (
            ("Horn-Schunck", lambda: horn_schunck(I0, I1)),
            ("Lucas-Kanade", lambda: lucas_kanade(I0, I1, window=15)),
        ):
            start = time.perf_counter()
            flow = func()
            runtime_ms = (time.perf_counter() - start) * 1000.0

            row = {
                "noise_std": noise_std,
                "method": method_name,
                "epe_px": compute_epe(flow, gt),
                "angular_error_deg": angular_error(flow, gt),
                "bad_pixel_rate_3px": bad_pixel_rate(flow, gt),
                "runtime_ms": runtime_ms,
            }
            rows.append(row)
            print(
                f"  {method_name:14s} EPE={row['epe_px']:.4f} px  "
                f"AE={row['angular_error_deg']:.2f} deg  "
                f"bad={row['bad_pixel_rate_3px'] * 100:.1f}%  "
                f"time={runtime_ms:.1f} ms"
            )

    csv_path = RESULTS / "noise_robustness.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig_path = FIGURES / "fig_noise_robustness.png"
    save_noise_plot(rows, fig_path)

    print(f"\nSaved table:  {csv_path.relative_to(ROOT)}")
    print(f"Saved figure: {fig_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
