"""Sweep the Horn-Schunck smoothness weight (alpha) on the synthetic pair.

Tests several values of alpha (for images normalized in [0, 1]) and records
EPE, angular error, bad-pixel rate, mean flow, and runtime.

Outputs:
* experiments/results/hs_sweep.csv
* experiments/outputs/hs_alpha_*.npy
* report/figures/fig_hs_alpha_sweep.png
"""

import csv
import statistics
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.ground_truth import synthetic_gt  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    angular_error,
    bad_pixel_rate,
    compute_epe,
)
from src.horn_schunck import horn_schunck  # noqa: E402
from src.preprocessing import load_pair  # noqa: E402

DATA = ROOT / "data" / "synthetic"
OUT = ROOT / "experiments" / "outputs"
RESULTS = ROOT / "experiments" / "results"
FIGURES = ROOT / "report" / "figures"

# Values for [0, 1] images (note: alpha=0.02 corresponds to ~5 in [0, 255] scale).
ALPHAS = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
ITERS = 200


def save_sweep_plot(rows, path):
    """Plot EPE and angular error as a function of alpha (log scale)."""
    alphas = [r["alpha"] for r in rows]
    epes = [r["epe_px"] for r in rows]
    aes = [r["angular_error_deg"] for r in rows]

    best_idx = int(np.argmin(epes))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    axes[0].semilogx(alphas, epes, marker="o", linewidth=2, color="#1f77b4")
    axes[0].scatter(
        [alphas[best_idx]],
        [epes[best_idx]],
        color="#d62728",
        s=80,
        zorder=5,
        label=f"Best: alpha={alphas[best_idx]} (EPE={epes[best_idx]:.3f} px)",
    )
    axes[0].set_xlabel("Smoothness parameter alpha (log scale)")
    axes[0].set_ylabel("Mean EPE (pixels)")
    axes[0].set_title("Horn-Schunck: Endpoint Error vs alpha")
    axes[0].grid(True, which="both", linestyle="--", alpha=0.4)
    axes[0].legend()

    axes[1].semilogx(alphas, aes, marker="s", linewidth=2, color="#2ca02c")
    axes[1].set_xlabel("Smoothness parameter alpha (log scale)")
    axes[1].set_ylabel("Mean Angular Error (degrees)")
    axes[1].set_title("Horn-Schunck: Angular Error vs alpha")
    axes[1].grid(True, which="both", linestyle="--", alpha=0.4)

    fig.suptitle(f"Effect of smoothness parameter alpha (iters={ITERS})", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    I0, I1 = load_pair(DATA / "frame0.png", DATA / "frame1.png")
    gt = synthetic_gt()

    # Warm-up run
    horn_schunck(I0, I1, alpha=0.02, iters=ITERS)

    rows = []
    for alpha in ALPHAS:
        timings = []
        flow = None
        for _ in range(3):
            start = time.perf_counter()
            flow = horn_schunck(I0, I1, alpha=alpha, iters=ITERS)
            timings.append((time.perf_counter() - start) * 1000.0)
        runtime_ms = statistics.median(timings)

        np.save(OUT / f"hs_alpha_{alpha}.npy", flow)

        row = {
            "alpha": alpha,
            "iters": ITERS,
            "epe_px": compute_epe(flow, gt),
            "angular_error_deg": angular_error(flow, gt),
            "bad_pixel_rate_3px": bad_pixel_rate(flow, gt),
            "runtime_ms": runtime_ms,
            "mean_u": float(flow[..., 0].mean()),
            "mean_v": float(flow[..., 1].mean()),
        }
        rows.append(row)
        print(
            f"alpha={alpha:5.3f}  EPE={row['epe_px']:.4f} px  "
            f"AE={row['angular_error_deg']:.2f} deg  "
            f"bad={row['bad_pixel_rate_3px'] * 100:.1f}%  "
            f"time={runtime_ms:.1f} ms  "
            f"mean=({row['mean_u']:.2f}, {row['mean_v']:.2f})"
        )

    csv_path = RESULTS / "hs_sweep.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig_path = FIGURES / "fig_hs_alpha_sweep.png"
    save_sweep_plot(rows, fig_path)

    print(f"\nSaved table:  {csv_path.relative_to(ROOT)}")
    print(f"Saved figure: {fig_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
