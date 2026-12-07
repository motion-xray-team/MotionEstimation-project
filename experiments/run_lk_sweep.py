"""Sweep the Lucas-Kanade window size on the synthetic pair.

Saves one table (EPE, angular error, bad-pixel rate, runtime) and the flow
fields, so the figures can be regenerated later without recomputing.
"""

import csv
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.ground_truth import synthetic_gt  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    angular_error,
    bad_pixel_rate,
    compute_epe,
)
from src.lucas_kanade import lucas_kanade  # noqa: E402
from src.preprocessing import load_pair  # noqa: E402

DATA = ROOT / "data" / "synthetic"
OUT = ROOT / "experiments" / "outputs"
RESULTS = ROOT / "experiments" / "results"

WINDOWS = (5, 15, 31)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    I0, I1 = load_pair(DATA / "frame0.png", DATA / "frame1.png")
    gt = synthetic_gt()

    # Warm-up run: the first call pays for lazy imports / cache effects.
    lucas_kanade(I0, I1, window=15)

    rows = []
    for window in WINDOWS:
        timings = []
        flow = None
        for _ in range(3):
            start = time.perf_counter()
            flow = lucas_kanade(I0, I1, window=window)
            timings.append((time.perf_counter() - start) * 1000.0)
        runtime_ms = statistics.median(timings)

        np.save(OUT / f"lk_w{window}.npy", flow)

        row = {
            "window": window,
            "epe_px": compute_epe(flow, gt),
            "angular_error_deg": angular_error(flow, gt),
            "bad_pixel_rate_3px": bad_pixel_rate(flow, gt),
            "runtime_ms": runtime_ms,
            "mean_u": float(flow[..., 0].mean()),
            "mean_v": float(flow[..., 1].mean()),
        }
        rows.append(row)
        print(
            f"window={window:2d}  EPE={row['epe_px']:.4f} px  "
            f"AE={row['angular_error_deg']:.2f} deg  "
            f"bad={row['bad_pixel_rate_3px']:.3f}  "
            f"time={runtime_ms:.1f} ms  "
            f"mean=({row['mean_u']:.2f}, {row['mean_v']:.2f})"
        )

    csv_path = RESULTS / "lk_sweep.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved table: {csv_path}")
    print(f"Saved flows: {OUT}/lk_w*.npy")


if __name__ == "__main__":
    main()
