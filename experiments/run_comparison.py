"""Main comparison table: Horn-Schunck vs Lucas-Kanade on the same frames.

This is the table the report and the slides are built from. Every row uses:

* the same preprocessing (grayscale + Gaussian sigma=1.5, from load_pair);
* the same metrics (EPE, angular error, bad-pixel rate);
* the same ground-truth validity mask (Middlebury has a few corrupted pixels);
* hyperparameters tuned on the synthetic pair only, then frozen:
    - Lucas-Kanade : window = 15
    - Horn-Schunck : alpha = 0.02, 200 iterations
    - Pyramid LK   : 3 levels, window = 15

Output: experiments/results/comparison.csv
"""

import csv
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.ground_truth import load_flo, synthetic_gt, valid_mask  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    angular_error,
    bad_pixel_rate,
    compute_epe,
)
from src.horn_schunck import horn_schunck  # noqa: E402
from src.lucas_kanade import lucas_kanade, lucas_kanade_pyramid  # noqa: E402
from src.preprocessing import load_pair  # noqa: E402

RESULTS = ROOT / "experiments" / "results"
SYNTH = ROOT / "data" / "synthetic"
MID = ROOT / "data" / "middlebury"

SCENES = ("RubberWhale", "Venus", "Grove3")


def cases():
    """Yield (name, frame0, frame1, ground truth)."""
    yield (
        "synthetic",
        SYNTH / "frame0.png",
        SYNTH / "frame1.png",
        synthetic_gt(),
    )
    for scene in SCENES:
        folder = MID / scene
        if not (folder / "frame0.png").exists():
            print(f"  skipping {scene}: run scripts/download_data.py first")
            continue
        yield (
            scene,
            folder / "frame0.png",
            folder / "frame1.png",
            load_flo(folder / "flow_gt.flo"),
        )


def measure(function, repeat=3):
    """Median runtime in milliseconds, after one warm-up call."""
    function()
    timings = []
    flow = None
    for _ in range(repeat):
        start = time.perf_counter()
        flow = function()
        timings.append((time.perf_counter() - start) * 1000.0)
    return flow, statistics.median(timings)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = []

    for name, path0, path1, gt in cases():
        I0, I1 = load_pair(path0, path1)
        mask = valid_mask(gt)
        print(f"[{name}] {I0.shape[1]}x{I0.shape[0]} - {mask.mean() * 100:.1f}% valid GT")

        methods = (
            ("Lucas-Kanade", lambda: lucas_kanade(I0, I1, window=15)),
            ("LK + pyramid", lambda: lucas_kanade_pyramid(I0, I1, window=15, levels=3)),
            ("Horn-Schunck", lambda: horn_schunck(I0, I1)),
        )

        for method, function in methods:
            flow, runtime_ms = measure(function, repeat=1)
            row = {
                "dataset": name,
                "method": method,
                "epe_px": compute_epe(flow, gt, mask=mask),
                "angular_error_deg": angular_error(flow, gt, mask=mask),
                "bad_pixel_rate_3px": bad_pixel_rate(flow, gt, mask=mask),
                "runtime_ms": runtime_ms,
                "mean_true_speed": float(
                    np.mean(np.hypot(gt[..., 0], gt[..., 1])[mask])
                ),
                "max_true_speed": float(
                    np.max(np.hypot(gt[..., 0], gt[..., 1])[mask])
                ),
            }
            rows.append(row)
            print(
                f"  {method:14s} EPE={row['epe_px']:6.3f} px  "
                f"AE={row['angular_error_deg']:6.2f} deg  "
                f"bad={row['bad_pixel_rate_3px'] * 100:5.1f}%  "
                f"time={runtime_ms:7.0f} ms"
            )

    path = RESULTS / "comparison.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
