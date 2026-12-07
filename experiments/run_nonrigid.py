"""Non-rigid deformation test (required by the assignment).

The brief asks to discuss the methods "face aux objets non rigides (à tester)".
A rigid scene (a moving toy) does not show the difference between a local and a
global method. A *deforming* scene does.

Protocol
--------
We take one real photo (Grove3) and deform it with a known, smooth field:

    u(x, y) = A * sin(2*pi*y / lambda)
    v(x, y) = A * sin(2*pi*x / lambda + pi/3)

Then frame1(y, x) = frame0(y + v, x + u) (bilinear + cubic interpolation).

Because we wrote the field ourselves, the ground truth is exact: no
measurement, no approximation, no excuse.

We then run Horn-Schunck (global) and Lucas-Kanade (local) on the same pair.

Expected: HS imposes smoothness and reproduces the wave, but flattens the
texture details; LK follows the deformation where there is texture and returns
(0, 0) in flat areas (sky).

Outputs
-------
experiments/outputs/nonrigid_{gt,lk,hs}.npy
experiments/results/nonrigid.csv
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.metrics import (  # noqa: E402
    angular_error,
    bad_pixel_rate,
    compute_epe,
)
from src.horn_schunck import horn_schunck  # noqa: E402
from src.lucas_kanade import lucas_kanade  # noqa: E402
from src.preprocessing import load_pair  # noqa: E402

IMAGE = ROOT / "data" / "middlebury" / "Grove3" / "frame0.png"
OUT = ROOT / "experiments" / "outputs"
RESULTS = ROOT / "experiments" / "results"

AMPLITUDE = 3.0  # pixels
WAVELENGTH = 110.0  # pixels


def deformation_flow(shape, amplitude=AMPLITUDE, wavelength=WAVELENGTH):
    """Known smooth non-rigid flow field, shape (H, W, 2)."""
    height, width = shape
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    u = amplitude * np.sin(2.0 * np.pi * yy / wavelength)
    v = amplitude * np.sin(2.0 * np.pi * xx / wavelength + np.pi / 3.0)
    return np.stack([u, v], axis=-1)


def warp(image, flow):
    """Build the next frame: frame1(x) = frame0(x - flow(x)).

    A point at x must appear at x + flow, so to fill pixel x of the new image
    we read the old image at x - flow.
    """
    height, width = image.shape
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    coords = [yy - flow[..., 1], xx - flow[..., 0]]
    return map_coordinates(image, coords, order=3, mode="reflect")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    I0 = load_pair(IMAGE, IMAGE)[0]  # grayscale, blurred, [0, 1]
    gt = deformation_flow(I0.shape)
    I1 = warp(I0, gt)

    flows = {}
    rows = []

    for name, function in (
        ("Lucas-Kanade", lambda: lucas_kanade(I0, I1, window=15)),
        ("Horn-Schunck", lambda: horn_schunck(I0, I1)),
    ):
        start = time.perf_counter()
        flow = function()
        runtime_ms = (time.perf_counter() - start) * 1000.0

        key = "lk" if name.startswith("Lucas") else "hs"
        flows[key] = flow
        np.save(OUT / f"nonrigid_{key}.npy", flow)

        row = {
            "method": name,
            "epe_px": compute_epe(flow, gt),
            "angular_error_deg": angular_error(flow, gt),
            "bad_pixel_rate_3px": bad_pixel_rate(flow, gt),
            "runtime_ms": runtime_ms,
            "mean_u": float(flow[..., 0].mean()),
            "mean_v": float(flow[..., 1].mean()),
        }
        rows.append(row)
        print(
            f"{name:14s} EPE={row['epe_px']:.3f} px  "
            f"AE={row['angular_error_deg']:.2f} deg  "
            f"bad={row['bad_pixel_rate_3px'] * 100:.1f}%  "
            f"time={runtime_ms:.0f} ms"
        )

    np.save(OUT / "nonrigid_gt.npy", gt)
    np.save(OUT / "nonrigid_frame1.npy", I1)

    with open(RESULTS / "nonrigid.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved flows in {OUT}")
    print(f"Saved table in {RESULTS / 'nonrigid.csv'}")


if __name__ == "__main__":
    main()
