"""Ground-truth flow loading: synthetic .npy and Middlebury .flo files.

Flow convention: (H, W, 2), flow[y, x] = (u, v) = (dx, dy).
"""

from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_GT = PROJECT_ROOT / "data" / "synthetic" / "flow_gt.npy"

FLO_MAGIC = 202021.25


def synthetic_gt(path=None):
    """Load the synthetic ground-truth flow as float64 (H, W, 2)."""
    path = SYNTHETIC_GT if path is None else Path(path)
    flow = np.load(path).astype(np.float64)
    if flow.ndim != 3 or flow.shape[-1] != 2:
        raise ValueError(f"Expected flow (H, W, 2), got {flow.shape}")
    return flow


def load_flo(path):
    """Read a Middlebury .flo file into a float64 (H, W, 2) array."""
    with open(path, "rb") as f:
        magic = np.fromfile(f, np.float32, count=1)
        if magic.size != 1 or magic[0] != FLO_MAGIC:
            raise ValueError(f"Invalid .flo magic in {path}: {magic}")
        width = int(np.fromfile(f, np.int32, count=1)[0])
        height = int(np.fromfile(f, np.int32, count=1)[0])
        data = np.fromfile(f, np.float32, count=2 * width * height)
        if data.size != 2 * width * height:
            raise ValueError(
                f"Truncated .flo file {path}: expected {2 * width * height} values, got {data.size}"
            )
    return data.reshape(height, width, 2).astype(np.float64)


def scale_flow(flow, factor):
    """Scale a flow field (e.g. after downscaling frames by `factor`)."""
    return np.asarray(flow, dtype=np.float64) * float(factor)


def valid_mask(flow, max_magnitude=100.0):
    """Pixels whose ground truth can be trusted.

    Some benchmark files contain a handful of corrupted vectors (values around
    1e9). They are not real motion: they are holes in the ground truth. We
    ignore them instead of letting two pixels ruin the average score.
    """
    flow = np.asarray(flow, dtype=np.float64)
    magnitude = np.hypot(flow[..., 0], flow[..., 1])
    return np.isfinite(magnitude) & (magnitude <= float(max_magnitude))
