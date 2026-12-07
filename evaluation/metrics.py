"""Evaluation metrics: endpoint error (EPE), angular error, bad-pixel rate.

All functions expect flow fields of shape (H, W, 2), flow[y, x] = (u, v).
"""

import numpy as np


def _as_flow_pair(flow, gt):
    flow = np.asarray(flow, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    if flow.shape != gt.shape:
        raise ValueError(f"Flow shapes differ: {flow.shape} vs {gt.shape}")
    if flow.ndim != 3 or flow.shape[-1] != 2:
        raise ValueError(f"Expected flow (H, W, 2), got {flow.shape}")
    return flow, gt


def _masked_mean(values, mask):
    """Average `values` over the pixels where `mask` is True."""
    if mask is None:
        return float(np.mean(values))
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != values.shape:
        raise ValueError(f"Mask shape {mask.shape} != values shape {values.shape}")
    if not mask.any():
        raise ValueError("Mask selects no pixel")
    return float(np.mean(values[mask]))


def endpoint_error_map(flow, gt):
    """Per-pixel Euclidean endpoint error in pixels."""
    flow, gt = _as_flow_pair(flow, gt)
    diff = flow - gt
    return np.sqrt(np.sum(diff * diff, axis=-1))


def compute_epe(flow, gt, mask=None):
    """Mean endpoint error (EPE) in pixels.

    `mask` (optional) restricts the average to "trustworthy" pixels: some
    Middlebury ground-truth files contain a few corrupted values, and a single
    1e9-pixel error would destroy the mean.
    """
    return _masked_mean(endpoint_error_map(flow, gt), mask)


def angular_error_map(flow, gt, degrees=True):
    """Per-pixel angular error (Barron et al.) with the +1 trick."""
    flow, gt = _as_flow_pair(flow, gt)
    u, v = flow[..., 0], flow[..., 1]
    gu, gv = gt[..., 0], gt[..., 1]
    cos_angle = (1.0 + u * gu + v * gv) / (
        np.sqrt(1.0 + u * u + v * v) * np.sqrt(1.0 + gu * gu + gv * gv)
    )
    angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
    return np.degrees(angle) if degrees else angle


def angular_error(flow, gt, degrees=True, mask=None):
    """Mean angular error, in degrees by default."""
    return _masked_mean(angular_error_map(flow, gt, degrees=degrees), mask)


def bad_pixel_rate(flow, gt, threshold=3.0, mask=None):
    """Fraction of pixels whose EPE is above `threshold` pixels."""
    epe = endpoint_error_map(flow, gt)
    outlier = epe > threshold
    if mask is None:
        return float(np.mean(outlier))
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != outlier.shape:
        raise ValueError(f"Mask shape {mask.shape} != values shape {outlier.shape}")
    return float(np.mean(outlier[mask]))
