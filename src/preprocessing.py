"""Image loading and preprocessing shared by Horn-Schunck and Lucas-Kanade.

Both methods must receive the exact same preprocessed frames so the comparison
is fair: grayscale float64 images normalized to [0, 1], lightly smoothed with
a Gaussian filter to reduce derivative noise.
"""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def load_grayscale(path, sigma=1.5):
    """Load an image as a (H, W) float64 grayscale array in [0, 1].

    Parameters
    ----------
    path : str or Path
        Path to the image file.
    sigma : float
        Standard deviation of the Gaussian pre-smoothing (0 disables blur).

    Returns
    -------
    image : (H, W) float64 ndarray in [0, 1]
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    with Image.open(path) as img:
        gray = np.asarray(img.convert("L"), dtype=np.float64) / 255.0

    if sigma and sigma > 0:
        gray = gaussian_filter(gray, sigma=float(sigma))

    return gray


def load_pair(path0, path1, sigma=1.5):
    """Load and preprocess two consecutive frames with identical settings.

    Parameters
    ----------
    path0, path1 : str or Path
        Paths to frame t and frame t+1.
    sigma : float
        Gaussian smoothing standard deviation (default 1.5).

    Returns
    -------
    I0, I1 : tuple of (H, W) float64 ndarrays in [0, 1]
    """
    I0 = load_grayscale(path0, sigma=sigma)
    I1 = load_grayscale(path1, sigma=sigma)

    if I0.shape != I1.shape:
        raise ValueError(f"Frame shapes differ: {I0.shape} vs {I1.shape}")

    return I0, I1
