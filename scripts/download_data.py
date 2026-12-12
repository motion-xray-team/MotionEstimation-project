"""Download the Middlebury optical-flow scenes used in the report.

Middlebury is the reference benchmark for optical flow. For each scene we get:

* frame10.png and frame11.png : the two consecutive photos;
* flow10.flo                  : the TRUE motion between them (from a hidden
                                fluorescent texture painted on the objects).

The frames are RGB, but our pipeline turns them into grayscale anyway.

Usage
-----
    python3 scripts/download_data.py            # downloads the default scenes
    python3 scripts/download_data.py --list     # show available scenes
    python3 scripts/download_data.py --scenes RubberWhale Venus

Why we download in a script instead of committing the images
------------------------------------------------------------
The two archives weigh 33 MB + 13 MB. Git is not made for big binary files,
and the teacher's machine can regenerate them with one command. The report
cites the source (vision.middlebury.edu/flow/data).
"""

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "middlebury"
RAW = DEST / "_raw"

FRAMES_ZIP = "other-color-allframes.zip"
GT_ZIP = "other-gt-flow.zip"
BASE_URL = "https://vision.middlebury.edu/flow/data/comp/zip/"

# Scenes that come with a ground-truth .flo file (frame 10 -> frame 11).
AVAILABLE = (
    "Dimetrodon",
    "Grove2",
    "Grove3",
    "Hydrangea",
    "RubberWhale",
    "Urban2",
    "Urban3",
    "Venus",
)

# Three scenes cover the report: small motion, large motion, complex motion.
DEFAULT_SCENES = ("RubberWhale", "Venus", "Grove3")


def download(url, path):
    """Download `url` to `path` unless it is already there."""
    path = Path(path)
    if path.exists() and path.stat().st_size > 0:
        print(f"  already there: {path.name} ({path.stat().st_size / 1e6:.0f} MB)")
        return path
    print(f"  downloading {path.name} ...")
    path.parent.mkdir(parents=True, exist_ok=True)
    # The Middlebury server rejects Python's default user agent (HTTP 403),
    # so we introduce ourselves as a normal browser.
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request) as response, open(path, "wb") as out:
        out.write(response.read())
    print(f"  done: {path.name} ({path.stat().st_size / 1e6:.0f} MB)")
    return path


def extract_member(zip_path, member, out_path):
    """Extract one file from a zip archive."""
    with zipfile.ZipFile(zip_path) as zf:
        try:
            data = zf.read(member)
        except KeyError:
            raise SystemExit(f"Missing {member} inside {Path(zip_path).name}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(data)


def fetch_scene(scene, frames_zip, gt_zip):
    """Copy frame10, frame11 and flow10.flo of one scene into data/middlebury/."""
    out = DEST / scene
    if (out / "frame0.png").exists() and (out / "flow_gt.flo").exists():
        print(f"  {scene}: already extracted")
        return

    print(f"  {scene}: extracting")
    extract_member(frames_zip, f"other-data/{scene}/frame10.png", out / "frame0.png")
    extract_member(frames_zip, f"other-data/{scene}/frame11.png", out / "frame1.png")
    extract_member(gt_zip, f"other-gt-flow/{scene}/flow10.flo", out / "flow_gt.flo")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="list available scenes")
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=list(DEFAULT_SCENES),
        help=f"scenes to download (default: {' '.join(DEFAULT_SCENES)})",
    )
    args = parser.parse_args(argv)

    if args.list:
        print("Available scenes:", ", ".join(AVAILABLE))
        return 0

    unknown = [s for s in args.scenes if s not in AVAILABLE]
    if unknown:
        raise SystemExit(f"Unknown scene(s): {unknown}. Use --list.")

    DEST.mkdir(parents=True, exist_ok=True)
    print("1/2 frames archive")
    frames_zip = download(BASE_URL + FRAMES_ZIP, RAW / FRAMES_ZIP)
    print("2/2 ground-truth archive")
    gt_zip = download(BASE_URL + GT_ZIP, RAW / GT_ZIP)

    print("extracting scenes")
    for scene in args.scenes:
        fetch_scene(scene, frames_zip, gt_zip)

    print(f"\nDone. Data in {DEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
