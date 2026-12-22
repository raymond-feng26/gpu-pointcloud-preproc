#!/usr/bin/env python3
"""Download a few KITTI Velodyne frames without fetching whole archives.

Each KITTI drive is one zip that is mostly camera images. This script reads the
zip over HTTP range requests and saves only evenly spaced LiDAR frames.

    pip install remotezip
    python3 scripts/fetch_kitti.py --out data/kitti --frames 10

Data: KITTI raw dataset, CC BY-NC-SA 3.0 (non-commercial). Do not commit it.
Geiger et al., "Vision meets Robotics: The KITTI Dataset", IJRR 2013.
"""
import argparse
import pathlib

from remotezip import RemoteZip

BASE = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/kitti")
    ap.add_argument("--frames", type=int, default=10, help="frames per drive")
    ap.add_argument("--drives", nargs="+", default=["2011_09_26_drive_0001"])
    ap.add_argument("--base", default=BASE)
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for drive in args.drives:
        with RemoteZip(f"{args.base}/{drive}/{drive}_sync.zip") as z:
            names = sorted(n for n in z.namelist()
                           if "/velodyne_points/data/" in n and n.endswith(".bin"))
            if not names:
                raise SystemExit(f"{drive}: no Velodyne frames found")
            count = min(args.frames, len(names))
            for i in range(count):
                name = names[i * len(names) // count]
                data = z.read(name)
                path = out / f"{drive}_{pathlib.PurePosixPath(name).name}"
                path.write_bytes(data)
                print(f"{path}: {len(data) // 16} points")


if __name__ == "__main__":
    main()
