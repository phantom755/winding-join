"""Make two overlapping nonplanar tifxyz grids with an analytically known surface."""

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile

STEP = 18.0
UM = 9.362


def height(x, y):
    return 850 + 22 * np.cos(x / 18) + 14 * np.sin(y / 17)


def make_example(out, shift_z=0.0, shift_x=116.25, hole=True, elastic=True):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    y, x = np.mgrid[:124, :145].astype(float)
    warp = 0.65 * np.sin(y / 16) if elastic else 0.0
    for side, xx, yy, dz in [
        ("left", x, y, 0.0),
        ("right", x + shift_x + warp, y + 0.375, shift_z),
    ]:
        dest = out / side
        dest.mkdir()
        xyz = np.stack(
            [520 + STEP * xx, 400 + STEP * yy, height(xx, yy) + dz], -1
        ).astype("<f4")
        # The test hole lies on the left of the overlap, outside the right chart.
        if hole and side == "left":
            xyz[57:67, 85:92, :] = -1.0
        for i, axis in enumerate("xyz"):
            tifffile.imwrite(
                dest / (axis + ".tif"),
                np.ascontiguousarray(xyz[:, ::-1, i]),
                metadata=None,
            )
        info = {
            "scale": [1 / STEP] * 2,
            "uuid": side,
            "type": "seg",
            "format": "tifxyz",
        }
        (dest / "meta.json").write_text(json.dumps(info) + "\n", encoding="utf8")
        scalar = 1 + 0.2 * np.cos(xx / 5) + 0.3 * np.sin(yy / 7)
        scalar[xyz[:, :, 0] < 0] = 0
        tifffile.imwrite(
            out / (side + ".tif"),
            np.ascontiguousarray(scalar[:, ::-1], dtype="<f4"),
            metadata=None,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path, help="New output directory")
    ap.add_argument(
        "--separate",
        action="store_true",
        help="Offset one mesh by half a node in depth to test rejection",
    )
    opts = ap.parse_args()
    make_example(opts.directory, shift_z=9.0 if opts.separate else 0.0)
