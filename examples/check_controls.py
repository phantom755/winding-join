"""Compare the two documented full CT examples with the recorded numerical arrays."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1] / "results"


def content(a):
    a = np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<"))
    return {
        "shape": list(a.shape),
        "dtype": a.dtype.str,
        "sha256": hashlib.sha256(a).hexdigest(),
    }


def measure(folder):
    ct = folder / "ct"
    blocks = json.loads((ct / "hashes.json").read_text())
    record = json.loads((ct / "result.json").read_text())
    if record["depths"] != list(range(-12, 13)):
        raise ValueError("Need the full 25-plane CT example")
    result = {
        "volume": record["source"],
        "blocks": len(blocks),
        "blocks_sha256": hashlib.sha256(
            json.dumps(blocks, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }
    for f in ["mesh/x.tif", "mesh/y.tif", "mesh/z.tif", "source.tif"]:
        result[f] = content(tifffile.imread(folder / f))
    for name in ["volume.npy", "valid.npy", "section.npy"]:
        result[name] = content(np.load(ct / name, mmap_mode="r", allow_pickle=False))
    return result


def check(code, folder):
    expected = json.loads((ROOT / code / "arrays.json").read_text())
    actual = measure(folder)
    bad = [k for k in set(expected) | set(actual) if expected.get(k) != actual.get(k)]
    if bad:
        raise ValueError(
            "Different numerical output for "
            + ", ".join(sorted(bad))
            + ". Check CT source, settings, dependency versions and numerical rounding."
        )
    print(
        f"PHerc. {int(code)} matched recorded coordinates, sources, CT block digest, 25 planes, mask and XY section."
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("code", choices=["0211", "1447"])
    cli.add_argument("folder", type=Path)
    a = cli.parse_args()
    check(a.code, a.folder)
