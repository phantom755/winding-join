"""Recreate the layout and optional map archive from an installed ScrollRead checkout."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def layout(windings, keys, settings, code):
    from scipy.spatial import cKDTree
    from scrollread import score, surface, whole

    class OneWorker(cKDTree):
        def query(self, *a, **kw):
            kw["workers"] = 1
            return super().query(*a, **kw)

    previous = score.cKDTree
    score.cKDTree = OneWorker
    try:
        config = json.loads(
            (Path(surface.__file__).parent / "scrolls.json").read_text()
        )["PHerc" + code]
        if not np.isclose(config["um"], settings["um"]):
            raise ValueError("Voxel pitch mismatch")
        inputs = [surface.Surface(windings / k) for k in keys]
        orientation = [tuple(slice(None, None, s) for s in settings["order"])] * len(
            inputs
        )
        axis = surface.axis_of(inputs, config.get("axis"))
        xy = whole.laid_out(inputs, orientation, axis)
        if not np.isfinite(xy).all():
            raise ValueError("Nonfinite origin in baseline")
        files = {
            name: hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()
            for name, mod in [("surface", surface), ("whole", whole), ("score", score)]
        }
        return {
            "origins": dict(zip(keys, xy.tolist())),
            "order": settings["order"],
            "um": settings["um"],
            "module_hashes": files,
        }
    finally:
        score.cKDTree = previous


def small(folder, key):
    from scrollread.maps import Map
    from scrollread.pictures import turned

    data = Map(folder / key / "ink")
    if not np.isclose(data.about["um"], 17.28):
        raise ValueError("Expected the default half-size probability map")
    order = turned(data.about, "ACW")
    metadata = [data.about["pixels_per_node"], order[0].step, order[1].step]
    return data.read(every=8)[order].copy(), metadata


def reduce_maps(reading, keys, out):
    facts = {}
    packed = {}
    for i, k in enumerate(keys):
        packed[k], facts[k] = small(reading, k)
        if i % 10 == 0:
            print(f"Reduced {i + 1}/{len(keys)} maps", flush=True)
    with out.open("xb") as f:
        np.savez_compressed(f, facts=json.dumps(facts), **packed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("code", choices=["0211", "1447", "0139"])
    p.add_argument(
        "source",
        type=Path,
        help="Windings directory, or a ScrollRead result folder if using --maps",
    )
    p.add_argument("output", type=Path, help="New layout JSON, or NPZ for --maps")
    p.add_argument(
        "--maps",
        action="store_true",
        help="Package measured ink maps instead of computing the whole-sheet layout",
    )
    args = p.parse_args()
    base = json.loads((ROOT / "results" / args.code / "layout.json").read_text())
    names = sorted(base["origins"], reverse=True)
    if args.output.exists():
        raise FileExistsError("Choose a new output file")
    if args.maps:
        reduce_maps(args.source, names, args.output)
    else:
        result = layout(args.source, names, base, args.code)
        delta = max(
            float(np.max(np.abs(np.asarray(result["origins"][k]) - base["origins"][k])))
            for k in names
        )
        print(f"Maximum difference from the packaged layout is {delta:.6g} grid nodes")
        with args.output.open("x", encoding="utf8") as f:
            f.write(json.dumps(result, indent=2) + "\n")
