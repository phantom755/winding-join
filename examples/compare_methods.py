"""Compare Winding Join 0.1 and 0.2 on the very same requests and withheld positions."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from benchmark import CODES, HERE, blocked_scores, inspect, save

from windingjoin.geometry import grid, match
from windingjoin.locate import offsets
from windingjoin.patch import JoinRejected, join


def placement(data, mm, errors):
    """Use the published affine error whenever the new estimate declines."""
    width = round(8 / mm)
    bands = (data[:, 0] // width).astype(int)
    valid = np.isfinite(errors)
    proposed = errors.copy()
    changed = 0
    for fold in range(4):
        train = data[bands % 4 != fold]
        for k in np.unique(bands[valid & (bands % 4 == fold)]):
            which = np.flatnonzero(valid & (bands == k))
            q = data[which, :2].astype(float)
            v = offsets(train, q, (k + 0.5) * width - 0.5, mm)
            good = np.isfinite(v).all(1)
            used = which[good]
            proposed[used] = (
                np.linalg.norm(q[good] + v[good] - data[used, 2:4], axis=1) * mm
            )
            changed += len(used)
    out = {"fallback": int(valid.sum()) - changed}
    for name, arr in (("classic", errors[valid]), ("quadratic", proposed[valid])):
        out[name + "_over_3mm"] = int(np.sum(arr > 3))
        for q in (50, 90, 99):
            out[name + "_" + str(q)] = round(float(np.percentile(arr, q)), 6)
    return out


def windows(left, right, anchors, shift):
    rows = np.percentile(np.unique(anchors[:, 0]), [25, 50, 75], method="nearest")
    for percentile, row in zip((25, 50, 75), rows, strict=True):
        for method in ("classic", "quadratic"):
            info = {"row": int(row), "percentile": percentile, "method": method}
            try:
                patch = join(left, right, float(row), 42, 18, anchors, method=method)
            except JoinRejected as exc:
                info.update(status="rejected", reason=str(exc))
            else:
                info.update(
                    status="exported",
                    nodes=int((patch.owner > 0).sum()),
                    seam=patch.report["seam_edges"],
                )
                info.update(inspect(patch, left, right, shift))
            yield info


def main(args):
    if not __debug__:
        raise SystemExit("Run with normal assertion checks")
    meta = json.loads((HERE / "results" / args.code / "layout.json").read_text())
    names = sorted(meta["origins"], reverse=True)
    if args.pair:
        if not 2 <= args.pair <= len(names):
            raise ValueError("Pair number out of range")
        names = [f"w{i:03d}" for i in (args.pair, args.pair - 1)]
    args.output.mkdir(parents=True, exist_ok=False)

    def read(name):
        return grid(args.windings / name, meta["um"], *meta["order"])

    left = read(names[0])
    t = time.monotonic()
    fits = []
    exports = []
    for i, n in enumerate(names[1:], 1):
        if (args.output / "PAUSE").exists():
            raise SystemExit("Pause requested")
        right = read(n)
        attrs = {
            "scroll": args.code,
            "pair": left.name + "-" + n,
            "development": args.code == "0211" and int(left.name[1:]) % 5 == 0,
        }
        shift = np.subtract(meta["origins"][right.name], meta["origins"][left.name])
        a = match(left, right)
        scores, errors = blocked_scores(a, left.mm, shift)
        info = {
            **attrs,
            "eligible": scores["eligible"],
            "evaluated": scores["evaluated"],
            "matches": scores["matches"],
        }
        if scores["eligible"]:
            info.update(placement(a, left.mm, errors))
            if not args.skip_windows:
                exports.extend({**attrs, **x} for x in windows(left, right, a, shift))
        fits.append(info)
        left = right
        if i % 10 == 0 or i == len(names) - 1:
            print(
                f"{args.code} pair {i}/{len(names) - 1}, {len(exports)} requests, {time.monotonic() - t:.1f} s",
                flush=True,
            )
    save(args.output, "comparison", fits)
    save(args.output, "exports", exports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("code", choices=CODES)
    parser.add_argument("windings", type=Path)
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--pair", type=int, help="Outer winding of a single pair")
    parser.add_argument("--skip-windows", action="store_true")
    main(parser.parse_args())
