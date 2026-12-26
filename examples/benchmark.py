"""Reproduce the blocked placement and fixed-window export trials, optionally with measured ink maps."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from windingjoin.geometry import (
    blocked,
    grid,
    linear_field,
    local_fit,
    match,
    pairs,
    revised,
    sample,
)
from windingjoin.io import map_sample, native
from windingjoin.patch import JoinRejected, join, neighbors, switches

HERE = Path(__file__).resolve().parents[1]
CODES = ["0211", "1447", "0139"]


def inspect(p, left, right, shift):
    # Separate interpolation implementation for the input coordinates.
    worst = 0.0
    for k, g, rc in [(1, left, p.left_rc), (2, right, p.right_rc)]:
        ok = p.owner == k
        xy = rc[ok].T
        if k == 1:
            assert (np.floor(xy) == xy).all()
            actual = g.xyz[tuple(xy.astype(int))]
        else:
            actual = np.stack(
                [
                    map_coordinates(
                        g.xyz[..., i],
                        xy,
                        order=1,
                        prefilter=False,
                        mode="constant",
                        cval=np.nan,
                    )
                    for i in range(3)
                ],
                1,
            )
        err = np.linalg.norm(actual - p.xyz[ok], axis=1)
        assert np.isfinite(err).all() and err.max() < 0.003
        worst = max(worst, float(err.max()))
    assert np.isnan(p.xyz[p.owner == 0]).all()
    bounds = [10.0, -1.0]
    differences = []
    hits = np.zeros_like(p.owner, bool)
    for (u, v), q in zip(neighbors(), switches(p.owner)):
        hits[u] |= q
        hits[v] |= q
        both = (p.owner[u] > 0) & (p.owner[v] > 0)
        sizes = np.linalg.norm(p.xyz[u] - p.xyz[v], axis=-1) / left.step
        bounds = [
            min(bounds[0], float(sizes[both].min())),
            max(bounds[1], float(sizes[both].max())),
        ]
        differences.extend(sizes[q].tolist())
    before = sample(right, p.left_rc[hits] - shift)
    after = sample(right, p.right_rc[hits])
    reference = left.xyz[tuple(p.left_rc[hits].astype(int).T)]
    valid = np.isfinite(before).all(1)
    assert np.isfinite(reference).all() and np.isfinite(after).all()
    old = np.linalg.norm(before - reference, axis=1) * left.mm / left.step
    new = np.linalg.norm(after - reference, axis=1) * left.mm / left.step
    assert new.max() < 0.321 * left.mm and 0.5499 <= bounds[0] <= bounds[1] <= 1.5501
    update = {
        "max_transfer_voxels": worst,
        "min_edge_ratio": bounds[0],
        "max_edge_ratio": bounds[1],
        "min_cross_step": min(differences),
        "max_cross_step": max(differences),
        "mean_cross_step": float(np.mean(differences)),
        "legacy_fraction": float(valid.mean()),
        "legacy_median_mm": float(np.median(old[valid])) if valid.any() else None,
        "stitched_median_mm": float(np.median(new[valid])) if valid.any() else None,
        "max_chart_gap_mm": float(new.max()),
        "max_normal_gap_mm": float(
            p.report["max_normal_difference_voxels"] * left.mm / left.step
        ),
    }
    return update


def coordinates(a, mm, truth):
    band_width = round(8 / mm)
    band = (a[:, 0] // band_width).astype(int)
    output = np.full((len(a), 2), np.nan)
    valid = np.isfinite(truth)
    for fold in range(4):
        train = a[band % 4 != fold]
        for k in np.unique(band[(band % 4 == fold) & valid]):
            use = (band == k) & valid
            ctr = band_width * (k + 0.5) - 0.5
            fit = linear_field(train, ctr, mm, "near")
            if fit:
                A, t, _ = fit
                sing = np.linalg.svd(A, compute_uv=False)
                if (
                    0.67 < sing.min()
                    and sing.max() < 1.5
                    and np.linalg.det(A) > 0.57
                    and np.trace(A) > 1.4
                ):
                    output[use] = a[use, :2] @ A + t
                    continue
            r, t = local_fit(train, ctr, mm)
            x, _ = pairs(a[use])
            dest = r * x + t
            output[use] = np.column_stack([dest.imag, dest.real])
    errors = np.linalg.norm(output - a[:, 2:4], axis=1) * mm
    assert (
        np.array_equal(np.isfinite(errors), valid)
        and np.max(abs(errors[valid] - truth[valid])) < 0.0001
    )
    return output[valid]


def blocked_scores(a, mm, shift):
    """Band centers are fixed before fitting. Every location has the same mask for all placements."""
    err = blocked(a, mm)
    values, changed = revised(a, mm, err, "near")
    valid = np.isfinite(values)
    n = int(valid.sum())
    cover = round(n / max(1, len(a)), 6)
    rows = len(np.unique(a[:, 0]))
    eligible = n >= 250 and cover >= 0.4 and rows >= 80
    result = {
        "matches": len(a),
        "rows": rows,
        "evaluated": n,
        "coverage": cover,
        "eligible": eligible,
        "fallback": int((valid & ~changed).sum()),
    }
    if n:
        p = a[valid]
        layout = np.linalg.norm(p[:, :2] + shift - p[:, 2:4], axis=1) * mm
        for name, dist in zip(
            ["layout", "translation", "rigid", "local_rigid", "affine"],
            [layout, *err[valid].T, values[valid]],
        ):
            for level, v in zip((50, 90, 99), np.percentile(dist, [50, 90, 99])):
                result[f"{name}_{level}"] = round(float(v), 6)
            result[name + "_over_1mm"] = float(np.mean(dist > 1.0))
        result["best_global_50"] = min(result["translation_50"], result["rigid_50"])
    return result, values


def quartiles(a, left, right, shift):
    """Use the same three requests for each eligible pair, including rejections."""
    for percentile, row in zip(
        (25, 50, 75), np.percentile(np.unique(a[:, 0]), [25, 50, 75], method="nearest")
    ):
        result = {"row": int(row), "percentile": percentile}
        try:
            p = join(left, right, float(row), 42, 18, a)
            result.update(
                status="exported",
                nodes=int((p.owner > 0).sum()),
                seam=p.report["seam_edges"],
                covered=p.report["support"],
                rows_crossing=p.report["fraction_of_rows_crossing"],
            )
            result.update(inspect(p, left, right, shift))
        except JoinRejected as e:
            result.update(status="rejected", reason=str(e))
        yield result


def ink_agreement(maps, facts, left, right, a, values, shift):
    locations = coordinates(a, left.mm, values)
    pts = a[np.isfinite(values)].astype("d")
    if facts[left.name] != facts[right.name]:
        raise ValueError("Inconsistent scale between maps")

    def plane(g):
        per, dy, dx = facts[g.name]
        if (dy, dx) != g.sense or not np.isclose(per, g.mm / 0.01728):
            raise ValueError("Unexpected map spacing or order")
        v = maps[g.name]
        if v.ndim != 2 or v.dtype != np.uint8:
            raise ValueError("A measured 2D uint8 map is required")
        img = np.ascontiguousarray(v[::dy, ::dx])

        def measure(rc):
            return (map_sample(img, native(g, rc), per / 8.0, 0.4375) - 1.0) / 254.0

        return measure

    read = plane(left)
    x = plane(right)(pts[:, :2])
    known = read(pts[:, 2:4])
    before = read(pts[:, :2] + shift)
    after = read(locations)
    raw = np.isfinite(x)
    old = raw & np.isfinite(before)
    new = raw & np.isfinite(after)
    joint = old & new
    ok = bool(joint.sum() >= max(0.1 * len(joint), 250))
    result = {
        "evaluated": len(pts),
        "support0": int(old.sum()),
        "support1": int(new.sum()),
        "common": int(joint.sum()),
        "eligible": ok,
    }
    if ok:
        xx = x[joint]
        bb = before[joint]
        aa = after[joint]
        result.update(
            before=float(np.mean(abs(bb - xx))),
            after=float(np.mean(abs(aa - xx))),
            matched=float(np.nanmean(abs(known[joint] - xx))),
        )
        if min(xx.std(), bb.std(), aa.std()) >= 0.01:
            result.update(
                r_before=float(np.corrcoef(xx, bb)[0, 1]),
                r_after=float(np.corrcoef(xx, aa)[0, 1]),
            )
    return result


def save(folder, name, rows):
    if not rows:
        return
    with (folder / (name + ".csv")).open("x", newline="", encoding="utf8") as f:
        keys = ["scroll", "pair", "development"]
        writer = csv.DictWriter(
            f,
            fieldnames=keys
            + sorted(set().union(*(row.keys() for row in rows)) - set(keys)),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def main(args):
    if not __debug__:
        raise SystemExit("Run without -O so verification remains enabled")
    layout = args.origins or HERE / "results" / args.code / "layout.json"
    meta = json.loads(layout.read_text())
    origins = meta["origins"]
    names = sorted(origins, reverse=True)
    if names != [f"w{i:03d}" for i in range(len(names), 0, -1)]:
        raise ValueError("Unexpected winding series")
    if args.pair is not None:
        if not 2 <= args.pair <= len(names):
            raise ValueError("Pair number out of range")
        names = [f"w{k:03d}" for k in (args.pair, args.pair - 1)]
    out = args.output
    out.mkdir(parents=True, exist_ok=False)

    def load(key):
        return grid(args.windings / key, meta["um"], *meta["order"])

    maps = None
    placements = []
    exports = []
    ink = []
    start = time.monotonic()
    try:
        if args.maps:
            maps = np.load(args.maps, allow_pickle=False)
            facts = json.loads(str(maps["facts"]))
        left = load(names[0])
        for i, key in enumerate(names[1:], 1):
            if (out / "PAUSE").exists():
                raise SystemExit("Pause requested")
            right = load(key)
            info = {
                "scroll": args.code,
                "pair": left.name + "-" + key,
                "development": args.code == "0211" and int(left.name[1:]) % 5 == 0,
            }
            shift = np.array(origins[key]) - np.array(origins[left.name])
            anchors = match(left, right)
            metrics, dist = blocked_scores(anchors, left.mm, shift)
            placements.append({**info, **metrics})
            if metrics["eligible"]:
                if not args.skip_windows:
                    exports.extend(
                        {**info, **r} for r in quartiles(anchors, left, right, shift)
                    )
                if maps is not None:
                    check = ink_agreement(
                        maps, facts, left, right, anchors, dist, shift
                    )
                    ink.append({**info, **check})
            if i % 10 == 0 or i == len(names) - 1:
                print(
                    f"{args.code}  {i}/{len(names) - 1} pairs  {len(exports)} windows  {time.monotonic() - start:.0f} s",
                    flush=True,
                )
            left = right
    finally:
        if maps is not None:
            maps.close()
    save(out, "placements", placements)
    save(out, "windows", exports)
    save(out, "ink", ink)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("code", choices=CODES)
    p.add_argument(
        "windings", type=Path, help="Directory containing w001, w002 and so on"
    )
    p.add_argument("output", type=Path, help="New results directory")
    p.add_argument(
        "--pair",
        type=int,
        help="Run only the pair starting at this outer winding number",
    )
    p.add_argument(
        "--origins",
        type=Path,
        help="Use another layout.json in place of the archived full-sheet offsets",
    )
    p.add_argument(
        "--maps",
        type=Path,
        help="Optional NPZ of measured ink maps described in BENCHMARK.md",
    )
    p.add_argument(
        "--skip-windows",
        action="store_true",
        help="Omit the slower actual construction trials",
    )
    main(p.parse_args())
