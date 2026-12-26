"""Isolate the change in placement with a common cut and a fixed published map."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import tifffile

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from benchmark import HERE, inspect
from matplotlib.lines import Line2D
from references import FILES, data, project, regions

from windingjoin.geometry import Grid, grid, sample
from windingjoin.io import map_sample
from windingjoin.patch import join


def render(code, num, row, source, cache):
    cfg = json.loads((HERE / "results" / code / "layout.json").read_text())
    path = source / ("PHerc" + code) / "windings"
    left, right = (
        grid(path / f"w{i:03d}", cfg["um"], *cfg["order"]) for i in (num, num - 1)
    )
    delta = np.array(cfg["origins"][right.name]) - np.array(cfg["origins"][left.name])
    p = join(left, right, row, 34, 14)
    # Hold the selected crossing and left sample positions fixed. Do not join XYZ across the old cut.
    metrics = inspect(p, left, right, delta)
    names = [k for k in FILES if k.startswith(code + "-")]
    refpath = data(names[0], cache, False, True)
    ref = grid(refpath / "mesh", cfg["um"], columns=1)
    values = tifffile.imread(refpath / "reader-v3.tif")
    if not np.allclose(values.shape, np.array(ref.ok.shape) * ref.step):
        raise ValueError("Reference map scale")

    def project_one(g, indices):
        pts = sample(g, indices.reshape(-1, 2)).reshape((*indices.shape[:-1], 3))
        part = Grid(g.name, pts, np.isfinite(pts).all(axis=-1), g.step, g.sense, g.mm)
        rc, dist, angle = project(part, ref)
        a = map_sample(values, rc, ref.step) / 255.0
        a[~((dist < 5) & (angle >= 0.90))] = np.nan
        return a

    l = project_one(left, p.left_rc)
    r0 = project_one(right, p.left_rc - delta)
    r1 = project_one(right, p.right_rc)

    def compose(r):
        return np.where(p.owner == 1, l, np.where(p.owner == 2, r, np.nan))

    base, local = compose(r0), compose(r1)
    ok = p.owner == 1
    if not np.array_equal(base[ok], local[ok], equal_nan=True):
        raise RuntimeError("The left chart must be identical")
    edge = regions(p.owner, left.mm)["cut_nodes"]
    common = round(metrics["legacy_fraction"] * edge.sum())
    score = {
        "scroll": code,
        "left": left.name,
        "right": right.name,
        "row": row,
        "seam_nodes": int(edge.sum()),
        "joint": common,
        "layout_gap_mm": metrics["legacy_median_mm"],
        "local_gap_mm": metrics["stitched_median_mm"],
        "covered_layout": int(np.isfinite(base).sum()),
        "covered_local": int(np.isfinite(local).sum()),
    }
    return (base, local), edge, left.mm, score


def draw(inputs, cache, dest):
    fig = plt.figure(figsize=(13.6, 8.6), facecolor="#fcfcfa")
    dark = "#122e3c"
    muted = "#435d67"
    teal = "#006d66"
    red = "#923c2c"

    def text(x, y, s, size=10, weight=False, color=muted, **kw):
        fig.text(
            x,
            y,
            s,
            ha="left",
            va="center",
            color=color,
            fontsize=size,
            weight="bold" if weight else "normal",
            **kw,
        )

    text(0.043, 0.946, "What changes at a winding boundary?", 20, True, dark)
    text(
        0.043,
        0.9,
        "The left side stays fixed. Only the position sampled on the right changes. Both views use the published Reader v3 map.",
        11,
    )
    cm = plt.get_cmap("gray_r").copy()
    cm.set_bad("#bdc8c8")
    results = []
    for i, args in enumerate([("0211", 19, 423), ("1447", 37, 716)]):
        maps, edge, mm, report = render(*args, inputs, cache)
        results.append(report)
        top = 0.809 - i * 0.372
        for j, (v, caption, k, color) in enumerate(
            zip(
                maps,
                ["Overview placement", "Local placement"],
                ["layout_gap_mm", "local_gap_mm"],
                [red, teal],
            )
        ):
            x = 0.043 + 0.473 * j
            width = 0.439
            height = width * (13.6 / 8.6) * v.shape[0] / v.shape[1]
            title = f"PHerc. {int(args[0])}   /   {caption}"
            text(x, top + 0.028, title, 11.3, True, dark)
            fig.text(
                x + width,
                top + 0.028,
                f"{report[k]:.3f} mm gap",
                ha="right",
                va="center",
                fontsize=11,
                weight="bold",
                color=color,
            )
            ax = fig.add_axes([x, top - height, width, height])
            ax.imshow(v, interpolation="nearest", vmin=0, vmax=1, cmap=cm)
            ax.axis("off")
            y, c = np.where(edge)
            for y0 in np.unique(y)[::6]:
                x0 = np.mean(c[y == y0])
                ax.scatter(
                    x0, y0, s=6, facecolor="#10f1d5", edgecolors=dark, linewidths=0.5
                )
            n = len(v)
            ax.plot(
                [3, 3 + 5 / mm],
                [n - 5] * 2,
                color="white",
                lw=4.0,
                solid_capstyle="butt",
            )
            ax.plot(
                [3, 3 + 5 / mm], [n - 5] * 2, color=dark, lw=2.4, solid_capstyle="butt"
            )
            ax.text(
                3,
                n - 7,
                "5 mm",
                fontsize=8.3,
                color=dark,
                va="bottom",
                bbox={
                    "boxstyle": "round,pad=0.10",
                    "fc": "white",
                    "ec": "none",
                    "alpha": 0.86,
                },
            )
        text(
            0.043,
            top - 0.315,
            f"Median 3D separation at {report['joint']} of {report['seam_nodes']} cut nodes with both placements supported. Dots follow the same cut in each view.",
            9.5,
        )
    fig.add_artist(
        Line2D(
            [0.043, 0.955],
            [0.096, 0.096],
            color="#b6c3c3",
            lw=0.7,
            transform=fig.transFigure,
        )
    )
    text(
        0.043,
        0.066,
        "Gray marks missing reference or mesh support. This diagnostic uses the fitted cut. The withheld-strip benchmark is separate.",
        9.7,
        True,
        dark,
    )
    text(
        0.043,
        0.031,
        "Vesuvius Challenge   /   Published surfaces and Reader v3   •   Sheetwalk windings   •   ScrollRead offsets   •   CC BY-NC 4.0",
        9.4,
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=134, metadata={"Software": "Winding Join"})
    plt.close(fig)
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "inputs",
        type=Path,
        help="Parent directory of PHerc0211 and PHerc1447 from windings.py",
    )
    p.add_argument(
        "references",
        type=Path,
        help="Reference cache after both references.py --ink runs",
    )
    p.add_argument("output", type=Path)
    a = p.parse_args()
    draw(a.inputs, a.references, a.output)
