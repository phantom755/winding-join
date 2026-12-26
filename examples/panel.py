"""Draw the measured CT, two surface intersections and ink agreement on the common reference footprint."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ct_view import TEAL as SOURCE_TEAL
from ct_view import intersection, scalebar
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from read_ct import read_mesh
from references import compare, regions

DARK = "#102c38"
SUB = "#445e66"
PAPER = "#f9faf7"
TEAL = "#08f6d4"
GOLD = "#ffbc3e"
PINK = "#ff56ba"
GRAY = "#b9c2c2"


def panel(folder, cache, dest):
    results, ref, close, maps = compare(folder, cache, ink=True)
    meta = json.loads((folder / "ct/result.json").read_text())
    z, y, x = meta["center_zyx"]
    notes = json.loads((folder / "report.json").read_text())
    scan = results["reference"]
    um = meta["voxel_um"]
    mesh, owner = read_mesh(folder)
    a = np.load(folder / "ct/volume.npy", mmap_mode="r")
    b = np.load(folder / "ct/valid.npy")
    plane = a[meta["depths"].index(0)]
    section = np.load(folder / "ct/section.npy")
    direction = tuple(slice(None, None, v) for v in notes["left_order"])
    surface = np.where(b[direction], plane[direction], np.nan)
    cut = regions(owner, notes["mm_per_node"])["cut_nodes"][direction]
    footprint = close & np.isfinite(np.stack(list(maps.values()))).all(0)
    _edge_y, edge_x = np.nonzero(cut)
    if not len(edge_x):
        raise ValueError("Missing seam")
    fr = (np.median(edge_x) + 0.5) / cut.shape[1]
    left, right = notes["left"], notes["right"]
    title = f"PHerc. {int(scan[:4])}    /    {left} to {right}"
    width = 14.0
    height = 8.1
    ratio = width / height
    fig = plt.figure(figsize=(width, height), facecolor=PAPER)

    def label(x, y, s, size=10, clr=SUB, bold=False, **kwargs):
        fig.text(
            x, y, s, color=clr, size=size, weight="bold" if bold else "normal", **kwargs
        )

    label(0.04, 0.934, title, 21, DARK, True)
    label(
        0.958,
        0.942,
        "WINDING JOIN     /     MEASURED CONTROL",
        10,
        DARK,
        True,
        ha="right",
    )
    label(
        0.04,
        0.89,
        f"CT pitch {um:g} µm     •     Native right row {int(notes['requested_right_row'])}     •     Reference surface {scan.split('-')[1]}     •     All maps use the same physical coordinates",
        10,
    )
    fig.add_artist(
        Line2D(
            [0.04, 0.96],
            [0.862, 0.862],
            color="#a9b6b8",
            lw=0.8,
            transform=fig.transFigure,
        )
    )

    def axes(x0, top, w, shape, title):
        h = ratio * w * shape[0] / shape[1]
        label(x0, top + 0.018, title, 10.8, DARK, True)
        ax = fig.add_axes([x0, top - h, w, h])
        ax.axis("off")
        return ax, top - h

    def ticks(ax):
        for ya, dy in [(0, 0.05), (1, -0.05)]:
            ax.plot(
                [fr, fr], [ya, ya + dy], color="#11181c", lw=3.5, transform=ax.transAxes
            )
            ax.plot([fr, fr], [ya, ya + dy], color=TEAL, lw=1.7, transform=ax.transAxes)

    gray = plt.get_cmap("gray").copy()
    gray.set_bad(GRAY)
    ax, bottom = axes(
        0.04,
        0.784,
        0.402,
        surface.shape,
        "Unrolled fibers   /   center of the CT stack",
    )
    lo, hi = np.nanpercentile(surface, [1, 99])
    ax.imshow(surface, cmap=gray, vmin=lo, vmax=hi, interpolation="antialiased")
    ticks(ax)
    scalebar(ax, 0.053, 0.074, 5 / (surface.shape[1] * um / 1000), "5 mm")
    label(
        0.04,
        bottom - 0.036,
        "Small ticks mark the median boundary between windings.",
        9,
    )
    props = (
        x - (section.shape[1] / 2),
        x + (section.shape[1] / 2),
        y + (section.shape[0] / 2),
        y - (section.shape[0] / 2),
    )
    lines, cls = intersection(mesh, owner, z)
    cls = [TEAL if c == SOURCE_TEAL else GOLD for c in cls]
    ref_lines, _ = intersection(ref.xyz[..., ::-1], ref.ok.astype("u1"), z)
    lo, hi = np.percentile(section, [1, 99])
    for i, (xs, capt) in enumerate(
        [
            (0.464, f"Joined surface   /   XY at z = {z:,}"),
            (0.722, "Published surface   /   same XY"),
        ]
    ):
        ax, y0 = axes(xs, 0.784, 0.238, section.shape, capt)
        ax.imshow(section, cmap="gray", extent=props, origin="upper", vmin=lo, vmax=hi)
        ax.set_xlim(*props[:2])
        ax.set_ylim(*props[2:])
        ax.add_collection(
            LineCollection(
                lines if i == 0 else ref_lines,
                colors=cls if i == 0 else PINK,
                linewidths=1.55,
            )
        )
        scalebar(ax, 0.065, 0.078, 1 / (section.shape[1] * um / 1000), "1 mm")
    for x0, t, c in [
        (0.464, left, TEAL),
        (0.574, right, GOLD),
        (0.722, "Reference contour", PINK),
    ]:
        fig.add_artist(
            Rectangle(
                (x0, y0 - 0.04),
                0.014,
                0.015,
                facecolor=c,
                edgecolor=DARK,
                linewidth=0.3,
                transform=fig.transFigure,
            )
        )
        label(x0 + 0.021, y0 - 0.041, t, 9, DARK, True)
    fig.add_artist(
        Line2D(
            [0.04, 0.96],
            [0.412, 0.412],
            color="#a9b6b8",
            lw=0.8,
            transform=fig.transFigure,
        )
    )
    stats = results["regions"]["within_2mm"]
    label(0.04, 0.372, "Ink scores on the common footprint", 12, DARK, True)
    label(
        0.96,
        0.372,
        f"Near the cut, {stats['ink_nodes']:,} of {stats['nodes']:,} nodes have comparable scores",
        10,
        SUB,
        False,
        ha="right",
    )
    for x0, name, cap in [
        (0.04, "reader-v3", "Published Reader v3"),
        (0.352, "paired", "Joined CT   /   Argus 3 + m6"),
        (0.664, "argus3-reversed", "Control   /   reversed Argus 3"),
    ]:
        ax, y0 = axes(x0, 0.303, 0.296, cut.shape, cap)
        p = np.where(footprint, maps[name], np.nan)[direction]
        ax.imshow(1 - p, cmap=gray, vmin=0, vmax=1, interpolation="nearest")
        ticks(ax)
        if name == "reader-v3":
            label(x0, y0 - 0.031, "Reference values at projected positions", 9)
        else:
            label(
                x0,
                y0 - 0.031,
                f"Near-cut correlation with Reader v3    {stats['reader-v3_vs_' + name]:.3f}",
                9,
            )
    label(
        0.04,
        0.025,
        "Gray masks unsupported samples. Comparisons use points within five CT voxels with aligned normals. Near the cut means within 2 mm.",
        9,
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=135, facecolor=PAPER, metadata={"Software": "Winding Join"})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("references", type=Path)
    p.add_argument("output", type=Path)
    o = p.parse_args()
    panel(o.folder, o.references, o.output)
