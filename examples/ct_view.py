"""Show a local joined surface and its intersection with the original XY scan slice."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
from read_ct import read_mesh

TEAL = "#00d7c9"
GOLD = "#ffb32d"
DARK = "#122b39"
SUB = "#425c6a"


def intersection(mesh, source, z):
    lines = []
    values = []
    r, c = np.mgrid[: mesh.shape[0] - 1, : mesh.shape[1] - 1]
    for dy, dx in [([0, 1, 0], [0, 0, 1]), ([1, 0, 1], [1, 1, 0])]:
        iy = r[..., None] + dy
        ix = c[..., None] + dx
        tri = mesh[iy, ix]
        signs = tri[..., 0] > z
        hit = signs.any(-1) & (~signs).any(-1) & np.isfinite(tri).all((2, 3))
        for pts, own in zip(tri[hit], source[iy[hit], ix[hit]]):
            segment = []
            frac = []
            for p, q in ((0, 1), (1, 2), (2, 0)):
                if (pts[p, 0] > z) == (pts[q, 0] > z):
                    continue
                t = (z - pts[p, 0]) / (pts[q, 0] - pts[p, 0])
                segment.append(((1 - t) * pts[p] + t * pts[q])[[2, 1]])
                frac.append((1 - t) * own[p] + t * own[q])
            if len(segment) == 2:
                lines.append(segment)
                values.append(TEAL if np.mean(frac) <= 1.5 else GOLD)
    return lines, values


def scalebar(ax, x, y, length, label, color="white"):
    ax.plot(
        [x, x + length],
        [y, y],
        transform=ax.transAxes,
        solid_capstyle="butt",
        lw=4,
        c="#091620",
        clip_on=False,
    )
    ax.plot(
        [x, x + length],
        [y, y],
        transform=ax.transAxes,
        solid_capstyle="butt",
        lw=2,
        c=color,
        clip_on=False,
    )
    ax.text(
        x + length / 2,
        y + 0.023,
        label,
        ha="center",
        va="bottom",
        fontsize=8,
        weight="bold",
        color=color,
        bbox={"facecolor": "#091620", "edgecolor": "none", "alpha": 0.85, "pad": 1.5},
        transform=ax.transAxes,
    )


def plot(folder, filename):
    meta = json.loads((folder / "ct/result.json").read_text())
    pitch = meta["voxel_um"] / 1000.0
    z, y, x = meta["center_zyx"]
    info = json.loads((folder / "report.json").read_text())
    section = np.load(folder / "ct/section.npy", allow_pickle=False)
    stack = np.load(folder / "ct/volume.npy", mmap_mode="r", allow_pickle=False)
    ok = np.load(folder / "ct/valid.npy", allow_pickle=False)
    mesh, owner = read_mesh(folder)
    left, right = info["left"], info["right"]
    order = tuple(slice(None, None, i) for i in info["left_order"])
    surface = stack[meta["depths"].index(0)][order]
    s = np.where(ok[order], surface, np.nan)
    src = owner[order]
    lines, colors = intersection(mesh, owner, z)
    if not lines:
        raise ValueError("Surface misses the requested section")
    h, w = section.shape
    um = meta["voxel_um"]
    vx = (w - 1) // 2
    vy = (h - 1) // 2
    fig = plt.figure(figsize=(13.2, 7.25), facecolor="#fafaf8")
    fig.text(
        0.043,
        0.927,
        "PHerc. "
        + str(int(meta["source"].split("PHerc")[1][:4]))
        + "   /   Winding boundary",
        fontsize=19,
        weight="bold",
        color=DARK,
    )
    fig.text(
        0.043,
        0.879,
        "Left and right grid coordinates come from the same CT. The overlay is the exported mesh intersected with one XY slice.",
        fontsize=10,
        color=SUB,
    )
    width = 0.555
    start = 0.043
    bot = 0.336
    height = width * 13.2 / 7.25 * s.shape[0] / s.shape[1]
    ax = fig.add_axes([start, bot, width, height])
    fig.text(
        start,
        bot + height + 0.022,
        "Papyrus surface at the mesh center plane",
        weight="bold",
        size=11,
        color=DARK,
    )
    cmap = plt.get_cmap("gray").copy()
    cmap.set_bad("#abaea8")
    lo, hi = np.percentile(s[np.isfinite(s)], [1.0, 99.0])
    ax.imshow(s, cmap=cmap, vmin=lo, vmax=hi, interpolation="antialiased")
    ax.axis("off")
    cross = (src[:, 1:] != src[:, :-1]) & (src[:, 1:] * src[:, :-1] > 0)
    _jj, ii = np.where(cross)
    xt = float(np.median(ii + 0.5) * 18 / s.shape[1])
    for u in (0.0, 1.0):
        ax.plot(
            [xt, xt],
            [u, u + (0.022 if u == 0 else -0.022)],
            c="#f8ef84",
            lw=2.4,
            transform=ax.transAxes,
        )
    scalebar(ax, 0.041, 0.060, 5 / (s.shape[1] * pitch), "5 mm")
    side = 0.307
    right_x = 0.65
    rh = side * 13.2 / 7.25 * h / w
    fig.text(
        right_x,
        bot + height + 0.022,
        f"Scan cross-section at z = {z:,}",
        weight="bold",
        size=11,
        color=DARK,
    )
    ct = fig.add_axes([right_x, bot + height - rh, side, rh])
    lo, hi = np.percentile(section, [1, 99])
    ct.imshow(
        section,
        cmap="gray",
        vmin=lo,
        vmax=hi,
        extent=(x - vx - 0.5, x + vx + 0.5, y + vy + 0.5, y - vy - 0.5),
        origin="upper",
    )
    ct.add_collection(LineCollection(lines, colors=colors, linewidths=1.5))
    ct.set_xlim(x - vx - 0.5, x + vx + 0.5)
    ct.set_ylim(y + vy + 0.5, y - vy - 0.5)
    ct.axis("off")
    scalebar(ct, 0.05, 0.066, 1 / (w * pitch), "1 mm")
    for k, (caption, color) in enumerate([(left, TEAL), (right, GOLD)]):
        xx = 0.650 + k * 0.135
        fig.add_artist(
            Rectangle(
                (xx, bot - 0.048),
                0.017,
                0.019,
                facecolor=color,
                edgecolor=DARK,
                lw=0.35,
                transform=fig.transFigure,
            )
        )
        fig.text(
            xx + 0.024, bot - 0.048, caption, color=DARK, fontsize=10, weight="bold"
        )
    fig.text(
        start,
        bot - 0.049,
        "Small ticks mark the median join position. Gray gaps have no supported sample.",
        fontsize=9.25,
        color=SUB,
    )
    y0 = 0.167
    for i, (value, caption) in enumerate(
        [
            (f"{info['support']:.1%}", "Supported grid"),
            (f"{info['crossed_rows']} / {info['shape'][0]}", "Rows crossing the join"),
            (
                f"{info['max_normal_difference_voxels'] * um:.1f} µm",
                "Largest normal offset at the join",
            ),
            (f"{um:g} µm", "CT voxel size"),
        ]
    ):
        x0 = [0.043, 0.249, 0.485, 0.797][i]
        fig.text(x0, y0, value, color=DARK, fontsize=15.5, weight="bold")
        fig.text(x0, y0 - 0.04, caption, color=SUB, fontsize=9.2)
    fig.text(
        start,
        0.046,
        "Vesuvius Challenge CT scans of Herculaneum papyri  ·  Sheetwalk winding meshes  ·  CC BY-NC 4.0  ·  Intensities clipped at the 1st and 99th percentiles",
        fontsize=8,
        color=SUB,
    )
    fig.savefig(filename, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    v = p.parse_args()
    plot(v.folder, v.output)
