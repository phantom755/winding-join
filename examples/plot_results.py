"""Show the distribution over winding pairs including unfavorable results."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from summarize import CODES, ROOT, table, totals

INK = "#152f3b"
NOTE = "#425d67"
PAPER = "#fafbf8"
PALETTE = ["#983d29", "#88631b", "#00746a"]


def plot(root, dest):
    stats = totals(root)
    allpairs = stats["overall"]
    fig = plt.figure(figsize=(13, 7.65), facecolor=PAPER)

    def text(x, y, s, sz=10, clr=NOTE, bold=False, **kwargs):
        fig.text(
            x,
            y,
            s,
            fontsize=sz,
            color=clr,
            weight="bold" if bold else "normal",
            **kwargs,
        )

    text(0.055, 0.923, "How far apart are two copies of the same point?", 20, INK, True)
    text(
        0.055,
        0.875,
        "Each observation is the median placement error of one winding pair. Local and global fits use the same withheld bands.",
        10.5,
    )
    fig.add_artist(
        Line2D(
            [0.055, 0.954],
            [0.845, 0.845],
            lw=0.75,
            color="#a9b6b8",
            transform=fig.transFigure,
        )
    )
    for i, code in enumerate(CODES):
        summary = stats["scrolls"][code]
        rows = [
            r for r in table(root / code / "placements.csv") if r["eligible"] == "True"
        ]
        x0 = 0.067 + i * 0.306
        text(x0, 0.786, f"PHerc. {int(code)}", 13, INK, True)
        text(x0, 0.747, f"{len(rows)} of {summary['available']} pairs tested", 10)
        ax = fig.add_axes([x0, 0.388, 0.255, 0.30], facecolor=PAPER)
        for j, k in enumerate(["layout_50", "best_global_50", "affine_50"]):
            a = np.sort(np.array([float(r[k]) for r in rows]))
            x = np.r_[0.005, a, 120]
            t = np.r_[0, np.arange(1, len(a) + 1) / len(a), 1]
            ax.step(
                x,
                t,
                where="post",
                color=PALETTE[j],
                lw=[1.8, 1.6, 2.5][j],
                ls=["-", "--", "-"][j],
            )
        ax.axvline(1, ls=":", lw=1, color="#788b8d", zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(0.01, 100)
        ax.set_ylim(-0.012, 1.025)
        ax.set_xticks([0.01, 0.1, 1, 10, 100], labels=["0.01", "0.1", "1", "10", "100"])
        ax.set_yticks(
            [0, 0.25, 0.5, 0.75, 1],
            labels=["0%", "25%", "50%", "75%", "100%"] if i == 0 else [""] * 5,
        )
        ax.yaxis.grid(True, color="#dde2de", zorder=0)
        ax.tick_params(
            axis="both", which="both", labelsize=8.7, colors=NOTE, length=0, pad=5
        )
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel(
            "Median error in mm  ·  log scale", size=9, color=NOTE, labelpad=7
        )
        for j, (k, name) in enumerate(
            [
                ("layout_50", "ScrollRead layout"),
                ("best_global_50", "Better global fit"),
                ("affine_50", "Local fit"),
            ]
        ):
            y = 0.275 - 0.042 * j
            fig.add_artist(
                Line2D(
                    [x0, x0 + 0.025],
                    [y + 0.007, y + 0.007],
                    ls="--" if j == 1 else "-",
                    color=PALETTE[j],
                    lw=2.2,
                    transform=fig.transFigure,
                )
            )
            text(x0 + 0.034, y, name, 9.6, PALETTE[j], j == 2)
            text(
                x0 + 0.254, y, f"{summary[k]:.3f} mm", 10, PALETTE[j], True, ha="right"
            )
    fig.add_artist(
        Line2D(
            [0.055, 0.954],
            [0.155, 0.155],
            lw=0.75,
            color="#a9b6b8",
            transform=fig.transFigure,
        )
    )
    text(
        0.055,
        0.105,
        f"Local placement reduced median error versus the full-sheet layout on {allpairs['wins_layout']} of {allpairs['tested']} eligible pairs.",
        12,
        INK,
        True,
    )
    text(
        0.055,
        0.059,
        "Curves show the share of pairs at or below each error. Labels give the median across pairs. Both inputs can follow the same incorrect layer.",
        9.5,
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=130, metadata={"Software": "Winding Join"})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    plot(args.root, args.output)
