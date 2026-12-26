"""Read the trial tables, check denominators and report pair-weighted summaries."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

CODES = ["0211", "1447", "0139"]
ROOT = Path(__file__).resolve().parents[1] / "results"


def table(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def summary(path, exclude_development=False):
    def get(name):
        rows = table(path / (name + ".csv"))
        return [
            x for x in rows if not (exclude_development and x["development"] == "True")
        ]

    pairs = get("placements")
    eligible = [x for x in pairs if x["eligible"] == "True"]
    keys = {x["pair"] for x in eligible}
    if len(keys) != len(eligible) or len({x["pair"] for x in pairs}) != len(pairs):
        raise ValueError("Repeated pair")
    if not keys:
        raise ValueError("No eligible pair")

    def med(data, key):
        return median(float(x[key]) for x in data)

    def lower(data, x, y):
        return sum(float(r[x]) < float(r[y]) for r in data)

    def total(data, k):
        return sum(int(x[k]) for x in data)

    report = {
        "tested": len(eligible),
        "available": len(pairs),
        "anchors": total(eligible, "evaluated"),
        "fallback": total(eligible, "fallback"),
        "wins_layout": lower(eligible, "affine_50", "layout_50"),
        "wins_global": lower(eligible, "affine_50", "best_global_50"),
        "wins_local": lower(eligible, "affine_50", "local_rigid_50"),
    }
    for k in [
        "layout_50",
        "best_global_50",
        "local_rigid_50",
        "affine_50",
        "affine_90",
        "affine_over_1mm",
    ]:
        report[k] = med(eligible, k)
    if (path / "windows.csv").exists():
        windows = get("windows")
        if len(windows) != 3 * len(keys) or {
            (x["pair"], int(x["percentile"])) for x in windows
        } != {(k, p) for k in keys for p in (25, 50, 75)}:
            raise ValueError("Incomplete fixed-window table")
        accepted = [x for x in windows if x["status"] == "exported"]
        report["windows"] = {
            "requested": len(windows),
            "accepted": len(accepted),
            "pairs_supported": len({x["pair"] for x in accepted}),
            "nodes": total(accepted, "nodes"),
            "edges": total(accepted, "seam"),
        }
        if accepted:
            report["windows"].update(
                max_normal_mm=max(float(x["max_normal_gap_mm"]) for x in accepted),
                max_gap_mm=max(float(x["max_chart_gap_mm"]) for x in accepted),
                median_coverage=med(accepted, "covered"),
                median_fraction_crossing=med(accepted, "rows_crossing"),
            )
        comparable = [
            x for x in accepted if x["legacy_median_mm"] and x["stitched_median_mm"]
        ]
        if comparable:
            report["windows"]["in_sample"] = {
                "count": len(comparable),
                "layout_gap_mm": med(comparable, "legacy_median_mm"),
                "local_gap_mm": med(comparable, "stitched_median_mm"),
                "median_common_fraction": med(comparable, "legacy_fraction"),
            }
    if (path / "ink.csv").exists():
        trials = get("ink")
        if len(trials) != len(keys) or {x["pair"] for x in trials} != keys:
            raise ValueError("Incomplete map table")
        ink = [x for x in trials if x["eligible"] == "True"]
        cor = [x for x in ink if x.get("r_before") and x.get("r_after")]
        report["ink"] = {
            "tested": len(ink),
            "correlations": len(cor),
            "wins": lower(ink, "after", "before"),
            "all_sites": total(trials, "evaluated"),
            "earlier_sites": total(trials, "support0"),
            "local_sites": total(trials, "support1"),
            "common_sites": total(trials, "common"),
            "scored_sites": total(ink, "common"),
        }
        if ink:
            report["ink"].update(before=med(ink, "before"), after=med(ink, "after"))
        if cor:
            report["ink"].update(
                r_before=med(cor, "r_before"), r_after=med(cor, "r_after")
            )
    return report


def totals(root, exclude=False):
    result = {code: summary(root / code, exclude) for code in CODES}
    overall = {
        k: sum(q[k] for q in result.values())
        for k in [
            "available",
            "tested",
            "anchors",
            "fallback",
            "wins_layout",
            "wins_global",
            "wins_local",
        ]
    }
    for name, keys in [
        ("windows", ["requested", "accepted", "nodes", "edges", "pairs_supported"]),
        ("ink", ["tested", "wins", "all_sites", "common_sites", "scored_sites"]),
    ]:
        if all(name in q for q in result.values()):
            overall[name] = {k: sum(q[name][k] for q in result.values()) for k in keys}
    return {"scrolls": result, "overall": overall}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="Folder with 0211, 1447 and 0139 trial directories",
    )
    p.add_argument(
        "--exclude-development",
        action="store_true",
        help="Drop all PHerc. 211 pairs used for model selection",
    )
    args = p.parse_args()
    print(
        json.dumps(
            totals(args.root, args.exclude_development), indent=2, allow_nan=False
        )
    )
