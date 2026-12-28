"""Recompute pair-level placement and acceptance figures using only the Python standard library."""

import argparse
import csv
from pathlib import Path
from statistics import median


def summarize(rows):
    valid = [t for t in rows if t["eligible"] == "True"]
    if not valid:
        raise ValueError("No eligible pairs")
    if len({(t["scroll"], t["pair"]) for t in rows}) != len(rows):
        raise ValueError("Duplicate scroll and pair")
    x = [float(t["classic_50"]) for t in valid]
    y = [float(t["quadratic_50"]) for t in valid]
    flags = []
    for row in valid:
        old, new = [row[m + "_accept"] for m in ("classic", "quadratic")]
        if len(old) != 3 or len(new) != 3 or set(old + new) - set("YN"):
            raise ValueError("Check the three paired export decisions")
        flags.extend(zip(old, new, strict=True))
    print(f"Eligible pairs {len(valid)} of {len(rows)}")
    print(f"Median of pair medians {median(x):.7f} -> {median(y):.7f} mm")
    if median(x):
        print(f"Reduction {100 * (1 - median(y) / median(x)):.2f}%")
    pairs = list(zip(x, y, strict=True))
    print(f"Improved {sum(b < a for a, b in pairs)}, worsened {sum(b > a for a, b in pairs)}")
    for key in ("evaluated", "fallback"):
        print(key, sum(int(t[key]) for t in valid))
    n = sum(a == "Y" for a, _ in flags)
    m = sum(b == "Y" for _, b in flags)
    print(f"Accepted {n} -> {m} of {len(flags)} requests")
    print(f"Gained {flags.count(('N', 'Y'))}, lost {flags.count(('Y', 'N'))}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", nargs="?", type=Path, default=Path(__file__).with_name("placement.csv"))
    args = p.parse_args()
    with args.csv.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for code in sorted({t["scroll"] for t in rows}):
        print("\nPHerc.", code)
        summarize([t for t in rows if t["scroll"] == code])
    print("\nAll pairs")
    summarize(rows)
    print("\nExcluding development")
    summarize([t for t in rows if t["development"] == "False"])


if __name__ == "__main__":
    main()
