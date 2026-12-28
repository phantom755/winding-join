"""Build or check a local surface across two overlapping CT windings."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tifffile

from . import __version__
from .geometry import grid, match
from .io import check_surface, transfer_map, write_surface
from .patch import JoinRejected, join


def parser():
    root = argparse.ArgumentParser(prog="winding-join", description=__doc__)
    root.add_argument("--version", action="version", version=__version__)
    commands = root.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "left", type=Path, help="Left tifxyz directory in reading order"
    )
    common.add_argument(
        "right", type=Path, help="Right tifxyz directory in reading order"
    )
    common.add_argument(
        "--voxel-um",
        type=float,
        required=True,
        help="Isotropic CT voxel size in micrometres",
    )
    common.add_argument(
        "--native-columns",
        action="store_true",
        help="Keep native column order. Default flips both meshes horizontally.",
    )
    common.add_argument(
        "--reverse-rows",
        action="store_true",
        help="Flip source rows for matching. Row arguments still use the native right grid.",
    )
    size = argparse.ArgumentParser(add_help=False)
    size.add_argument(
        "--method",
        choices=("classic", "quadratic"),
        default="classic",
        help="Placement algorithm. Install the fast extra for quadratic.",
    )
    size.add_argument(
        "--width-mm", type=float, default=42.0, help="Requested width in mm (42)"
    )
    size.add_argument(
        "--height-mm", type=float, default=18.0, help="Requested height in mm (18)"
    )
    commands.add_parser(
        "inspect",
        parents=[common, size],
        help="Test three rows without writing any files",
    )
    make = commands.add_parser(
        "join", parents=[common, size], help="Make a local joined mesh"
    )
    make.add_argument(
        "--out", type=Path, required=True, help="New directory for the verified export"
    )
    make.add_argument(
        "--row",
        type=float,
        required=True,
        help="Zero-based row of the native right mesh",
    )
    make.add_argument(
        "--maps",
        type=Path,
        nargs=2,
        metavar=("LEFT_TIF", "RIGHT_TIF"),
        help="Native 2D TIFFs to sample on the mesh",
    )
    make.add_argument(
        "--pixels-per-node",
        type=float,
        help="Map samples per mesh interval on both axes",
    )
    make.add_argument(
        "--center",
        type=float,
        default=0.0,
        help="Offset of the first map sample in map pixels (0)",
    )
    make.add_argument(
        "--no-data", default="0", help="Missing map value (0), or 'none' to keep zeros"
    )
    make.add_argument(
        "--carry-quality",
        action="store_true",
        help="Include nearest-node Sheetwalk confidence and certificate values when present in both inputs",
    )
    check = commands.add_parser(
        "verify",
        parents=[common],
        help="Reconstruct each mesh node from saved source indices",
    )
    make.add_argument(
        "--target-xyz",
        nargs=3,
        type=float,
        metavar=("X", "Y", "Z"),
        help="Aim the crossing at a point in CT voxels with the quadratic method.",
    )
    make.add_argument(
        "--radius-mm",
        type=float,
        default=0.5,
        help="Maximum distance of both crossing endpoints from the target in mm (0.5).",
    )
    check.add_argument("--out", type=Path, required=True, help="Existing export")
    return root


def load_pair(args):
    if args.left.samefile(args.right):
        raise ValueError("Choose two different source surfaces")
    signs = (-1 if args.reverse_rows else 1, 1 if args.native_columns else -1)
    left, right = [
        grid(folder, args.voxel_um, *signs) for folder in (args.left, args.right)
    ]
    return left, right


def flip_row(right, row):
    return float(row if right.sense[0] == 1 else right.ok.shape[0] - 1 - row)


def inspect(left, right, width, height, method="classic"):
    anchors = match(left, right)
    rows = np.unique(anchors[:, 0])
    result = {"anchors": len(anchors), "distinct_right_rows": len(rows), "trials": []}
    if len(rows):
        selected = np.unique(np.quantile(rows, [0.25, 0.5, 0.75], method="nearest"))
        for row in sorted(selected, key=lambda r: flip_row(right, r)):
            trial = {"native_right_row": flip_row(right, row)}
            try:
                report = join(
                    left, right, float(row), width, height, anchors, method=method
                ).report
                trial.update(
                    accepted=True,
                    support=report["support"],
                    crossing_rows=report["crossed_rows"],
                )
            except JoinRejected as exc:
                trial.update(accepted=False, reason=str(exc))
            result["trials"].append(trial)
    return result


def run(args):
    if args.command == "join" and args.out.exists():
        raise FileExistsError("Refusing to overwrite an existing output")
    left, right = load_pair(args)
    if args.command == "verify":
        return check_surface(args.out, left, right)
    if args.command == "inspect":
        return inspect(left, right, args.width_mm, args.height_mm, args.method)
    if bool(args.maps) != (args.pixels_per_node is not None):
        raise ValueError("Supply --maps and --pixels-per-node together")
    maps = None
    if args.maps:
        if (
            not np.isfinite([args.pixels_per_node, args.center]).all()
            or args.pixels_per_node <= 0
        ):
            raise ValueError("Use a positive finite map scale and a finite offset")
        missing = None if args.no_data.lower() == "none" else float(args.no_data)
        maps = [tifffile.imread(p) for p in args.maps]
        if any(m.ndim != 2 for m in maps):
            raise ValueError("Expected two single-plane TIFFs")
    patch = join(
        left,
        right,
        flip_row(right, args.row),
        args.width_mm,
        args.height_mm,
        method=args.method,
        target_xyz=args.target_xyz,
        radius_mm=args.radius_mm,
    )
    patch.report["native_right_row"] = args.row
    audit = write_surface(args.out, patch, left, right, args.carry_quality)
    if args.carry_quality and not any(args.out.glob("source-*.tif")):
        print("No shared Sheetwalk quality channels were available.", file=sys.stderr)
    result = {"output": str(args.out), "support": patch.report["support"], **audit}
    if maps is not None:
        try:
            data = transfer_map(
                args.out,
                patch,
                left,
                right,
                *maps,
                args.pixels_per_node,
                args.center,
                missing,
            )
        except (ValueError, OSError) as exc:
            raise ValueError(f"Mesh verified. The optional map failed ({exc})") from exc
        result["mapped_nodes"] = int(np.isfinite(data).sum())
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = run(args)
    except JoinRejected as exc:
        print(f"Join declined. {exc}", file=sys.stderr)
        return 3
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        print(f"Cannot complete {args.command}. {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0
