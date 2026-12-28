"""Public tifxyz export and readback. No interpolation across sources."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

from .geometry import compatible
from .patch import neighbors, switches


def native(g, rc):
    output = rc.copy()
    for i, s in enumerate(g.sense):
        if s < 0:
            output[..., i] = (g.ok.shape[i] - 1) - output[..., i]
    return output


def order(g):
    return (slice(None, None, g.sense[0]), slice(None, None, g.sense[1]))


def grid_hash(g):
    """Hash the interpreted geometry, including shape and invalid nodes."""
    h = hashlib.sha256()
    h.update(np.asarray(g.ok.shape, dtype="<u8").tobytes())
    h.update(np.ascontiguousarray(g.xyz, dtype="<f4"))
    return h.hexdigest()


def proposal(p, left, right):
    coords = np.where(
        (p.owner == 1)[..., None], native(left, p.left_rc), native(right, p.right_rc)
    )
    coords[p.owner == 0] = np.nan
    return coords


def contacts(owner):
    """Nodes on either end of an edge between the two input windings."""
    cut = np.zeros_like(owner, dtype=bool)
    for (a, b), cross in zip(neighbors(), switches(owner)):
        cut[a] |= cross
        cut[b] |= cross
    return cut


def seam_rows(left, right, owner, lhs, rhs):
    """Compute the displacement of the two independent source samples in CT voxels."""
    from scipy.ndimage import map_coordinates

    ij = np.column_stack(np.nonzero(contacts(owner)))
    if not len(ij) or lhs.shape != ij.shape or rhs.shape != ij.shape:
        raise ValueError("Wrong number of seam samples")
    for g, xy in [(left, lhs), (right, rhs)]:
        if not (np.isfinite(xy) & (xy >= 0) & (xy <= np.array(g.ok.shape) - 1)).all():
            raise ValueError("Seam coordinates outside the input grid")
    if not np.array_equal(lhs, lhs.round()):
        raise ValueError("The seam has an invalid left index")
    ref = left.xyz[order(left)][tuple(lhs.astype(int).T)]
    xyz = right.xyz[order(right)]
    measured = np.column_stack(
        [
            map_coordinates(
                xyz[..., i], rhs.T, order=1, prefilter=False, output=np.float64
            )
            for i in range(3)
        ]
    )
    delta = measured - ref
    gap = np.linalg.norm(delta, axis=1)
    if not np.isfinite(gap).all() or gap.max() > 0.32 * left.step + 0.003:
        raise ValueError("Inconsistent 3D samples at the seam")
    return np.column_stack([ij, owner[tuple(ij.T)], lhs, rhs, delta, gap])


SEAM_COLUMNS = (
    "row,column,owner,left_row,left_column,right_row,right_column,dx,dy,dz,gap_voxels"
)


def verify_seam(out, left, right, owner, coords):
    with (out / "seam.csv").open(encoding="ascii") as f:
        if f.readline().strip() != SEAM_COLUMNS:
            raise ValueError("Invalid seam table columns")
    table = np.loadtxt(out / "seam.csv", delimiter=",", skiprows=1, ndmin=2)
    if table.shape[1] != 11:
        raise ValueError("Invalid seam table")
    expected = seam_rows(left, right, owner, table[:, 3:5], table[:, 5:7])
    if not np.allclose(table, expected, rtol=0, atol=1e-6):
        raise ValueError("Seam values disagree with the original grids")
    selected = np.where(table[:, 2:3] == 1, table[:, 3:5], table[:, 5:7])
    if not np.allclose(selected, coords[contacts(owner)], atol=1e-8, rtol=0):
        raise ValueError("Seam does not match the output source map")
    return {
        "seam_nodes": len(table),
        "max_measured_gap_voxels": float(expected[:, -1].max()),
    }


def quality_planes(left, right, coords, owner):
    """Propagate reported values by nearest native node. No new certificates are inferred."""
    for name, missing in [("confidence", 0), ("certificate", 255)]:
        if any(
            g.folder is None or not (g.folder / (name + ".tif")).exists()
            for g in [left, right]
        ):
            continue
        out = np.full(owner.shape, missing, "u1")
        for k, g in enumerate([left, right], 1):
            raw = tifffile.imread(g.folder / (name + ".tif"))
            if raw.dtype != np.uint8 or raw.shape != g.ok.shape:
                raise ValueError(
                    "Expected Sheetwalk uint8 quality maps aligned to the native grid"
                )
            valid = owner == k
            rc = np.rint(coords[valid]).astype(int)
            out[valid] = raw[tuple(rc.T)]
        yield name, out


def write_surface(out, p, left, right, carry_quality=False):
    """Write to a new directory. Native axes and depth order are those of the left mesh."""
    out = Path(out)
    compatible(left, right)
    if out.exists() or out.is_symlink():
        raise FileExistsError("Refusing to overwrite an existing output")
    out.parent.mkdir(parents=True, exist_ok=True)
    parent = out.parent.resolve(strict=True)
    dest = parent / out.name
    with TemporaryDirectory(prefix=".winding-join-", dir=parent) as tmp:
        staged = Path(tmp) / dest.name
        if staged.resolve().parent != Path(tmp) or dest.parent != parent:
            raise ValueError("Invalid output path")
        staged.mkdir()
        audit = _write_and_verify(staged, p, left, right, carry_quality)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError("Output appeared during export")
        staged.rename(dest)
        return audit


def _write_and_verify(out, p, left, right, carry_quality):
    folder = out / "mesh"
    folder.mkdir()
    frame = order(left)
    xyz = np.where(np.isfinite(p.xyz), p.xyz, -1.0).astype("<f4")[frame]
    owner = p.owner[frame].copy()
    coords = proposal(p, left, right)[frame]
    cut = contacts(owner)
    rows = seam_rows(
        left,
        right,
        owner,
        native(left, p.left_rc[frame][cut]),
        native(right, p.right_rc[frame][cut]),
    )
    np.savetxt(
        out / "seam.csv",
        rows,
        delimiter=",",
        header=SEAM_COLUMNS,
        comments="",
        fmt=["%d"] * 3 + ["%.17g"] * 8,
    )
    for i, k in enumerate("xyz"):
        tifffile.imwrite(
            folder / (k + ".tif"),
            np.ascontiguousarray(xyz[..., i]),
            photometric="minisblack",
            metadata=None,
        )
    supported = xyz[owner > 0]
    meta = {
        "format": "tifxyz",
        "type": "seg",
        "scale": [1 / left.step, 1 / left.step],
        "uuid": out.name,
        "bbox": [supported.min(0).tolist(), supported.max(0).tolist()],
    }
    for key in ("volume_uuid", "scale_factor"):
        if getattr(left, key) is not None:
            meta[key] = getattr(left, key)
    stored = []
    if carry_quality:
        for name, values in quality_planes(left, right, coords, owner):
            tifffile.imwrite(
                out / ("source-" + name + ".tif"),
                values,
                photometric="minisblack",
                metadata=None,
            )
            stored.append(name)
    (folder / "meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf8"
    )
    tifffile.imwrite(out / "source.tif", owner, photometric="minisblack", metadata=None)
    np.savez_compressed(
        out / "source.npz", row=coords[..., 0], column=coords[..., 1], owner=owner
    )
    details = {
        **p.report,
        "seam_nodes": len(rows),
        "source_quality": stored,
        "left_sha256": grid_hash(left),
        "right_sha256": grid_hash(right),
        "left_order": list(left.sense),
        "right_order": list(right.sense),
        "coordinates": "Zero-based native source grid indices. Integer on left, bilinear on right.",
        "owner": "0 = missing, 1 = left, 2 = right. Mesh orientation is native to the left.",
    }
    (out / "report.json").write_text(
        json.dumps(details, indent=2) + "\n", encoding="utf8"
    )
    audit = check_surface(out, left, right)
    (out / "verification.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf8"
    )
    return audit


def verify_target(report, left, owner, xyz):
    """Recheck both endpoints in the native exported file without refitting."""
    keys = {"target_xyz", "crossing_edge", "radius_mm", "distance_mm"}
    if not keys.intersection(report):
        return {}
    if not keys.issubset(report) or report.get("method") != "quadratic":
        raise ValueError("Incomplete crossing target")
    point = np.asarray(report["target_xyz"], dtype=float)
    edge = np.asarray(report["crossing_edge"])
    radius = float(report["radius_mm"])
    if point.shape != (3,) or not np.isfinite(point).all() or not 0 < radius <= 1:
        raise ValueError("Invalid crossing target")
    if edge.shape != (2,) or edge.dtype.kind not in "iu":
        raise ValueError("Invalid crossing address")
    y, x = map(int, edge)
    entries = owner[order(left)]
    if not (
        0 <= y < entries.shape[0]
        and 0 <= x < entries.shape[1] - 1
        and entries[y, x] == 1
        and entries[y, x + 1] == 2
    ):
        raise ValueError("The specified edge does not cross between sources")
    pair = xyz[order(left)][y, x : x + 2].astype(float)
    distance = float(np.linalg.norm(pair - point, axis=1).max() * left.mm / left.step)
    if not distance <= radius or not np.isclose(
        distance, report["distance_mm"], atol=1.0e-6, rtol=0
    ):
        raise ValueError("The target distance was not reproduced")
    return {"verified_distance_mm": distance}


def check_surface(out, left, right):
    """Recompute every exported node from its original grid, using saved native indices only."""
    out = Path(out)
    compatible(left, right)
    folder = out / "mesh"
    xyz = np.stack([tifffile.imread(folder / (k + ".tif")) for k in "xyz"], -1)
    owner = tifffile.imread(out / "source.tif")
    if owner.ndim != 2 or xyz.shape != (*owner.shape, 3):
        raise ValueError("Grid dimensions changed")
    if (
        set(np.unique(owner)) - {0, 1, 2}
        or not (owner == 1).any()
        or not (owner == 2).any()
    ):
        raise ValueError("Missing or unknown source")
    if not np.all(xyz[owner == 0] == -1):
        raise ValueError("Missing position not masked")
    report = json.loads((out / "report.json").read_text())
    for g, name in [(left, "left"), (right, "right")]:
        if report[name] != g.name or tuple(report[name + "_order"]) != g.sense:
            raise ValueError("Input identity or order changed")
        if (
            report[name + "_sha256"] != grid_hash(g)
            or not np.isclose(g.mm, report["mm_per_node"])
            or not np.isclose(g.step, report["step_voxels"])
        ):
            raise ValueError("Geometry or scale differs from the original inputs")
    if list(owner.shape) != report["shape"] or xyz.shape != (*owner.shape, 3):
        raise ValueError("Grid dimensions changed")
    from scipy.ndimage import label

    if label(owner > 0)[1] != 1:
        raise ValueError("Exported surface is disconnected")
    for index, name in [(1, "left_nodes"), (2, "right_nodes")]:
        if int(np.count_nonzero(owner == index)) != report[name]:
            raise ValueError("Source node counts changed")
    if not np.isclose((owner > 0).mean(), report["support"]):
        raise ValueError("Reported support disagrees with the source map")
    meta = json.loads((folder / "meta.json").read_text())
    if meta.get("type") != "seg" or meta.get("format") != "tifxyz":
        raise ValueError("Invalid exported mesh type or format")
    for k in ("volume_uuid", "scale_factor"):
        if meta.get(k) != getattr(left, k):
            raise ValueError("Volume metadata differs from the source")
    if not np.allclose(meta["scale"], [1 / left.step] * 2):
        raise ValueError("Incorrect mesh spacing")
    bound = [xyz[owner > 0].min(0), xyz[owner > 0].max(0)]
    if not np.allclose(meta["bbox"], bound):
        raise ValueError("Incorrect mesh bounds")
    error = 0.0
    with np.load(out / "source.npz", allow_pickle=False) as rc:
        if not np.array_equal(rc["owner"], owner):
            raise ValueError("Mismatch between source maps")
        for k in ["row", "column"]:
            if not np.isnan(rc[k][owner == 0]).all():
                raise ValueError("Unexpected coordinate outside support")
        for i, g in enumerate([left, right], 1):
            grid = g.xyz[order(g)]
            valid = owner == i
            y = rc["row"][valid]
            x = rc["column"][valid]
            if not (
                (y >= 0)
                & (x >= 0)
                & (y <= grid.shape[0] - 1)
                & (x <= grid.shape[1] - 1)
            ).all():
                raise ValueError("Out-of-range source position")
            if i == 1 and not ((np.rint(y) == y) & (np.rint(x) == x)).all():
                raise ValueError("Left source was resampled")
            y0 = np.floor(y).astype(int)
            x0 = np.floor(x).astype(int)
            y1 = np.ceil(y).astype(int)
            x1 = np.ceil(x).astype(int)
            weights = [
                (1 - y + y0) * (1 - x + x0),
                (1 - y + y0) * (x - x0),
                (y - y0) * (1 - x + x0),
                (y - y0) * (x - x0),
            ]
            samples = [grid[y0, x0], grid[y0, x1], grid[y1, x0], grid[y1, x1]]
            recovered = sum(a[:, None] * b for a, b in zip(weights, samples))
            err = np.linalg.norm(recovered - xyz[valid], axis=1)
            if not np.isfinite(err).all() or err.max() > 0.003:
                raise ValueError("Mesh is inconsistent with its source coordinates")
            error = max(error, float(err.max()))
        coords = np.stack([rc["row"], rc["column"]], -1)
        seam = verify_seam(out, left, right, owner, coords)
        if (
            seam["seam_nodes"] != report["seam_nodes"]
            or abs(
                seam["max_measured_gap_voxels"] - report["max_chart_difference_voxels"]
            )
            > 0.003
        ):
            raise ValueError("Seam and report disagree")
        if report.get("source_quality"):
            found = []
            for name, expected in quality_planes(left, right, coords, owner):
                found.append(name)
                if not np.array_equal(
                    tifffile.imread(out / ("source-" + name + ".tif")), expected
                ):
                    raise ValueError("Source quality transfer differs")
            if found != report["source_quality"]:
                raise ValueError("Original quality maps are unavailable")
    lengths = []
    joined = []
    for (a, b), cross in zip(neighbors(), switches(owner)):
        keep = (owner[a] > 0) & (owner[b] > 0)
        length = np.linalg.norm(xyz[a] - xyz[b], axis=-1) / left.step
        lengths.extend(length[keep].tolist())
        joined.extend(length[cross].tolist())
    if not joined or min(lengths) < 0.5499 or max(lengths) > 1.5501:
        raise ValueError("Bad step in exported mesh")
    if len(joined) != report["seam_edges"]:
        raise ValueError("Edge count mismatch")
    return {
        **seam,
        **verify_target(report, left, owner, xyz),
        "verified_nodes": int((owner > 0).sum()),
        "maximum_transfer_error_voxels": error,
        "min_step_ratio": min(lengths),
        "max_step_ratio": max(lengths),
        "seam_steps": len(joined),
        "min_seam_step_ratio": min(joined),
        "max_seam_step_ratio": max(joined),
    }


def map_sample(values, rc, pixels_per_node, center=0.0, no_data=0):
    """Bilinear intensity lookup at a native source position. Return NaN where there is no measurement."""
    from scipy.ndimage import map_coordinates

    if values.ndim != 2 or pixels_per_node <= 0:
        raise ValueError("Expected a single plane and a positive pixel scale")
    coords = np.moveaxis(rc * pixels_per_node - center, -1, 0)
    # Coordinates may include NaNs for a missing part of a resampled local map.
    finite = np.isfinite(coords).all(axis=0)
    coords = np.where(finite[None], coords, -1.0)
    valid = np.isfinite(values)
    if no_data is not None:
        valid &= values != no_data
    ok = (
        map_coordinates(
            valid.astype("f"),
            coords,
            order=1,
            mode="constant",
            cval=0.0,
            prefilter=False,
        )
        > 0.999
    )
    out = map_coordinates(
        values,
        coords,
        order=1,
        mode="constant",
        cval=0.0,
        output=np.float32,
        prefilter=False,
    )
    out[~(ok & finite)] = np.nan
    return out


def transfer_map(out, p, left, right, left_map, right_map, scale, center=0, no_data=0):
    """Transfer unaltered scalar values from measured maps. No averaging across the join."""
    coords = proposal(p, left, right)
    result = np.full(p.owner.shape, np.nan, "f")
    for i, a in enumerate([left_map, right_map], 1):
        ix = p.owner == i
        result[ix] = map_sample(a, coords[ix], scale, center, no_data)
    if not np.isfinite(result).any():
        raise ValueError("Both input maps are missing here")
    val = np.ascontiguousarray(result[order(left)])
    tifffile.imwrite(
        Path(out) / "values.tif", val, photometric="minisblack", metadata=None
    )
    return result
