"""Compare local joins to fixed public meshes and optional reader-v3 and reader-v4 predictions."""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from windingjoin.geometry import frame, grid, inside, sample
from windingjoin.io import map_sample
from windingjoin.patch import neighbors, switches

BUCKET = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
FILES = json.loads(Path(__file__).with_name("reference_files.json").read_text())


def data(name, cache, fetch, ink):
    folder = cache / name
    for local, (address, digest) in FILES[name].items():
        if not ink and not local.startswith("mesh/"):
            continue
        path = folder / local
        if not path.exists():
            if not fetch:
                raise FileNotFoundError(
                    f"Missing reference {path}. Supply --fetch to download."
                )
            path.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(BUCKET + address, timeout=60) as f:
                raw = f.read(64 * 2**20)
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError("Downloaded reference differs from the pinned data")
            with path.open("xb") as out:
                out.write(raw)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Reference checksum mismatch")
    return folder


def project(mesh, ref):
    """Lookup by 3D proximity. Ink plays no role in this calculation."""
    nodes = inside(ref, np.column_stack(np.where(ref.ok)))
    xyz, dy, dx, normal, valid = frame(ref, nodes)
    nodes, xyz, dy, dx, normal = [a[valid] for a in (nodes, xyz, dy, dx, normal)]
    if len(nodes) == 0:
        raise ValueError("No usable reference mesh nodes")
    query = inside(mesh, np.column_stack(np.where(mesh.ok)))
    point, _, _, n, ok = frame(mesh, query)
    query, point, n = [v[ok] for v in (query, point, n)]
    tree = cKDTree(xyz)
    d, nn = tree.query(point, k=6, distance_upper_bound=ref.step, workers=1)
    ii, jj = np.nonzero(np.isfinite(d))
    j = nn[ii, jj]
    D = dy[j]
    U = dx[j]
    shift = point[ii] - xyz[j]

    def dot(x, y):
        return np.einsum("ij,ij->i", x, y)

    a, b, c = dot(D, D), dot(U, U), dot(U, D)
    det = a * b - c * c
    yo = (dot(shift, D) * b - dot(shift, U) * c) / det
    xo = (dot(shift, U) * a - dot(shift, D) * c) / det
    usable = (abs(yo) <= 0.9) & (abs(xo) <= 0.9)
    where = nodes[j] + np.column_stack([yo, xo])
    delta = sample(ref, where) - point[ii]
    distance = np.linalg.norm(delta, axis=1)
    usable &= np.isfinite(distance)
    cosine = abs(dot(n[ii], normal[j]))
    candidates = np.flatnonzero(usable)
    best = candidates[np.argsort(distance[candidates], kind="stable")]
    unique = np.unique(ii[best], return_index=True)[1]
    picked = best[unique]
    rc = tuple(query[ii[picked]].T)
    pos = np.full((*mesh.ok.shape, 2), np.nan)
    gap = np.full(mesh.ok.shape, np.nan)
    orient = gap.copy()
    pos[rc] = where[picked]
    gap[rc] = distance[picked]
    orient[rc] = cosine[picked]
    return pos, gap, orient


def regions(owner, mm):
    edge = np.zeros_like(owner, bool)
    for (i, j), flag in zip(neighbors(), switches(owner)):
        edge[i] |= flag
        edge[j] |= flag
    return {
        "all": owner > 0,
        "cut_nodes": edge,
        "within_2mm": (distance_transform_edt(~edge) * mm <= 2.0) & (owner > 0),
        "left": owner == 1,
        "right": owner == 2,
    }


def geometry_stats(mask, close, gap):
    before = mask & np.isfinite(gap)
    z = {
        "nodes": int(mask.sum()),
        "projected": int(before.sum()),
        "close": int((close & mask).sum()),
    }
    if before.any():
        z["median_voxels"] = float(np.median(gap[before]))
        z["p90_voxels"] = float(np.percentile(gap[before], 90))
    return z


def predictions(folder, ref_path, ref, pos):
    from scipy.special import expit, logit

    result = {}
    for name in ["reader-v3", "reader-v4"]:
        v = tifffile.imread(ref_path / (name + ".tif"))
        if not np.allclose(v.shape, np.array(ref.ok.shape) * ref.step):
            raise ValueError("Reference map has unexpected spacing")
        result[name] = map_sample(v, pos, ref.step) / 255.0
    query = np.stack(np.indices(pos.shape[:2]), -1).astype(float)
    for name in ["argus3", "m6", "argus3-reversed"]:
        file = folder / "ink" / (name + ".tif")
        info = json.loads(file.with_suffix(".json").read_text())
        if hashlib.sha256(file.read_bytes()).hexdigest() != info["sha256"]:
            raise ValueError("Changed local prediction")
        result[name] = map_sample(
            tifffile.imread(file), query, info["pixels_per_node"], no_data=None
        )

    def lp(a):
        return logit(np.clip(a, 0.001, 0.999))

    result["paired"] = expit(0.5 * (lp(result["argus3"]) + lp(result["m6"])))
    return result


def ink_scores(maps, mask):
    joint = mask & np.isfinite(np.stack(list(maps.values()))).all(0)
    result = {"ink_nodes": int(joint.sum())}
    if joint.sum() >= 25:
        for key in ["reader-v3", "reader-v4"]:
            for k in ["argus3", "paired", "argus3-reversed"]:
                x, y = maps[key][joint], maps[k][joint]
                if min(x.std(), y.std()) > 1.0e-6:
                    result[key + "_vs_" + k] = float(np.corrcoef(x, y)[0, 1])
    return result


def compare(folder, cache, fetch=False, ink=False):
    meta = json.loads((folder / "ct/result.json").read_text())
    code = meta["source"].split("PHerc")[1][:4]
    name = next(x for x in FILES if x.startswith(code + "-"))
    path = data(name, cache, fetch, ink)
    mesh = grid(folder / "mesh", meta["voxel_um"], columns=1)
    ref = grid(path / "mesh", meta["voxel_um"], columns=1)
    owner = tifffile.imread(folder / "source.tif")
    if not np.array_equal(mesh.ok, owner > 0):
        raise ValueError("Inconsistent source mask")
    pos, gap, orient = project(mesh, ref)
    close = (gap < 5.0) & (orient >= 0.90)
    areas = regions(owner, mesh.mm)
    result = {"reference": name, "voxel_um": meta["voxel_um"], "regions": {}}
    maps = predictions(folder, path, ref, pos) if ink else {}
    for key, area in areas.items():
        stats = geometry_stats(area, close, gap)
        if ink:
            stats.update(ink_scores(maps, area & close))
        result["regions"][key] = stats
    return result, ref, close, maps


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("cache", type=Path, help="Parent directory for reference data")
    p.add_argument(
        "--fetch", action="store_true", help="Fetch missing public reference files"
    )
    p.add_argument(
        "--ink", action="store_true", help="Compare the three locally rendered ink maps"
    )
    p.add_argument(
        "--save",
        type=Path,
        help="New JSON file to save, otherwise print to the console",
    )
    args = p.parse_args()
    values, _, _, _ = compare(args.folder, args.cache, args.fetch, args.ink)
    report = json.dumps(values, indent=2, allow_nan=False)
    if args.save:
        with args.save.open("x", encoding="utf8") as f:
            f.write(report + "\n")
    else:
        print(report)
