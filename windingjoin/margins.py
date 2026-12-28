"""Sample inside triangles at a ragged tifxyz boundary without extending the sheet.

The inputs are measured XYZ positions in voxel units, an availability mask,
the pitch in voxels and optional vertex normals in row-cross-column order.
Outputs use native, zero-based chart indices. No file or mesh is filled.
"""

import argparse
from pathlib import Path

import numpy as np

from .geometry import grid


CORNERS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
KEEP = np.array([np.delete(np.arange(4), k) for k in range(4)])
PLANES = np.array(
    [np.linalg.inv(np.column_stack([np.ones(3), CORNERS[k]])) for k in KEEP]
)


def directions(xyz, valid):
    """Central differences where possible, otherwise a measured one-sided edge."""
    gradients = []
    for axis in (0, 1):
        delta = np.diff(xyz, axis=axis)
        left = [slice(None)] * 2
        right = left.copy()
        left[axis], right[axis] = slice(None, -1), slice(1, None)
        good = valid[tuple(left)] & valid[tuple(right)]
        diff = np.where(good[..., None], delta, 0.0)
        acc = np.zeros_like(xyz, dtype=float)
        for end in (left, right):
            acc[tuple(end)] += diff
        gradients.append(acc)
    return normalize(np.cross(*gradients))


def normalize(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def triangles(xyz, valid, pitch, normals=None):
    """Find three-corner cells, rejecting excessive stretch, folds and flipped faces.

    Returns arrays for a compact NPZ. A passing test supports interpolation only,
    not a connection to the correct layer. Check the underlying CT before use.
    """
    p = np.asarray(xyz, dtype=float)
    valid = np.asarray(valid)
    if (
        valid.ndim != 2
        or min(valid.shape) < 2
        or valid.dtype != np.bool_
        or p.shape != (*valid.shape, 3)
        or not np.isfinite(p[valid]).all()
    ):
        raise ValueError("Expected finite XYZ at every valid chart point and a boolean mask")
    if np.ndim(pitch) or not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("Expected positive finite mesh pitch in voxels")
    n = directions(p, valid) if normals is None else np.asarray(normals, dtype=float)
    if n.shape != p.shape:
        raise ValueError("Normal and position arrays must have identical shape")
    cell = np.lib.stride_tricks.sliding_window_view(valid, (2, 2))
    rows, cols = np.nonzero(cell.sum(axis=(-1, -2)) == 3)
    miss = np.argmin(cell[rows, cols].reshape(-1, 4), axis=1)
    rc = np.column_stack((rows, cols))
    indices = rc[:, None] + CORNERS[KEEP[miss]]
    points = p[indices[..., 0], indices[..., 1]].copy()
    dirs = n[indices[..., 0], indices[..., 1]].copy()
    if not np.isfinite(dirs).all():
        raise ValueError("Invalid normal at a retained vertex")
    dirs = normalize(dirs)
    slopes = (PLANES[miss] @ points)[:, 1:] / pitch
    a, b = slopes[:, 0], slopes[:, 1]
    face = np.cross(a, b)
    orient = np.einsum("ni,nji->nj", face, dirs)
    cosine = np.einsum("ni,nji->nj", normalize(face), dirs)
    stretches = np.linalg.svd(slopes, compute_uv=False)
    use = (
        (stretches[:, 0] <= 1.55)
        & (stretches[:, 1] >= 0.60)
        & (orient.min(axis=1) > 0.42)
        & (cosine.min(axis=1) >= 0.80)
    )
    return {
        "rc": rc[use],
        "missing": miss[use],
        "vertices": indices[use],
        "xyz": points[use],
        "normals": dirs[use],
        "area_vox2": np.linalg.norm(face[use], axis=1) * (pitch**2 / 2),
        "considered": np.array(len(rows)),
    }


def samples(cells, steps=20, batch=128):
    """Yield chart positions, XYZ and unit normals strictly inside the triangles.

    Output shape per array is (batch, interior samples, coordinates), in cell
    order. At 20 subdivisions, each retained cell has 171 interior samples.
    """
    if not isinstance(steps, int) or not 3 <= steps <= 128:
        raise ValueError("Choose an integer subdivision from 3 through 128")
    if not isinstance(batch, int) or batch < 1:
        raise ValueError("Choose a positive integer batch size")
    i, j = np.triu_indices(steps - 1, 1)
    w = np.stack((i + 1, j - i, steps - 1 - j), axis=-1) / steps
    for start in range(0, len(cells["rc"]), batch):
        part = slice(start, start + batch)
        yield (
            w @ cells["vertices"][part],
            w @ cells["xyz"][part],
            normalize(w @ cells["normals"][part]),
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="New NPZ file")
    parser.add_argument("--voxel-um", type=float, required=True)
    parser.add_argument("--normals", type=Path, help="Optional H by W by 3 NPY, row cross column")
    args = parser.parse_args(argv)
    source = grid(args.source, args.voxel_um, rows=1, columns=1)
    n = np.load(args.normals, allow_pickle=False) if args.normals else None
    cells = triangles(source.xyz, source.ok, source.step, n)
    area = cells["area_vox2"] * (args.voxel_um / 1000) ** 2
    with args.output.open("xb") as f:
        np.savez(f, **cells, area_mm2=area, voxel_um=args.voxel_um)
    print(f"Retained {len(area)} of {int(cells['considered'])} triangles, {area.sum():.6f} mm²")


if __name__ == "__main__":
    main()
