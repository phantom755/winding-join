"""Construct a small joined tifxyz surface and its reversible source coordinates."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, label

from .geometry import Grid, compatible, local_affine, match, pairs, robust_rigid, sample


class JoinRejected(ValueError):
    """No safe shared region could be found at the requested row."""


@dataclass
class Patch:
    xyz: np.ndarray
    owner: np.ndarray
    left_rc: np.ndarray
    right_rc: np.ndarray
    seam: np.ndarray
    report: dict


def robust_center(a, row, mm):
    """Find an anchor close to the requested row without assuming complete rows."""
    near = np.abs(a[:, 0] - row) * mm
    if len(a) < 28 or near.min() > 0.65:
        raise JoinRejected("No shared surface within 0.65 mm of this row")
    chosen = near <= 0.85
    if chosen.sum() < 5:
        raise JoinRejected("Too little shared surface near the requested row")
    x = np.median(a[chosen, 1])
    q = np.array([row, x])
    index = np.argmin(np.sum((a[:, :2] - q) ** 2, axis=1))
    return a[index, :2].astype(float), a[index, 2:4].astype(float)


def normal(points):
    """Unit normals valid only where local derivatives exist."""
    y, x = np.gradient(points, axis=(0, 1))
    n = np.cross(x, y)
    return n / np.maximum(1e-7, np.linalg.norm(n, axis=-1, keepdims=True))


def registration(a, origin, rc, mm):
    """Map a patch in left nodes to right nodes. The fit is independent of the ink."""
    y0, x0 = origin
    close = abs(a[:, 2] - y0) * mm <= 7.5
    if close.sum() < 25:
        raise JoinRejected("Too few anchors in this reading window")
    u, v = pairs(a[close])
    try:
        r, t = robust_rigid(v, u)
    except ValueError as exc:
        raise JoinRejected(str(exc)) from exc
    if r.real < 0.80:
        raise JoinRejected("Inconsistent winding orientations")
    # Row vectors in (row,column) order. Multiplication by r rotates x+i*y.
    A = np.array([[r.real, -r.imag], [r.imag, r.real]])
    shift = np.array([t.imag, t.real])
    ref = rc @ A + shift
    # For the inverse warp refit the same displacement estimator with the frames exchanged.
    back = a[:, [2, 3, 0, 1]]
    dist = np.linalg.norm(back[:, :2] @ A + shift - back[:, 2:4], axis=1) * mm
    back = back[(dist < 3.0) & (np.abs(back[:, 1] - x0) * mm < 16)]
    if len(back) < 24:
        raise JoinRejected("Inconsistent anchor positions")
    yy = rc[:, 0, 0]
    w = len(yy)
    centers = np.full(w, np.nan)
    correction = np.full((w, 2), np.nan)
    knot = np.full(w, False)
    for i, y in enumerate(yy):
        nearby = np.abs(back[:, 0] - y) * mm < 0.48
        if not nearby.any():
            continue
        x = float(np.median(back[nearby, 1]))
        p = np.array([y, x])
        fit = local_affine(back, y, mm, sigma=2.8, ridge=2.0)
        if fit is None:
            continue
        B, q, _ = fit
        if np.linalg.det(B) < 0.57 or np.trace(B) < 1.4:
            continue
        # Use local position at the overlap only. The far side stays rigid.
        projected = p @ B + q
        rr = np.linalg.norm((back[:, :2] - p) * mm, axis=1)
        nn = rr < 1.3
        if nn.sum() < 3:
            continue
        # Recenter on the local measured correspondences. Do not interpolate missing CT.
        delta = back[nn, 2:4] - (back[nn, :2] @ B + q)
        residual = np.median(delta, axis=0)
        if np.linalg.norm(residual) * mm > 0.55:
            continue
        adjustment = projected + residual - (p @ A + shift)
        if np.linalg.norm(adjustment) * mm > 2.75:
            continue
        correction[i] = adjustment
        centers[i] = x
        knot[i] = True
    index = np.flatnonzero(knot)
    if len(index) < 5:
        raise JoinRejected("No stable overlap in this frame")

    def smooth(d, sigma):
        return gaussian_filter1d(
            np.interp(yy, yy[index], d[index]), sigma / mm, mode="nearest"
        )

    axis = smooth(centers, 0.45)
    adjust = np.stack([smooth(correction[:, k], 0.155) for k in range(2)], axis=1)
    influence = np.exp(-(((rc[..., 1] - axis[:, None]) * mm / 9.0) ** 2))
    right = ref + adjust[:, None, :] * influence[..., None]
    supported = distance_transform_edt(~knot) * mm <= 0.50
    return right, axis, supported


def crossing(left, right, axis, rc, step, supported):
    """Choose the overlap path by distance to holes and 3D agreement only."""
    ok_a = np.isfinite(left).all(-1)
    ok_b = np.isfinite(right).all(-1)
    delta = right - left
    gap = np.linalg.norm(delta, axis=-1) / step
    na = normal(left)
    nb = normal(right)

    def component(n):
        return np.abs(np.sum(delta * n, axis=-1)) / step

    depth = np.maximum(component(na), component(nb))
    angle = np.sum(na * nb, axis=-1)
    same = (gap < 0.32) & (depth < 0.14) & (angle > 0.91) & supported[:, None]
    interior = np.minimum(distance_transform_edt(ok_a), distance_transform_edt(ok_b))
    offset = abs(rc[..., 1] - axis[:, None])
    price = np.where(
        same,
        1.7 * gap + depth + 0.9 / np.maximum(interior, 0.25) + 0.018 * offset,
        6.0 + 0.08 * offset,
    )
    # A path crosses horizontal edges between columns j and j+1.
    price = np.maximum(price[:, :-1], price[:, 1:])
    h, w = price.shape
    prev = price[0]
    trace = np.zeros((h, w), "i")
    cols = np.arange(w)
    moves = np.arange(-4, 5)
    parents = np.clip(cols[None] + moves[:, None], 0, w - 1)
    for i in range(1, h):
        options = prev[parents] + 0.11 * np.abs(moves)[:, None]
        best = np.argmin(options, axis=0)
        trace[i] = parents[best, cols]
        prev = options[best, cols] + price[i]
    path = np.empty(h, "i")
    path[-1] = int(np.argmin(prev))
    for i in range(h - 1, 0, -1):
        path[i - 1] = trace[i, path[i]]
    return path, same, gap, depth


def neighbors():
    yield np.s_[:-1, :], np.s_[1:, :]
    yield np.s_[:, :-1], np.s_[:, 1:]


def switches(owner):
    return [
        ((owner[i] != owner[j]) & (owner[i] > 0) & (owner[j] > 0))
        for i, j in neighbors()
    ]


def keep_component(owner, center):
    """Restrict export to a connected piece that crosses the seam near the query."""
    components, n = label(owner > 0)
    if not n:
        raise JoinRejected("No usable papyrus in this window")
    rows, cols = np.where(switches(owner)[1])
    if not len(rows):
        raise JoinRejected("The edge has no supported crossings")
    near = np.argmin((rows - center[0]) ** 2 + (cols - center[1]) ** 2)
    key = components[rows[near], cols[near]]
    owner[components != key] = 0


def clean(left, right, owner, same, step):
    """Never keep an edge crossing the seam unless the two charts agree at both ends."""
    xyz = np.where((owner == 1)[..., None], left, right)
    bad = np.zeros(owner.shape, bool)
    for i, j in neighbors():
        edge = (owner[i] > 0) & (owner[j] > 0)
        cross = edge & (owner[i] != owner[j])
        unsafe = cross & ~(same[i] & same[j])
        ratio = np.linalg.norm(xyz[i] - xyz[j], axis=-1) / step
        bad_length = edge & ((ratio < 0.55) | (ratio > 1.55) | ~np.isfinite(ratio))
        bad[i] |= bad_length | (unsafe & (owner[i] == 2))
        bad[j] |= bad_length | (unsafe & (owner[j] == 2))
    # Reject folded cells, including regions away from the join.
    r = xyz[1:, :-1] - xyz[:-1, :-1]
    c = xyz[:-1, 1:] - xyz[:-1, :-1]
    h = np.cross(c, r)
    area = np.linalg.norm(h, axis=-1) / step**2
    other = np.cross(xyz[1:, 1:] - xyz[1:, :-1], xyz[1:, 1:] - xyz[:-1, 1:])
    obad = ((h * other).sum(-1) <= 0) | (area < 0.42) | (area > 1.8)
    full = (
        (owner[:-1, :-1] > 0)
        & (owner[1:, :-1] > 0)
        & (owner[:-1, 1:] > 0)
        & (owner[1:, 1:] > 0)
    )
    fold = full & obad
    for y in (0, 1):
        for x in (0, 1):
            bad[y : y + fold.shape[0], x : x + fold.shape[1]] |= fold
    owner[bad] = 0
    return int(bad.sum())


def join(
    left: Grid,
    right: Grid,
    row: float,
    width_mm=42.0,
    height_mm=18.0,
    anchors=None,
    *,
    method="classic",
    target_xyz=None,
    radius_mm=0.5,
):
    """Join a window at a row of the right winding in DISPLAY nodes. Coordinates in the result are also displayed."""
    compatible(left, right)
    if method not in ("classic", "quadratic"):
        raise ValueError("Unknown placement method")
    if method == "quadratic":
        try:
            from . import curvature
        except ImportError as exc:
            raise ValueError(
                "The optional quadratic method requires the 'fast' extra"
            ) from exc
    if not np.isfinite(radius_mm) or not 0 < radius_mm <= 1:
        raise ValueError("The target radius must be positive and at most 1 mm")
    if target_xyz is not None:
        if method != "quadratic":
            raise ValueError("Choose the quadratic method to select a crossing")
        target_xyz = np.asarray(target_xyz, dtype=float)
        if target_xyz.shape != (3,) or not np.isfinite(target_xyz).all():
            raise ValueError("Expected a finite target in CT x,y,z voxels")
    if not 0 <= row < right.ok.shape[0]:
        raise ValueError("Row outside the right winding")
    mm = left.mm
    if (
        not (5 <= width_mm <= 140 and 3 <= height_mm <= 65)
        or width_mm * height_mm / mm**2 > 1200000
    ):
        raise ValueError(
            "Use a local window of 5–140 by 3–65 mm and at most 1.2 million nodes"
        )
    a = match(left, right) if anchors is None else anchors
    requested, anchor = robust_center(a, row, mm)
    cy, cx = np.rint(anchor).astype(int)
    h, w = round(0.5 * height_mm / mm), round(0.5 * width_mm / mm)
    rc = np.stack(np.mgrid[cy - h : cy + h + 1, cx - w : cx + w + 1], -1).astype("d")
    if method == "classic":
        mapped, axis, supported = registration(a, anchor, rc, mm)
    else:
        mapped, axis, supported = curvature.registration(left, right, a, anchor, rc, mm)
    y, x = rc.astype("i").transpose(2, 0, 1)
    exist = (y >= 0) & (y < left.ok.shape[0]) & (x >= 0) & (x < left.ok.shape[1])
    ll = np.full((*y.shape, 3), np.nan, "f")
    ll[exist] = left.xyz[y[exist], x[exist]]
    rr = sample(right, mapped.reshape(-1, 2)).reshape(ll.shape).astype("f")
    # Reject warps reversing orientation or stretching too far.
    v, u = np.gradient(mapped, axis=(0, 1))
    det = v[..., 0] * u[..., 1] - v[..., 1] * u[..., 0]
    rr[(det < 0.63) | (det > 1.53) | (np.linalg.norm(v, axis=-1) > 1.55)] = np.nan
    crossing_args = ll, rr, axis, rc, left.step, supported
    if method == "classic":
        path, same, gap, depth = crossing(*crossing_args)
    elif target_xyz is None:
        path, same, gap, depth = curvature.stratify(*crossing_args)
    else:
        path, same, gap, depth = curvature.costs(
            *crossing_args, target_xyz, mm, radius_mm
        )
    owner = np.where(np.arange(y.shape[1])[None] <= path[:, None], 1, 2).astype("u1")
    owner[
        ((owner == 1) & ~np.isfinite(ll[..., 0]))
        | ((owner == 2) & ~np.isfinite(rr[..., 0]))
    ] = 0
    removed = clean(ll, rr, owner, same, left.step)
    keep_component(owner, (h, w))
    cross = switches(owner)
    touches = np.zeros_like(owner, bool)
    for (i, j), q in zip(neighbors(), cross):
        touches[i] |= q
        touches[j] |= q
    crossed = cross[1].any(1)
    if not np.any(crossed & (np.abs(np.arange(len(crossed)) - h) * mm <= 1.0)):
        raise JoinRejected("No safe seam within 1 mm of this row")
    if crossed.mean() < 0.25:
        raise JoinRejected("Fewer than 25% of rows have a safe seam")
    if min((owner == k).mean() for k in (1, 2)) < 0.10:
        raise JoinRejected("Insufficient connected surface on one side")
    xyz = np.where((owner == 1)[..., None], ll, rr)
    xyz[owner == 0] = np.nan
    if not same[touches].all():
        raise RuntimeError("Unexpected unsupported seam")
    report = {
        "left": left.name,
        "right": right.name,
        "requested_right_row": float(row),
        "left_center_rc": [int(cy), int(cx)],
        "right_anchor_rc": requested.tolist(),
        "shape": list(owner.shape),
        "mm_per_node": mm,
        "step_voxels": left.step,
        "matched_nodes": len(a),
        "geometry_rejected_nodes": removed,
        "support": float((owner > 0).mean()),
        "left_nodes": int((owner == 1).sum()),
        "right_nodes": int((owner == 2).sum()),
        "crossed_rows": int(crossed.sum()),
        "fraction_of_rows_crossing": float(crossed.mean()),
        "seam_edges": sum(int(s.sum()) for s in cross),
        "max_chart_difference_voxels": float(gap[touches].max() * left.step),
        "max_normal_difference_voxels": float(depth[touches].max() * left.step),
        "median_chart_difference_voxels": float(np.median(gap[touches]) * left.step),
    }
    result = Patch(xyz, owner, rc, mapped, path, report)
    if method == "quadratic":
        report.update(method=method, normal_limit_step=curvature.LIMIT)
    if target_xyz is not None:
        distance, edge = curvature.proximity(result, target_xyz, mm, left.step)
        if not np.isfinite(distance) or distance > radius_mm:
            raise JoinRejected("No targeted crossing survived the geometric checks")
        report.update(
            target_xyz=target_xyz.tolist(),
            radius_mm=float(radius_mm),
            distance_mm=distance,
            crossing_edge=edge,
        )
    return result
