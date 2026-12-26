"""Find and fit winding overlaps using positions from the original CT volume."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile
from scipy.spatial import cKDTree


@dataclass
class Grid:
    name: str
    xyz: np.ndarray
    ok: np.ndarray
    step: float
    sense: tuple
    mm: float
    volume_uuid: str | None = None
    scale_factor: float | None = None
    folder: Path | None = None

    def edge(self, start, width=64):
        m = self.ok
        _h, w = m.shape
        edge = m.argmax(1) if start else w - 1 - m[:, ::-1].argmax(1)
        shape = (m.shape[0], 1)
        distance = (np.arange(w)[None] - edge.reshape(shape)) * (1 if start else -1)
        return np.column_stack(
            np.where(m & (distance >= 0) & (distance < width))
        ).astype("i")

    def height(self):
        # Median depth and mesh row for each supported row.
        rows = np.flatnonzero(self.ok.any(1))
        z = np.nanmedian(self.xyz[rows, :, 2], axis=1)
        return rows, z


def grid(folder, um, rows=1, columns=-1):
    path = Path(folder)
    meta = json.loads((path / "meta.json").read_text(encoding="utf8"))
    if rows not in [-1, 1] or columns not in [-1, 1] or not 0 < um < 100:
        raise ValueError("Invalid orientation or voxel size")
    scale = np.asarray(meta.get("scale", []), dtype=float)
    if (
        scale.shape != (2,)
        or not np.isfinite(scale).all()
        or not np.isclose(scale[0], scale[1])
        or min(scale) <= 0
    ):
        raise ValueError("Expected an isotropic positive surface scale")
    step = 1 / float(scale[0])
    arrays = [tifffile.imread(path / (q + ".tif")) for q in "xyz"]
    if any(
        q is None or q.ndim != 2 or min(q.shape) < 3 or q.shape != arrays[0].shape
        for q in arrays
    ):
        raise ValueError("Missing tifxyz coordinates")
    xyz = np.stack([v[::rows, ::columns] for v in arrays], -1).astype("f", copy=False)
    ok = np.isfinite(xyz).all(-1) & (xyz > 0).all(-1)
    xyz[~ok] = np.nan
    uuid = meta.get("volume_uuid")
    factor = meta.get("scale_factor")
    if uuid is not None and (not isinstance(uuid, str) or not uuid.strip()):
        raise ValueError("Invalid volume identifier")
    if factor is not None:
        factor = float(factor)
        if not 0 < factor < np.inf:
            raise ValueError("Invalid volume scale factor")
    return Grid(
        path.name, xyz, ok, step, (rows, columns), um * step * 0.001, uuid, factor, path
    )


def compatible(left, right):
    """Prevent mixed volumes when the source meshes identify their scans."""
    if not np.isclose(left.step, right.step) or not np.isclose(left.mm, right.mm):
        raise ValueError("Different sampling scales")
    if left.volume_uuid != right.volume_uuid or left.scale_factor != right.scale_factor:
        raise ValueError(
            "Use matching volume identifiers and scale factors on both sources"
        )
    if not 0 < left.mm <= 1.5:
        raise ValueError("Unsupported node spacing. Check voxel units and grid scale")
    if left is right or (
        left.ok.shape == right.ok.shape
        and np.array_equal(left.xyz, right.xyz, equal_nan=True)
    ):
        raise ValueError("The surfaces are identical")


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1.0e-8)


def length(a):
    return np.sqrt(np.sum(a * a, axis=1))


def frame(g, rc):
    y, x = rc.T
    p = g.xyz
    dy = (p[y + 1, x] - p[y - 1, x]) * 0.5
    dx = (p[y, x + 1] - p[y, x - 1]) * 0.5
    n = unit(np.cross(dx, dy))
    ok = length(n) > 0.9
    for v in (dy, dx):
        ok &= (length(v) > 0.55 * g.step) & (length(v) < 1.55 * g.step)
    ok &= np.abs((unit(dx) * unit(dy)).sum(1)) < 0.55
    return p[y, x], dy, dx, n, ok


def inside(g, a):
    return a[
        (a.min(1) >= 1) & (a[:, 0] < g.ok.shape[0] - 1) & (a[:, 1] < g.ok.shape[1] - 1)
    ]


def sample(g, rc):
    """Interpolate coordinates only inside intact small mesh cells."""
    y, x = rc.T
    r = np.floor(y).astype("i")
    c = np.floor(x).astype("i")
    valid = (r >= 0) & (c >= 0) & (r + 1 < g.ok.shape[0]) & (c + 1 < g.ok.shape[1])
    r = np.clip(r, 0, g.ok.shape[0] - 2)
    c = np.clip(c, 0, g.ok.shape[1] - 2)
    p = g.xyz
    v = (y - r)[:, None]
    u = (x - c)[:, None]
    a = p[r, c]
    b = p[r, c + 1]
    d = p[r + 1, c]
    e = p[r + 1, c + 1]
    ok = valid.copy()
    for s, t in [(a, b), (a, d), (d, e), (b, e)]:
        ok &= length(s - t) < 1.7 * g.step
    out = (a * (1 - u) + b * u) * (1 - v) + (d * (1 - u) + e * u) * v
    out[~ok] = np.nan
    return out


def match(left, right, width=64):
    """Return subgrid anchors [right y,x, left y,x, residual voxels, normal cosine]."""
    compatible(left, right)
    step = left.step
    a = inside(left, left.edge(False, width))
    b = inside(right, right.edge(True, width))
    e = np.empty((0, 6), "f")
    if not len(a) or not len(b):
        return e
    p, d, u, n, ia = frame(left, a)
    q, _, _, v, ib = frame(right, b)
    a, p, d, u, n = [val[ia] for val in (a, p, d, u, n)]
    b, q, v = [val[ib] for val in (b, q, v)]
    if len(p) < 4 or len(q) == 0:
        return e
    dist, j = cKDTree(p).query(q, k=3, distance_upper_bound=0.99 * step, workers=1)
    i, t = np.nonzero(np.isfinite(dist))
    j = j[i, t]
    dp = q[i] - p[j]
    normal = (v[i] * n[j]).sum(1)

    def dot(aa, bb):
        return (aa * bb).sum(1)

    D = d[j]
    U = u[j]
    m1, m2, m3 = dot(D, D), dot(U, U), dot(D, U)
    det = np.maximum(m1 * m2 - m3**2, 0.0001)
    y = (dot(dp, D) * m2 - dot(dp, U) * m3) / det
    x = (dot(dp, U) * m1 - dot(dp, D) * m3) / det
    fit = (abs(y) < 0.75) & (abs(x) < 0.75) & (normal > 0.91)
    pt = a[j[fit]] + np.column_stack([y[fit], x[fit]])
    ii = i[fit]
    normal = normal[fit]
    away = length(sample(left, pt) - q[ii])
    valid = np.isfinite(away) & (away < step * 0.12)
    if not valid.any():
        return e
    rows = np.flatnonzero(valid)
    rows = rows[np.argsort(away[rows], kind="stable")]
    first = np.unique(ii[rows], return_index=True)[1]
    keep = rows[first]
    return np.column_stack([b[ii[keep]], pt[keep], away[keep], normal[keep]]).astype(
        "f"
    )


def complex_points(rc):
    return rc[:, 1].astype("d") + 1j * rc[:, 0].astype("d")


def pairs(a):
    return complex_points(a[:, :2]), complex_points(a[:, 2:4])


def robust_rigid(src, dst, weights=None, rounds=4):
    """Unit-scale Procrustes with robust reweighting. src and dst are x+iy."""
    if len(src) < 5:
        raise ValueError("Too few points")
    w0 = np.ones(len(src)) if weights is None else weights
    w = w0
    for _ in range(rounds):
        w = w / max(1.0e-12, w.sum())
        c = (w * src).sum()
        d = (w * dst).sum()
        a = (w * np.conj(src - c) * (dst - d)).sum()
        if abs(a) < 1.0e-10:
            raise ValueError("Degenerate anchors")
        r = a / abs(a)
        t = d - r * c
        res = abs(dst - r * src - t)
        w = w0 * np.minimum(
            1.0, max(0.45, 1.6 * float(np.median(res))) / np.maximum(0.001, res)
        )
    return r, t


def med(z):
    return np.median(z.real) + 1j * np.median(z.imag)


def local_fit(data, center, mm, span=13.0, require_sides=True):
    dy = (data[:, 0].astype("d") - center) * mm
    ok = np.abs(dy) <= span
    if ok.sum() < 28:
        return
    dy = dy[ok]
    a = data[ok]
    if len(np.unique(a[:, 0])) < 10:
        return
    if require_sides and (np.sum(dy > 0) < 9 or np.sum(dy < 0) < 9):
        return
    src, dst = pairs(a)
    # Equalize rows so one wide overlap cannot pull a whole band to its position.
    _, group, count = np.unique(a[:, 0], return_inverse=True, return_counts=True)
    weights = np.exp(-0.5 * (dy / (span * 0.50)) ** 2) / np.sqrt(count[group])
    try:
        r, t = robust_rigid(src, dst, weights)
    except ValueError:
        return
    if r.real < 0.75:
        return
    return r, t


def blocked(data, mm):
    # Cross-fitting in four folds of 8 mm bands. Right-hand samples are the queries.
    width = round(8 / mm)
    band = (data[:, 0] // width).astype(int)
    out = np.full((len(data), 3), np.nan, "f")
    for fold in range(4):
        keep = band % 4 != fold
        fit = data[keep]
        if len(fit) < 80:
            continue
        a, b = pairs(fit)
        shift = med(b - a)
        try:
            r, t = robust_rigid(a, b)
        except ValueError:
            continue
        for k in np.unique(band[~keep]):
            use = band == k
            v = local_fit(fit, width * (k + 0.5) - 0.5, mm)
            if v is None:
                continue
            lr, lt = v
            x, y = pairs(data[use])
            out[use] = (
                np.column_stack(
                    [abs(x + shift - y), abs(x * r + t - y), abs(x * lr + lt - y)]
                )
                * mm
            )
    return out


def local_affine(data, y, mm, sigma=3.6, ridge=1.6, side=0):
    offset = (data[:, 0].astype("d") - y) * mm
    # At evaluation this never sees a point inside the withheld 8 mm strip.
    lim = max(12.0, sigma * 3.0)
    mask = np.abs(offset) < lim
    if side:
        mask &= offset * side > 0
    src = data[mask, :2].astype("d")
    dst = data[mask, 2:4].astype("d")
    if len(src) < 16 or len(np.unique(src[:, 0])) < 6:
        return
    dy = offset[mask]
    if not side and (np.sum(dy > 0) < 9 or np.sum(dy < 0) < 9):
        return
    _, index, num = np.unique(src[:, 0], return_inverse=True, return_counts=True)
    dist = abs(dy) if side == 0 else abs(dy) - min(abs(dy))
    w0 = np.exp(-0.5 * (dist / sigma) ** 2) / np.sqrt(num[index])
    w = w0
    target = dst - src
    for _ in range(4):
        w = w / max(w.sum(), 1e-14)
        ctr = w @ src
        avg = w @ target
        q = src - ctr
        # Ridge regularization corresponds to a zero-mean offset gradient prior.
        G = np.linalg.solve(
            q.T @ (w[:, None] * q) + np.eye(2) * ridge**2,
            q.T @ (w[:, None] * (target - avg)),
        )
        z = avg - ctr @ G
        residual = np.linalg.norm(target - (src @ G + z), axis=1)
        w = w0 * np.minimum(
            1.0,
            max(0.40, 1.35 * float(np.median(residual))) / np.maximum(0.001, residual),
        )
    return np.eye(2) + G, z, float(ctr[0])


def linear_field(data, y, mm, mode):
    if mode in ["near", "wide"]:
        return local_affine(data, y, mm, 2.8 if mode == "near" else 5.2, 2.0)
    if mode != "between":
        raise ValueError(mode)
    a = local_affine(data, y, mm, 2.2, 3.0, -1)
    b = local_affine(data, y, mm, 2.2, 3.0, 1)
    if a is None or b is None:
        return
    # Linear interpolation of the two predicted displacements at the centers of the flanks.
    A, u, r = a
    B, v, s = b
    alpha = np.clip((y - r) / (s - r), 0.0, 1.0)
    dx = (1 - alpha) * A[1] + alpha * B[1]
    ref = float(np.median(data[np.abs(data[:, 0] - y) < max(13 / mm, 4), 1]))
    low = np.array([r, ref]) @ A + u
    high = np.array([s, ref]) @ B + v
    dy = (high - low) / (s - r)
    C = np.stack([dy, dx])
    z = (1 - alpha) * low + alpha * high - np.array([y, ref]) @ C
    return C, z, y


def revised(data, mm, err, mode):
    val = err[:, -1].copy()
    fitok = np.zeros(len(data), bool)
    width = round(8 / mm)
    band = (data[:, 0] // width).astype(int)
    for fold in range(4):
        train = data[band % 4 != fold]
        for k in np.unique(band[(band % 4 == fold) & np.isfinite(val)]):
            use = band == k
            ctr = width * (k + 0.5) - 0.5
            fit = linear_field(train, ctr, mm, mode)
            if fit is None:
                continue
            A, t, _ = fit
            # Reject folds and extreme transformations, falling back to the original fit.
            singular = np.linalg.svd(A, compute_uv=False)
            if not (
                0.67 < singular.min()
                and singular.max() < 1.5
                and np.linalg.det(A) > 0.57
                and np.trace(A) > 1.4
            ):
                continue
            v = np.linalg.norm(data[use, :2] @ A + t - data[use, 2:4], axis=1)
            val[use] = v * mm
            fitok[use] = True
    assert np.array_equal(np.isfinite(err[:, -1]), np.isfinite(val))
    return val, fitok
