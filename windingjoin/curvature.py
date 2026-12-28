"""Regularized displacement over a narrow overlap of two chart edges."""

import numpy as np
from numba import njit
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d

from . import patch as api

# The overlap endpoints should differ by less than a tenth of one mesh step
# along either local normal. A good match in the plane alone is insufficient.
LIMIT = 0.10


@njit(cache=True)
def solve(A, B, k):
    # A = X' W X + penalty, diagonal-positive for all nonempty fits.
    for a in range(k):
        v = A[a, a]
        if v <= 1e-14 or not np.isfinite(v):
            return False
        for b in range(a + 1, k):
            A[a, b] /= v
        B[a, 0] /= v
        B[a, 1] /= v
        for j in range(a + 1, k):
            h = A[j, a]
            for b in range(a + 1, k):
                A[j, b] -= h * A[a, b]
            B[j, 0] -= h * B[a, 0]
            B[j, 1] -= h * B[a, 1]
    for a in range(k - 1, -1, -1):
        for j in range(a + 1, k):
            B[a, 0] -= A[a, j] * B[j, 0]
            B[a, 1] -= A[a, j] * B[j, 1]
        if not np.isfinite(B[a, 0] + B[a, 1]):
            return False
    return True


@njit(cache=True)
def fit_one(tab, y, x, mm, opt):
    kind, ys, xs, reg, niter, pref, mode, curve = opt
    b = np.zeros((6, 2))
    k = 3 if kind == 1 else 5 if kind == 2 else 6
    row = np.empty((len(tab), 6))
    w0 = np.empty(len(tab))
    w = np.empty(len(tab))
    d = np.empty((len(tab), 2))
    dist = np.empty(len(tab))
    n = 0
    lo = 0
    hi = 0
    weight_lower = 0.0
    weight_upper = 0.0
    scale = mm / 4.0
    for a in range(len(tab)):
        v = tab[a]
        dy = (v[0] - y) * scale
        dx = (v[1] - x) * scale
        # Limit the radius to a local strip.
        ds = (dy * 4.0 / ys) ** 2
        if xs:
            ds += (dx * 4.0 / xs) ** 2
        if ds > 62.0:
            continue
        level = np.exp(-0.5 * ds) * v[4]
        if mode:
            level *= v[5]
        if dy < 0.0:
            weight_lower += level
            lo += 1
        else:
            weight_upper += level
            hi += 1
        row[n, 0] = 1.0
        row[n, 1] = dy
        row[n, 2] = dx
        if kind == 2:
            row[n, 3] = dy * dy - dx * dx
            row[n, 4] = 2.0 * dy * dx
        if kind == 3:
            row[n, 3] = dy * dy
            row[n, 4] = dy * dx
            row[n, 5] = dx * dx
        d[n, 0] = v[2]
        d[n, 1] = v[3]
        w0[n] = level
        n += 1
    if lo < 9 or hi < 9 or min(weight_lower, weight_upper) < 1.0e-11:
        return b, False
    if pref:
        # Temper domination by the physically closer flank.
        t = np.sqrt(weight_lower / weight_upper)
        for i in range(n):
            if row[i, 1] > 0:
                w0[i] *= t
    w[:n] = w0[:n]
    for q in range(int(niter)):
        A = np.zeros((k, k))
        b[:, :] = 0.0
        g = 0.0
        for i in range(n):
            g += w[i]
            for a in range(k):
                wa = w[i] * row[i, a]
                b[a, 0] += wa * d[i, 0]
                b[a, 1] += wa * d[i, 1]
                for j in range(a, k):
                    A[a, j] += wa * row[i, j]
        for j in range(k):
            for a in range(j):
                A[j, a] = A[a, j]
            if j > 0:
                A[j, j] += g * ((reg * scale) ** 2 if j < 3 else curve * curve)
        if not solve(A, b, k):
            return b, False
        if q == int(niter) - 1:
            break
        for i in range(n):
            u = -d[i, 0]
            v = -d[i, 1]
            for a in range(k):
                u += row[i, a] * b[a, 0]
                v += row[i, a] * b[a, 1]
            dist[i] = np.sqrt(u * u + v * v)
        cutoff = max(0.4, 1.35 * np.median(dist[:n]))
        for i in range(n):
            w[i] = w0[i] * min(1.0, cutoff / max(0.001, dist[i]))
    return b, True


@njit(cache=True)
def field(b, dy, dx, scale, kind):
    out = np.zeros(2)
    s = np.empty((2, 2))
    for i in range(2):
        c = b[0, i]
        u = b[1, i]
        v = b[2, i]
        h = b[3, i]
        f = b[4, i] if kind != 2 else 2 * b[4, i]
        t = b[5, i] if kind != 2 else -h
        out[i] = c + (u + h * dy + f * dx) * dy + (v + t * dx) * dx
        s[0, i] = (u + 2 * h * dy + f * dx) * scale
        s[1, i] = (v + 2 * t * dx + f * dy) * scale
    s[0, 0] += 1.0
    s[1, 1] += 1.0
    det = s[0, 0] * s[1, 1] - s[1, 0] * s[0, 1]
    tr = s[0, 0] + s[1, 1]
    t2 = s[0, 0] ** 2 + s[1, 1] ** 2 + s[0, 1] ** 2 + s[1, 0] ** 2
    diff = np.sqrt(max(t2 * t2 - 4.0 * det * det, 0.0))
    # Same singular-value, orientation and trace checks as Winding Join.
    safe = det > 0.57 and tr > 1.4 and t2 + diff < 4.5 and t2 - diff > 2.0 * 0.67**2
    return out[0], out[1], safe


@njit(cache=True)
def knot_fit(tab, mm, yy, R, shift):
    size = len(yy)
    tilt = np.zeros((size, 2))
    delta = np.zeros((size, 2))
    axis = np.zeros(size)
    valid = np.zeros(size, np.bool_)
    sd = mm / 4.0
    row = tab[:, 0].copy()
    fixed = np.array([3.0, 1.75, 0.0, 1.0, 4.0, 0.0, 0.0, 0.18])
    for i in range(size):
        y = yy[i]
        lo = np.searchsorted(row, y - 13.0 / mm, side="left")
        hi = np.searchsorted(row, y + 13.0 / mm, side="right")
        if hi - lo < 18:
            continue
        cloud = tab[lo:hi]
        a = np.searchsorted(row, y - 0.48 / mm, side="right")
        c = np.searchsorted(row, y + 0.48 / mm, side="left")
        if c == a:
            continue
        if (
            np.searchsorted(row, y, side="left") - lo < 9
            or hi - np.searchsorted(row, y, side="right") < 9
        ):
            continue
        distinct = 1
        for k in range(lo + 1, hi):
            if row[k] != row[k - 1]:
                distinct += 1
            if distinct >= 6:
                break
        if distinct < 6:
            continue
        x = np.median(tab[a:c, 1])
        center = np.median(cloud[:, 1])
        b, ok = fit_one(cloud, y, center, mm, fixed)
        if not ok:
            continue
        u, v, safe = field(b, 0.0, (x - center) * sd, sd, 3.0)
        if not safe:
            continue
        d, e, safe = field(b, 0.0, (x - center + 0.5) * sd, sd, 3.0)
        if not safe:
            continue
        f, g, safe = field(b, 0.0, (x - center - 0.5) * sd, sd, 3.0)
        if not safe:
            continue
        # Use only observed points with a physically acceptable estimated Jacobian.
        low = np.searchsorted(row, y - 1.3 / mm)
        high = np.searchsorted(row, y + 1.3 / mm, side="right")
        adj = np.empty((high - low, 2))
        n = 0
        for k in range(low, high):
            py, px = tab[k, 0], tab[k, 1]
            if ((py - y) ** 2 + (px - x) ** 2) * mm**2 >= 1.3**2:
                continue
            s, t, good = field(b, (py - y) * sd, (px - center) * sd, sd, 3.0)
            if not good:
                continue
            adj[n, 0] = tab[k, 2] - s
            adj[n, 1] = tab[k, 3] - t
            n += 1
        if n < 3:
            continue
        r1 = np.median(adj[:n, 0])
        r2 = np.median(adj[:n, 1])
        if np.hypot(r1, r2) * mm > 0.55:
            continue
        dy = y + u + r1 - y * R[0, 0] - x * R[1, 0] - shift[0]
        dx = x + v + r2 - y * R[0, 1] - x * R[1, 1] - shift[1]
        if np.hypot(dy, dx) * mm > 2.75:
            continue
        valid[i] = True
        axis[i] = x
        delta[i, 0] = dy
        delta[i, 1] = dx
        tilt[i, 0] = d - f - R[1, 0]
        tilt[i, 1] = 1.0 + e - g - R[1, 1]
    return valid, axis, delta, tilt


def fast(a, origin, rc, mm):
    y0, x0 = origin
    close = abs(a[:, 2] - y0) * mm <= 7.5
    if close.sum() < 25:
        raise api.JoinRejected("Too few anchors in this reading window")
    u, v = api.pairs(a[close])
    try:
        rot, off = api.robust_rigid(v, u)
    except ValueError as ex:
        raise api.JoinRejected(str(ex)) from ex
    if rot.real < 0.8:
        raise api.JoinRejected("Inconsistent orientations")
    R = np.array([[rot.real, -rot.imag], [rot.imag, rot.real]])
    shift = np.array([off.imag, off.real])
    ref = rc @ R + shift
    back = a[:, [2, 3, 0, 1]]
    resid = back[:, :2] @ R + shift - back[:, 2:]
    valid = (np.linalg.norm(resid, axis=1) * mm < 3.0) & (
        abs(back[:, 1] - x0) * mm < 16.0
    )
    back = back[valid].astype(float)
    if len(back) < 24:
        raise api.JoinRejected("Inconsistent anchor positions")
    back = back[np.argsort(back[:, 0], kind="stable")]
    _, n, c = np.unique(back[:, 0], return_inverse=True, return_counts=True)
    table = np.column_stack(
        [
            back[:, :2],
            back[:, 2:] - back[:, :2],
            1.0 / np.sqrt(c[n]),
            np.ones(len(back)),
        ]
    )
    yy = rc[:, 0, 0]
    active, axis, corr, tilt = knot_fit(table, mm, yy, R, shift)
    ix = np.flatnonzero(active)
    if len(ix) < 5:
        raise api.JoinRejected("No stable overlap in this frame")

    def smooth(x, sigma):
        return gaussian_filter1d(
            np.interp(yy, yy[ix], x[ix]), sigma / mm, mode="nearest"
        )

    axis = smooth(axis, 0.45)
    adj = np.stack([smooth(x, 0.155) for x in corr.T], axis=1)
    distance = rc[..., 1] - axis[:, None]
    out = ref + adj[:, None, :] * np.exp(-((distance * mm / 9.0) ** 2))[..., None]
    change = np.stack([smooth(x, 0.47) for x in tilt.T], axis=1)
    out += (
        change[:, None, :]
        * (distance * np.exp(-((distance * mm / 2.5) ** 2)))[..., None]
    )
    sup = distance_transform_edt(~active) * mm <= 0.5
    return out, axis, sup


def project(left, right, rc, mapped, axis, sup, radius, limit):
    # Compute a single update in the local tangent plane of the right surface.
    # No new crossing support is inferred in a missing row or between layers.
    mm = left.mm
    step = left.step
    y, x = rc.astype(int).transpose(2, 0, 1)
    ok = (y > 0) & (y + 1 < left.ok.shape[0]) & (x > 0) & (x + 1 < left.ok.shape[1])
    ok &= sup[:, None] & (abs(x - axis[:, None]) * mm < 4.5)
    iy, ix = np.nonzero(ok)
    fixed = np.stack([y[iy, ix], x[iy, ix]], 1)
    query = mapped[iy, ix]
    # Use the four original vertices of the cell at the mapped point.
    r, c = np.floor(query).astype(int).T
    good = (
        (r >= 0) & (r + 1 < right.ok.shape[0]) & (c >= 0) & (c + 1 < right.ok.shape[1])
    )
    if not good.any():
        return mapped
    iy, ix, r, c, fixed, query = [arr[good] for arr in (iy, ix, r, c, fixed, query)]
    a, b = fixed.T
    t = left.xyz[a, b]
    vertical = left.xyz[a + 1, b] - left.xyz[a - 1, b]
    horizontal = left.xyz[a, b + 1] - left.xyz[a, b - 1]
    P = right.xyz
    p00, p01, p10, p11 = P[r, c], P[r, c + 1], P[r + 1, c], P[r + 1, c + 1]
    v = (query[:, 0] - r)[:, None]
    u = (query[:, 1] - c)[:, None]
    D = (p10 - p00) * (1 - u) + (p11 - p01) * u
    U = (p01 - p00) * (1 - v) + (p11 - p10) * v
    source = (p00 * (1 - u) + p01 * u) * (1 - v) + (p10 * (1 - u) + p11 * u) * v

    def dot(a, b):
        return np.sum(a * b, axis=1)

    def unit(v):
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1.0e-9)

    N = unit(np.cross(U, D))
    F = unit(np.cross(horizontal, vertical))
    delta = t - source
    ok = (dot(N, F) > 0.91) & (np.linalg.norm(delta, axis=1) < 0.78 * step)
    ok &= (abs(dot(delta, N)) < 0.18 * step) & (abs(dot(delta, F)) < 0.20 * step)
    for d in [p10 - p00, p11 - p01, p01 - p00, p11 - p10]:
        w = dot(d, d) / step**2
        ok &= (w > 0.55**2) & (w < 1.55**2)
    p, q, d = dot(D, D), dot(U, U), dot(D, U)
    det = np.maximum(0.0001, p * q - d * d)
    Y = (dot(D, delta) * q - dot(U, delta) * d) / det
    X = (dot(U, delta) * p - dot(D, delta) * d) / det
    ok &= (det > 0.24 * step**4) & (np.hypot(X, Y) < limit)
    if not ok.any():
        return mapped
    packet = np.zeros((*rc.shape[:2], 3), "f")
    packet[iy[ok], ix[ok]] = np.column_stack([Y[ok], X[ok], np.ones(int(ok.sum()))])
    delta = gaussian_filter(packet, (radius / mm, radius / mm, 0), mode="constant")
    move = delta[..., :2] / np.maximum(delta[..., 2:], 0.5)
    # Limit extrapolation as support runs out. Coordinates only, never 3D or ink values.
    return mapped + move


def registration(left, right, a, origin, rc, mm):
    """Combine the smooth fit with one bounded update on measured tangents."""
    if a.ndim != 2 or a.shape[1] < 4 or not np.isfinite(a[:, :4]).all():
        raise ValueError("Invalid winding anchors")
    mapping, axis, valid = fast(a, origin, rc, mm)
    return project(left, right, rc, mapping, axis, valid, 0.08, 0.36), axis, valid


def stratify(left, right, axis, rc, step, supported):
    ok_l = np.isfinite(left).all(2)
    ok_r = np.isfinite(right).all(2)
    delta = right - left
    gap = np.linalg.norm(delta, axis=2) / step
    u = api.normal(left)
    v = api.normal(right)
    depth = np.maximum(abs((delta * u).sum(2)), abs((delta * v).sum(2))) / step
    same = (gap < 0.32) & (depth < LIMIT) & ((u * v).sum(2) > 0.91) & supported[:, None]
    margin = np.minimum(distance_transform_edt(ok_l), distance_transform_edt(ok_r))
    displacement = abs(rc[..., 1] - axis[:, None])
    cost = np.where(
        same,
        1.7 * gap + depth + 0.9 / np.maximum(margin, 0.25) + 0.018 * displacement,
        6.0 + 0.08 * displacement,
    )
    edge = np.maximum(cost[:, 1:], cost[:, :-1])
    h, w = edge.shape
    cols = np.arange(w)
    moves = np.arange(-4, 5)
    previous = edge[0]
    table = np.zeros((h, w), dtype=int)
    sources = np.clip(cols[None] + moves[:, None], 0, w - 1)
    for i in range(1, h):
        q = previous[sources] + 0.11 * abs(moves)[:, None]
        sel = np.argmin(q, axis=0)
        previous = edge[i] + q[sel, cols]
        table[i] = sources[sel, cols]
    path = np.empty(h, dtype=int)
    path[-1] = previous.argmin()
    for i in range(h - 1, 0, -1):
        path[i - 1] = table[i, path[i]]
    return path, same, gap, depth


def sweep(cost, source, moves):
    h, w = cost.shape
    cum = cost.copy()
    link = np.zeros((h, w), "i")
    cols = np.arange(w)
    for i in range(1, h):
        choice = cum[i - 1, source] + 0.11 * abs(moves)[:, None]
        best = np.argmin(choice, axis=0)
        link[i] = source[best, cols]
        cum[i] += choice[best, cols]
    return cum, link


def constrained(cost, allowed):
    # The optimal path through (x,y) is its best prefix joined to its best suffix.
    if not allowed.any():
        raise api.JoinRejected("No safe crossing at the target")
    h, w = cost.shape
    moves = np.arange(-4, 5)
    source = np.clip(np.arange(w)[None] + moves[:, None], 0, w - 1)
    prefix, left = sweep(cost, source, moves)
    suffix, right = sweep(cost[::-1], source, moves)
    table = np.where(allowed, prefix + suffix[::-1] - cost, np.inf)
    yy, xx = np.unravel_index(table.argmin(), table.shape)
    line = np.full(h, -1, "i")
    line[yy] = xx
    for j in range(yy - 1, -1, -1):
        line[j] = left[j + 1, line[j + 1]]
    for j in range(yy + 1, h):
        line[j] = right[h - j, line[j - 1]]
    if not (allowed[yy, xx] and (line >= 0).all() and (abs(np.diff(line)) <= 4).all()):
        raise api.JoinRejected(
            "The selected seam did not meet the target or movement bounds"
        )
    if not np.isclose(
        cost[np.arange(h), line].sum() + 0.11 * abs(np.diff(line)).sum(), table[yy, xx]
    ):
        raise api.JoinRejected("The selected seam cost could not be verified")
    return line


def costs(left, right, axis, rc, step, supported, goal, mm, radius):
    delta = right - left
    gap = np.linalg.norm(delta, axis=2) / step
    u = api.normal(left)
    v = api.normal(right)
    depth = np.maximum(abs((u * delta).sum(2)), abs((v * delta).sum(2))) / step
    same = (gap < 0.32) & (depth < LIMIT) & ((u * v).sum(2) > 0.91) & supported[:, None]
    margin = np.minimum(
        distance_transform_edt(np.isfinite(left).all(2)),
        distance_transform_edt(np.isfinite(right).all(2)),
    )
    away = abs(rc[..., 1] - axis[:, None])
    cost = np.where(
        same,
        1.7 * gap + depth + 0.9 / np.maximum(margin, 0.25) + 0.018 * away,
        6.0 + 0.08 * away,
    )
    edge = np.maximum(cost[:, 1:], cost[:, :-1])
    # The returned left node and its right partner must both be in the ball.
    keep = (np.linalg.norm(left[:, :-1] - goal, axis=-1) <= radius * step / mm) & (
        np.linalg.norm(right[:, 1:] - goal, axis=-1) <= radius * step / mm
    )
    allowed = keep & same[:, :-1] & same[:, 1:]
    path = constrained(edge, allowed)
    return path, same, gap, depth


def proximity(out, goal, mm, step):
    i, j = np.where((out.owner[:, :-1] == 1) & (out.owner[:, 1:] == 2))
    if not len(i):
        raise api.JoinRejected("No adjacent crossing endpoints survived")
    d = np.linalg.norm(out.xyz[i, j] - goal, axis=1) * mm / step
    e = np.linalg.norm(out.xyz[i, j + 1] - goal, axis=1) * mm / step
    both = np.maximum(d, e)
    k = both.argmin()
    return float(both[k]), [int(i[k]), int(j[k])]
