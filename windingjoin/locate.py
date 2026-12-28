"""Local registration from right to left, optionally with a separate ink comparison.

The surface builder fits the reverse direction along many rows. This small
interface also works when the operator has a single right-hand point.
"""

from dataclasses import asdict, dataclass

import numpy as np
from numba import njit

from .curvature import field, fit_one


@njit(cache=True)
def _predictions(train, source, center, column, step):
    options = np.array([3.0, 1.75, 0.0, 1.0, 4.0, 0.0, 0.0, 0.18])
    result = np.full((len(source), 2), np.nan)
    b, valid = fit_one(train, center, column, step, options)
    if valid:
        scale = step / 4
        for i in range(len(source)):
            dy = (source[i, 0] - center) * scale
            dx = (source[i, 1] - column) * scale
            u, v, good = field(b, dy, dx, scale, 3)
            if good:
                result[i, 0] = u
                result[i, 1] = v
    return result


def offsets(anchors, source, center, node_mm):
    """Estimate left minus right in display nodes at nearby (row, column) points.

    Pass only the anchors allowed for this fit. Rejected estimates are NaN.
    """
    q = np.ascontiguousarray(source, dtype=np.float64)
    a = np.asarray(anchors)
    if q.ndim != 2 or q.shape[1] != 2 or not np.isfinite(q).all():
        raise ValueError("Expected finite (n, 2) display positions")
    if a.ndim != 2 or a.shape[1] < 4 or not np.isfinite(a[:, :4]).all():
        raise ValueError("Expected paired surface positions")
    if not np.isfinite(node_mm) or node_mm <= 0 or not np.isfinite(center):
        raise ValueError("Invalid center or grid spacing")
    if np.any(abs(q[:, 0] - center) * node_mm > 4 + node_mm):
        raise ValueError("Use a local center within 4 mm of the requested rows")
    rows = a[np.abs(a[:, 0].astype(float) - center) <= 13 / node_mm].astype(float)
    y, j, counts = np.unique(rows[:, 0], return_inverse=True, return_counts=True)
    if len(rows) < 18 or len(y) < 6:
        return np.full(q.shape, np.nan)
    # Equalize sampling density along the overlap. This fit does not use ink.
    f = np.column_stack(
        [
            rows[:, :2],
            rows[:, 2:4] - rows[:, :2],
            1 / np.sqrt(counts[j]),
            np.ones(len(rows)),
        ]
    )
    return _predictions(f, q, float(center), np.median(rows[:, 1]), float(node_mm))


@dataclass(frozen=True)
class Estimate:
    """Coordinates of a query and a geometric prediction, in displayed grid nodes."""

    source: tuple[float, float]
    target: tuple[float, float]
    jacobian: tuple[tuple[float, float], tuple[float, float]]
    node_mm: float

    def as_dict(self):
        return asdict(self)

    def compare(self, right, left, *, sense=(1, -1)):
        """Review two compact maps without changing this estimate.

        Each input is (native uint8 array, mesh shape, pixels per node).
        The returned shift is in millimeters on the displayed left chart.
        """
        from . import ink

        ref = ink.window(*right, self.source, sense=sense)
        dest = ink.window(*left, self.target, self.jacobian, sense=sense)
        return ink.suggest(ref, dest, self.node_mm, self.jacobian)


def locate(anchors, source, node_mm, *, center=None):
    """Map a display point from right to left. Return None when unsupported."""
    p = np.asarray(source, dtype=float)
    if p.shape != (2,) or not np.isfinite(p).all():
        raise ValueError("Expected one display position")
    if center is None:
        center = float(p[0])
    probes = p + np.array([[0.0, 0.0], [0.125, 0.0], [0.0, 0.125]])
    delta = offsets(anchors, probes, center, node_mm)
    if not np.isfinite(delta).all():
        return None
    # A curved fit can stay numerically stable far from its training points.
    # Restrict the user-facing lookup to the local overlap, with support on
    # both sides in height. The benchmark separately scores all fixed queries.
    q = np.asarray(anchors, dtype=float)[:, :2] - p
    valid = (abs(q[:, 0]) * node_mm <= 13) & (abs(q[:, 1]) * node_mm <= 4)
    if not (np.any(valid & (q[:, 0] < 0)) and np.any(valid & (q[:, 0] > 0))):
        return None
    j = np.eye(2) + (delta[1:] - delta[0]) / 0.125
    if np.linalg.det(j) < 0.56:
        return None
    return Estimate(
        tuple(p.tolist()),
        tuple((p + delta[0]).tolist()),
        tuple(tuple(r) for r in j.tolist()),
        float(node_mm),
    )
