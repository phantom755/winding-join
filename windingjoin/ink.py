"""Compare two already registered ink fields. Suggestions never alter a mesh or an image.

Inputs are compact reader levels 1 through 16, with zero denoting unavailable
data. The geometric registration and the choice of sheet must come first.
"""

from dataclasses import asdict, dataclass

import numpy as np

# Four samples per surface node, in the reading direction.
Y, X = 150, 68
RATE = 4
RADIUS = 24
SHAPE = (2 * Y + 1, 2 * X + 1)
_RC = np.mgrid[-Y : Y + 1, -X : X + 1].astype(np.float32) / RATE
_I, _J = np.mgrid[-RADIUS : RADIUS + 1, -RADIUS : RADIUS + 1]
_DIST2 = _I**2 + _J**2


@dataclass(frozen=True)
class Peak:
    row: float
    column: float
    correlation: float
    coverage: float
    contrast: float
    prominence: float


@dataclass(frozen=True)
class Suggestion:
    """A target-map offset in display row/column, never a displacement in CT."""

    suggested: bool
    reason: str
    row_mm: float
    column_mm: float
    small: Peak | None
    wide: Peak | None

    def as_dict(self):
        return asdict(self)


def _vision():
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Install winding-join[ink] for the ink comparison") from exc
    return cv2


def _transform(jacobian):
    j = np.asarray(jacobian, dtype=np.float64)
    if j.shape != (2, 2) or not np.isfinite(j).all():
        raise ValueError("Supply a finite 2 by 2 display Jacobian")
    singular = np.linalg.svd(j, compute_uv=False)
    if np.linalg.det(j) < 0.56 or singular.max() > 2 or singular.min() < 0.5:
        raise ValueError("Reflected, degenerate or severely distorted registration")
    return j


def _check_tile(tile):
    if tile.shape != SHAPE or tile.dtype != np.uint8 or tile.max() > 16:
        raise ValueError(f"Expected a {SHAPE} uint8 ink tile with levels 0–16")


def window(image, nodes, pixels_per_node, center, jacobian=None, *, sense=(1, -1)):
    """Sample a native map onto a common display grid without filling holes.

    Center is a displayed row/column pair in nodes. Row vectors transform
    as delta_target = delta_source @ jacobian. Flip each axis at most once.
    This uses the quarter-pixel offset of the half-size reader maps.
    """
    cv = _vision()
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("Expected a single-channel uint8 score field")
    shape = np.asarray(nodes)
    if (
        shape.shape != (2,)
        or not np.issubdtype(shape.dtype, np.integer)
        or (shape < 2).any()
    ):
        raise ValueError("Provide the positive integer dimensions of the surface")
    if len(sense) != 2 or any(s not in (-1, 1) for s in sense):
        raise ValueError("Each axis must have sense +1 or -1")
    if not np.isfinite(pixels_per_node) or not 1 <= pixels_per_node <= 64:
        raise ValueError("Invalid pixels per node")
    p = np.asarray(center, dtype=np.float64)
    if p.shape != (2,) or not np.isfinite(p).all():
        raise ValueError("Expected a finite display position")
    if (p < 0).any() or (p > shape - 1).any():
        raise ValueError("Center lies outside the surface")
    r, c = _RC
    if jacobian is not None:
        j = _transform(jacobian).astype(np.float32)
        r, c = j[0, 0] * r + j[1, 0] * c, j[0, 1] * r + j[1, 1] * c
    y = float(p[0]) + r if sense[0] > 0 else int(shape[0]) - 1 - float(p[0]) - r
    x = float(p[1]) + c if sense[1] > 0 else int(shape[1]) - 1 - float(p[1]) - c
    y = y * pixels_per_node - 0.25
    x = x * pixels_per_node - 0.25
    y0, x0 = max(0, int(np.floor(y.min())) - 2), max(0, int(np.floor(x.min())) - 2)
    y1, x1 = int(np.ceil(y.max())) + 3, int(np.ceil(x.max())) + 3
    block = np.ascontiguousarray(image[y0:y1, x0:x1])
    if not block.size:
        return np.zeros(SHAPE, dtype=np.uint8)
    tile = cv.remap(
        block,
        (x - x0).astype("f"),
        (y - y0).astype("f"),
        cv.INTER_NEAREST,
        borderMode=cv.BORDER_CONSTANT,
        borderValue=0,
    )
    _check_tile(tile)
    return tile


def _details(tile):
    cv = _vision()
    _check_tile(tile)
    valid = (tile > 0).astype("f")
    raw = (tile.astype("f") - 5) * valid

    def smooth(sigma):
        den = cv.GaussianBlur(valid, (0, 0), sigma)
        return cv.GaussianBlur(raw, (0, 0), sigma) / np.maximum(den, 1e-5), den

    small, a = smooth(1.4)
    wide, b = smooth(8.0)
    return small - wide, ((a > 0.92) & (b > 0.8)).astype("f")


def _scores(a, b, am, bm):
    cv = _vision()

    def dot(v, u):
        return cv.matchTemplate(v, u, cv.TM_CCORR)

    count = dot(bm, am)
    den = np.maximum(count, 1)
    xs, ys = dot(bm, am * a), dot(bm * b, am)
    x2 = dot(bm, am * a * a) - xs * xs / den
    y2 = dot(bm * b * b, am) - ys * ys / den
    cov = dot(b * bm, a * am) - xs * ys / den
    norm = np.sqrt(np.maximum(0, x2) * np.maximum(0, y2))
    ncc = np.clip(cov / np.maximum(norm, 1e-4), -1, 1)
    spread = np.sqrt(np.maximum(0, np.minimum(x2, y2)) / den)
    good = (count >= 0.40 * a.size) & (spread >= 0.15)
    return np.where(good, ncc, -2), count / a.size, spread


def _peak(ref, other, h, w, pitch):
    def crop(a, pad):
        return a[Y - h - pad : Y + h + pad + 1, X - w - pad : X + w + pad + 1]

    a, am = ref
    b, bm = other
    scores, coverage, spread = _scores(
        crop(a, 0), crop(b, RADIUS), crop(am, 0), crop(bm, RADIUS)
    )
    utility = scores - 0.08 * np.clip(1 - coverage, 0, 1) - 1.50 * _DIST2 * pitch**2
    y, x = np.unravel_index(utility.argmax(), utility.shape)
    if min(x, y) < 1 or max(x, y) >= 2 * RADIUS or scores[y, x] < 0.10:
        return None

    def offset(l, c, r):
        return float(np.clip(0.5 * (r - l) / max(1e-6, 2 * c - l - r), -0.5, 0.5))

    dy = y - RADIUS + offset(utility[y - 1, x], utility[y, x], utility[y + 1, x])
    dx = x - RADIUS + offset(utility[y, x - 1], utility[y, x], utility[y, x + 1])
    far = (_I - dy) ** 2 + (_J - dx) ** 2 >= (0.32 / pitch) ** 2
    best = scores[y, x]
    if (scores[far] < -1).all():
        return None
    return Peak(
        float(dy / RATE),
        float(dx / RATE),
        float(best),
        float(coverage[y, x]),
        float(spread[y, x]),
        float(best - scores[far].max()),
    )


def suggest(source, target, node_mm, jacobian=((1, 0), (0, 1))):
    """Report an optional correction to a geometric estimate.

    Both tiles must already share sampling and orientation. Use window()
    to transform a native target map before calling this function. The same
    Jacobian then converts this candidate shift back to the target axes.
    """
    if not 0.10 <= node_mm <= 0.25:
        raise ValueError("The size of a grid step must be in the range 0.10–0.25 mm")
    j = _transform(jacobian)
    a, b = _details(source), _details(target)
    small = _peak(a, b, 28, 15, node_mm / RATE)
    wide = _peak(a, b, 64, 31, node_mm / RATE)

    def decline(reason):
        return Suggestion(False, reason, 0.0, 0.0, small, wide)

    if small is None or wide is None:
        return decline("No distinct interior peak at both scales")
    for p in (small, wide):
        if p.correlation < 0.5 or p.coverage < 0.5 or p.contrast < 0.25:
            return decline("Weak match, contrast or coverage")
        if p.prominence < 0.06:
            return decline("A competing peak is nearly as strong")
    delta = np.array([[p.row, p.column] for p in (small, wide)]) @ j * node_mm
    if np.linalg.norm(delta[0] - delta[1]) > 0.12:
        return decline("The two scales disagree")
    row, col = 0.65 * delta[0]
    if np.hypot(row, col) > 0.25:
        return decline("Suggested shift exceeds 0.25 mm")
    return Suggestion(True, "Review both maps", float(row), float(col), small, wide)


def main(argv=None):
    """Evaluate a pair of compact, co-oriented TIFF tiles."""
    import argparse
    import json
    from pathlib import Path

    import tifffile

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="Reference 301 by 137 compact score tile"
    )
    parser.add_argument(
        "target", type=Path, help="Target tile at the initial geometric estimate"
    )
    parser.add_argument(
        "--step-mm", type=float, required=True, help="Millimeters per surface node"
    )
    parser.add_argument(
        "--jacobian",
        type=float,
        nargs=4,
        default=[1, 0, 0, 1],
        help="Four row-major values of the source-to-target display Jacobian",
    )
    args = parser.parse_args(argv)

    def tile(path):
        with tifffile.TiffFile(path) as f:
            if (
                len(f.pages) != 1
                or f.pages[0].shape != SHAPE
                or f.pages[0].dtype != np.uint8
            ):
                raise ValueError(f"Expected a single {SHAPE} uint8 page in {path}")
            return f.pages[0].asarray()

    try:
        result = suggest(
            tile(args.source),
            tile(args.target),
            args.step_mm,
            np.array(args.jacobian).reshape(2, 2),
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result.as_dict(), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
