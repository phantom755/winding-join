"""Units, direction, guardrails and round trip through independent map windows."""

import json

import numpy as np
import pytest

pytest.importorskip("numba")
from windingjoin.locate import locate, offsets


def table():
    y, x = np.mgrid[8:135, 45:85:3]
    s = np.column_stack([y.ravel(), x.ravel()])
    return np.column_stack([s, s + [5, -8]]).astype("f")


def test_translation_and_row_vector_order():
    a = table()
    a.flags.writeable = False
    v = locate(a, [70, 62], 0.17)
    assert v is not None
    assert np.allclose(v.target, [75, 54])
    assert np.allclose(v.jacobian, np.eye(2), atol=1e-8)
    assert json.loads(json.dumps(v.as_dict(), allow_nan=False))["source"] == [70, 62]
    b = a.copy()
    b[:, 3] += 0.1 * (b[:, 0] - 70.0)
    z = locate(b, [70, 62], 0.17)
    assert z is not None
    assert np.allclose(z.jacobian, [[1, 0.1], [0, 1]], atol=0.003)
    assert np.allclose(np.array([10, 0]) @ z.jacobian, [10, 1], atol=0.03)


def test_refusals_and_bad_units():
    a = table()
    assert locate(a, [70, 180], 0.17) is None
    assert locate(a, [134, 62], 0.17) is None
    assert locate(a[:10], [9, 62], 0.17) is None
    assert np.isnan(offsets(np.empty((0, 4)), [[9, 62]], 9, 0.17)).all()
    with pytest.raises(ValueError):
        locate(a, [70, 62], -0.17)
    with pytest.raises(ValueError):
        locate(a, [np.nan, 62], 0.17)
    with pytest.raises(ValueError):
        offsets(a, [[100, 62]], 70, 0.17)
    with pytest.raises(ValueError):
        offsets(a[:, :3], [[70, 62]], 70, 0.17)
    flipped = a.copy()
    flipped[:, 3] = 116 - flipped[:, 1]
    assert locate(flipped, [70, 62], 0.17) is None


@pytest.mark.parametrize("direction", [-1, 1])
def test_local_compare_preserves_geometry(direction):
    cv = pytest.importorskip("cv2")
    v = locate(table(), [70, 62], 0.17)
    seed = np.random.default_rng(293).normal(size=(640, 576)).astype("f")
    source = cv.GaussianBlur(seed, (0, 0), 2.4)
    source = np.rint(8 + 2 * source / source.std()).clip(1, 16).astype("u1")
    # Move from right to left chart, with an extra known 3 and -4 quarter-steps.
    target = np.roll(source, (5 * 4 + 3, (-8 * 4 - 4) * direction), axis=(0, 1))
    before = v.as_dict()
    source.flags.writeable = target.flags.writeable = False
    detail = v.compare(
        (source, (160, 144), 4), (target, (160, 144), 4), sense=(1, direction)
    )
    assert detail.suggested
    observed = [detail.row_mm, detail.column_mm]
    assert np.allclose(observed, 0.65 * 0.17 / 4 * np.array([3, -4]), atol=0.012)
    assert v.as_dict() == before
