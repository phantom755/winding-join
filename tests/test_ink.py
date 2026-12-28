"""Optional guidance must never replace the original geometry or invent data."""

import json

import numpy as np
import pytest
import tifffile

from windingjoin import ink

cv = pytest.importorskip("cv2")


def tile():
    rng = np.random.default_rng(21)
    a = cv.GaussianBlur(rng.normal(size=ink.SHAPE).astype("f"), (0, 0), 2.4)
    return np.rint(8 + 2 * a / a.std()).clip(3, 15).astype("u1")


def test_shift_in_target_units_and_inputs_unchanged():
    a = tile()
    b = np.roll(a, (3, -4), axis=(0, 1))
    a.flags.writeable = b.flags.writeable = False
    j = np.array([[0.95, 0.03], [-0.08, 1.05]])
    result = ink.suggest(a, b, 0.17, j)
    assert result.suggested
    expected = np.array([3, -4]) @ j * (0.17 * 0.65 / 4)
    np.testing.assert_allclose([result.row_mm, result.column_mm], expected, atol=0.008)
    assert np.hypot(result.row_mm, result.column_mm) <= 0.25
    assert result.small.correlation > 0.99 and result.wide.correlation > 0.99


@pytest.mark.parametrize("value", [0, 1, 5, 16])
def test_constant_and_absent_maps(value):
    a = tile()
    b = np.full_like(a, value)
    for p, q in [(a, b), (b, a), (b, b)]:
        out = ink.suggest(p, q, 0.17)
        assert not out.suggested and (out.row_mm, out.column_mm) == (0.0, 0.0)


def test_large_move_and_repeated_pattern():
    a = tile()
    assert not ink.suggest(a, np.roll(a, (10, -10), (0, 1)), 0.17).suggested
    b = np.tile(np.tile(np.arange(1, 11), 14)[:137], (301, 1)).astype("u1")
    assert not ink.suggest(b, b, 0.17).suggested


def test_window_order_and_boundary():
    q = np.arange(200 * 200, dtype="i").reshape(200, 200) % 16 + 1
    q = q.astype("u1")
    u = ink.window(q, (50, 50), 4, [18, 9])
    v = ink.window(q, (50, 50), 4, [18, 9], sense=(1, 1))
    assert u.shape == ink.SHAPE
    assert u[ink.Y, ink.X] == q[72, 160] and u[ink.Y + 1, ink.X + 1] == q[73, 159]
    assert v[ink.Y, ink.X] == q[72, 36]
    assert not u[0].any() and not u[:, 0].any()
    assert np.array_equal(u, ink.window(q, (50, 50), 4, [18, 9], np.eye(2)))


def test_wrong_units_orientation_and_levels():
    a = tile()
    for j in [np.array([[1, 0], [0, -1]]), np.zeros((2, 2)), [np.nan, np.nan]]:
        with pytest.raises(ValueError):
            ink.suggest(a, a, 0.17, j)
    for size in [0, -1, 18, np.nan]:
        with pytest.raises(ValueError):
            ink.suggest(a, a, size)
    for invalid in [a[1:], a.astype("f"), a + 20]:
        with pytest.raises(ValueError):
            ink.suggest(a, invalid, 0.17)
    with pytest.raises(ValueError):
        ink.window(a, (20, 20), 3, [-1, 2])


def test_cli(tmp_path, capsys):
    a = tile()
    paths = [tmp_path / name for name in ("a.tif", "b.tif")]
    for p, arr in zip(paths, (a, np.roll(a, (3, -3), (0, 1)))):
        tifffile.imwrite(p, arr)
    ink.main([str(p) for p in paths] + ["--step-mm", "0.17"])
    result = json.loads(capsys.readouterr().out)
    assert result["suggested"] and result["row_mm"] > 0 > result["column_mm"]
    assert set(tmp_path.iterdir()) == set(paths)
