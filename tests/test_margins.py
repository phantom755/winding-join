"""The exposed triangle is bounded by real measurements, including in the four possible orientations."""

import json

import numpy as np
import pytest
import tifffile

from windingjoin import margins


def fixture():
    y, x = np.indices((6, 7))
    p = np.stack([20 + x * 4, 30 + y * 4, 80 + y * 0.5], -1)
    v = np.ones(y.shape, bool)
    v[2, 3] = False
    p[~v] = np.nan
    return p, v


def test_four_orientations():
    p, v = fixture()
    z = margins.triangles(p, v, 4.0)
    assert z["considered"] == 4
    assert sorted(z["missing"]) == list(range(4))
    assert np.all(v[tuple(z["vertices"].transpose(2, 0, 1))])
    assert np.allclose(z["area_vox2"], np.hypot(16, 2) / 2)
    blocks = list(margins.samples(z, batch=3))
    assert len(blocks) == 2
    pos, xyz, n = (np.concatenate(values) for values in zip(*blocks))
    assert pos.shape == (4, 171, 2)
    assert np.allclose(pos * 20, np.rint(pos * 20))
    assert np.unique(np.rint(pos.reshape(-1, 2) * 20), axis=0).shape[0] == 4 * 171
    assert np.all(np.linalg.norm(pos - [2, 3], ord=1, axis=2) > 1.0)
    assert np.allclose(xyz[..., 0], 20 + pos[..., 1] * 4)
    assert np.allclose(xyz[..., 1], 30 + pos[..., 0] * 4)
    assert np.allclose(xyz[..., 2], 80 + pos[..., 0] * 0.5)
    assert np.allclose(n, np.array([0.0, 2.0, -16.0]) / np.hypot(2, 16))
    assert np.isnan(p[~v]).all()


def test_invalid_or_unusable():
    p, v = fixture()
    n = margins.directions(p, v)
    assert not len(margins.triangles(p, v, 4, -n)["rc"])
    assert not len(margins.triangles(p * 2, v, 4)["rc"])
    assert not len(margins.triangles(p, np.zeros_like(v), 4)["rc"])
    with pytest.raises(ValueError):
        margins.triangles(p, v, 0)
    with pytest.raises(ValueError):
        margins.triangles(p, np.ones_like(v), 4)
    with pytest.raises(ValueError):
        margins.triangles(p, v, 4, n[:, :-1])
    with pytest.raises(ValueError):
        next(margins.samples({}, steps=2))
    with pytest.raises(ValueError):
        next(margins.samples({}, batch=0))


def test_cli(tmp_path):
    p, _ = fixture()
    for axis, k in enumerate("xyz"):
        tifffile.imwrite(tmp_path / f"{k}.tif", p[..., axis].astype("f"))
    (tmp_path / "meta.json").write_text(json.dumps({"scale": [0.25, 0.25]}))
    out = tmp_path / "points.npz"
    argv = [str(tmp_path), str(out), "--voxel-um", "9.6"]
    margins.main(argv)
    with np.load(out, allow_pickle=False) as cells:
        assert cells["area_mm2"].shape == (4,)
        assert np.allclose(cells["area_mm2"], cells["area_vox2"] * 0.0096**2)
    with pytest.raises(FileExistsError):
        margins.main(argv)
