"""The accelerated path is optional. The classic tests still run without Numba."""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from windingjoin.cli import main
from windingjoin.geometry import grid
from windingjoin.io import check_surface, write_surface
from windingjoin.patch import JoinRejected, join

pytest.importorskip("numba")
from windingjoin.curvature import constrained

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from synthetic import UM, make_example


def check_pair(tmp_path, shift=0.0, rows=1):
    root = tmp_path / "charts"
    make_example(root, shift_z=shift)
    return tuple(grid(root / s, UM, rows, -1) for s in ["left", "right"])


def test_constrained_path():
    # Independently enumerate every path through a small synthetic cost field.
    rng = np.random.default_rng(5489)
    h, w = 4, 6
    options = np.array(list(itertools.product(range(w), repeat=h)))
    changes = abs(np.diff(options, axis=1))
    for _ in range(20):
        costs = rng.random((h, w))
        mask = rng.uniform(size=(h, w)) < 0.14
        mask[rng.integers(h), rng.integers(w)] = True
        path = constrained(costs, mask)
        ok = mask[np.arange(h), options].any(1) & (changes <= 4).all(1)
        best = np.min((costs[np.arange(h), options].sum(1) + 0.11 * changes.sum(1))[ok])
        got = costs[np.arange(h), path].sum() + 0.11 * abs(np.diff(path)).sum()
        assert np.isclose(best, got)
    with pytest.raises(JoinRejected):
        constrained(np.ones((4, 6)), np.zeros((4, 6), bool))


@pytest.mark.parametrize("rows", [-1, 1])
def test_export_and_target(rows, tmp_path):
    a, b = check_pair(tmp_path, rows=rows)
    plain = join(a, b, 62.0, 29.0, 13.0, method="quadratic")
    assert np.isnan(plain.xyz[plain.owner == 0]).all()
    assert plain.report["support"] > 0.97
    goal = b.xyz[62, 14]
    patch = join(
        a, b, 62.0, 29.0, 13.0, method="quadratic", target_xyz=goal, radius_mm=0.5
    )
    d = tmp_path / "out"
    q = write_surface(d, patch, a, b)
    assert q["maximum_transfer_error_voxels"] < 0.003
    assert q["verified_distance_mm"] <= 0.5
    assert check_surface(d, a, b) == q
    f = d / "report.json"
    base = json.loads(f.read_text())
    for key, bad in [
        ("radius_mm", 1.0e-10),
        ("distance_mm", 0.99),
        ("crossing_edge", [-2, 0]),
        ("target_xyz", [1.0, 2.0, 3.0]),
    ]:
        f.write_text(json.dumps({**base, key: bad}))
        with pytest.raises(ValueError):
            check_surface(d, a, b)
    f.write_text(json.dumps(base))
    assert check_surface(d, a, b) == q


def test_unsafe_and_unreachable(tmp_path):
    a, b = check_pair(tmp_path, shift=9.0)
    with pytest.raises(JoinRejected):
        join(a, b, 62.0, method="quadratic")
    with pytest.raises(ValueError):
        join(a, b, 62.0, method="foobar")
    with pytest.raises(ValueError):
        join(a, b, 62.0, target_xyz=[0.0, 1.0, 2.0])
    with pytest.raises(ValueError):
        join(a, b, 62.0, method="quadratic", target_xyz=[0.0, 1.0, np.inf])
    with pytest.raises(ValueError):
        join(a, b, 62.0, method="quadratic", radius_mm=2)


def test_cli(tmp_path, capsys):
    a, b = check_pair(tmp_path)
    opt = [str(a.folder), str(b.folder), "--voxel-um", str(UM)]
    assert main(["inspect", *opt, "--method", "quadratic"]) == 0
    assert any(t["accepted"] for t in json.loads(capsys.readouterr().out)["trials"])
    target = list(map(str, b.xyz[62, 14]))
    d = tmp_path / "goal"
    cmd = [
        "join",
        *opt,
        "--method",
        "quadratic",
        "--out",
        str(d),
        "--row",
        "62",
        "--target-xyz",
    ]
    assert main([*cmd, "1", "2", "3"]) == 3
    assert not d.exists()
    assert main([*cmd, *target]) == 0
    assert main(["verify", *opt, "--out", str(d)]) == 0
