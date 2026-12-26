import json
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile
from scipy.ndimage import label

from windingjoin.cli import main
from windingjoin.geometry import grid, match
from windingjoin.io import check_surface, map_sample, write_surface
from windingjoin.patch import JoinRejected, join

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from synthetic import STEP, UM, height, make_example


@pytest.fixture()
def scene(tmp_path):
    f = tmp_path / "data"
    make_example(f)
    return f


def pair(f, rows=1, cols=-1):
    return [grid(f / s, UM, rows, cols) for s in ("left", "right")]


def options(f):
    return [str(f / "left"), str(f / "right"), "--voxel-um", str(UM)]


def export(f, dest):
    a, b = pair(f)
    p = join(a, b, 62.0, 29.0, 13.0)
    v = write_surface(dest, p, a, b)
    return a, b, p, v


def test_real_space_surface(scene, tmp_path):
    _a, _b, p, v = export(scene, tmp_path / "out")
    assert v["maximum_transfer_error_voxels"] < 0.001
    assert v["verified_nodes"] == int(np.count_nonzero(p.owner))
    assert label(p.owner > 0)[1] == 1
    assert p.report["fraction_of_rows_crossing"] > 0.94
    assert p.report["support"] > 0.98
    assert np.isnan(p.xyz[p.owner == 0]).all()
    xx, yy, zz = p.xyz[p.owner != 0].T
    x = (xx - 520) / STEP
    y = (yy - 400) / STEP
    assert np.max(abs(height(x, y) - zz)) < 0.05
    # The missing rectangle must stay empty.
    assert not ((x >= 85) & (x <= 91) & (y >= 57) & (y <= 66)).any()
    assert (p.owner == 0).sum() >= 70
    assert v["min_seam_step_ratio"] > 0.95 and v["max_seam_step_ratio"] < 1.05
    assert p.report["max_normal_difference_voxels"] < 0.1


@pytest.mark.parametrize("reverse", [False, True])
def test_cli_round_trip(scene, tmp_path, capsys, reverse):
    d = tmp_path / "roundtrip"
    opts = options(scene)
    if reverse:
        opts += ["--reverse-rows"]
    assert main(["inspect", *opts]) == 0
    trials = json.loads(capsys.readouterr().out)["trials"]
    assert len(trials) == 3 and all(t["accepted"] for t in trials)
    assert (
        main(
            [
                "join",
                *opts,
                "--out",
                str(d),
                "--row",
                "56",
                "--maps",
                str(scene / "left.tif"),
                str(scene / "right.tif"),
                "--pixels-per-node",
                "1",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["verified_nodes"] == result["mapped_nodes"]
    assert main(["verify", *opts, "--out", str(d)]) == 0
    assert (
        json.loads(capsys.readouterr().out)["verified_nodes"]
        == result["verified_nodes"]
    )
    report = json.loads((d / "report.json").read_text())
    assert report["native_right_row"] == 56
    assert report["requested_right_row"] == (67 if reverse else 56)
    x = (tifffile.imread(d / "mesh/x.tif") - 520) / STEP
    y = (tifffile.imread(d / "mesh/y.tif") - 400) / STEP
    valid = tifffile.imread(d / "source.tif") > 0
    z = tifffile.imread(d / "values.tif")
    assert np.array_equal(valid, np.isfinite(z))
    expected = 1 + 0.2 * np.cos(x / 5) + 0.3 * np.sin(y / 7)
    assert np.max(abs(z[valid] - expected[valid])) < 0.003
    assert y[-1, 20] > y[0, 20] and x[20, -1] < x[20, 0]


@pytest.mark.parametrize("depth,shift", [(9, 116.25), (0, 230)])
def test_distant_sheet_or_gap(tmp_path, depth, shift, capsys):
    f = tmp_path / "negative"
    make_example(f, shift_z=depth, shift_x=shift)
    a, b = pair(f)
    assert not len(match(a, b))
    with pytest.raises(JoinRejected):
        join(a, b, 62)
    assert (
        main(["join", *options(f), "--out", str(tmp_path / "no"), "--row", "62"]) == 3
    )
    assert "declined" in capsys.readouterr().err
    assert not (tmp_path / "no").exists()


def test_bad_row_spacing_or_orientation(scene):
    a, b = pair(scene)
    for row in [-1, 124, np.nan]:
        with pytest.raises(ValueError):
            join(a, b, row)
    with pytest.raises(ValueError, match="scale"):
        join(a, grid(scene / "right", 8.64), 60)
    with pytest.raises(JoinRejected):
        join(*pair(scene, cols=1), 62)
    with pytest.raises(ValueError, match="local"):
        join(a, b, 62, 1e6)
    bad = scene / "left/meta.json"
    for scale in [[0, 0], [1, 2], [0.1], ["nan", "nan"]]:
        bad.write_text(json.dumps({"scale": scale}))
        with pytest.raises(ValueError, match="scale"):
            grid(scene / "left", UM)


def test_empty_chart(scene):
    a, b = pair(scene)
    a.ok[:] = False
    a.xyz[:] = np.nan
    with pytest.raises(JoinRejected):
        join(a, b, 60)


def test_ids_quality_and_interchange(scene, tmp_path):
    for key, certainty in [("left", 74), ("right", 65)]:
        folder = scene / key
        g = grid(folder, UM)
        meta = json.loads((folder / "meta.json").read_text())
        meta.update(volume_uuid="scan", scale_factor=0.25)
        (folder / "meta.json").write_text(json.dumps(meta))
        tifffile.imwrite(
            folder / "certificate.tif", np.full(g.ok.shape, certainty, "u1")
        )
    a, b = pair(scene)
    patch = join(a, b, 62)
    dest = tmp_path / "export"
    write_surface(dest, patch, a, b, carry_quality=True)
    meta = json.loads((dest / "mesh/meta.json").read_text())
    assert meta["volume_uuid"] == "scan" and meta["scale_factor"] == 0.25
    owners = tifffile.imread(dest / "source.tif")
    actual = tifffile.imread(dest / "source-certificate.tif")
    assert np.array_equal(actual, np.array([255, 74, 65])[owners])
    assert not (dest / "source-confidence.tif").exists()
    b.volume_uuid = "different"
    with pytest.raises(ValueError, match="volume"):
        match(a, b)
    b.volume_uuid = a.volume_uuid
    b.scale_factor = 1.0
    with pytest.raises(ValueError, match="volume"):
        join(a, b, 62, anchors=np.empty((0, 6)))
    b.scale_factor = 0.25
    actual[0, 0] = 9
    tifffile.imwrite(dest / "source-certificate.tif", actual)
    with pytest.raises(ValueError, match="quality"):
        check_surface(dest, a, b)
    with pytest.raises(ValueError, match="identical"):
        join(a, a, 62)


def test_no_overwrite_or_self_join(scene, tmp_path):
    d = tmp_path / "checked"
    a, b, p, v = export(scene, d)
    with pytest.raises(FileExistsError):
        write_surface(d, p, a, b)
    assert main(["join", *options(scene), "--out", str(d), "--row", "20"]) == 2
    assert check_surface(d, a, b) == v
    assert (
        main(
            ["inspect", str(scene / "left"), str(scene / "left"), "--voxel-um", str(UM)]
        )
        == 2
    )


def test_reject_changed_sources_and_saved_mesh(scene, tmp_path):
    d = tmp_path / "checked"
    a, b, _p, _v = export(scene, d)
    b.xyz[2, 2, 0] += 1
    with pytest.raises(ValueError, match="Geometry"):
        check_surface(d, a, b)
    a, b = pair(scene)
    f = d / "mesh/z.tif"
    z = tifffile.imread(f)
    z[20, 20] += 0.5
    tifffile.imwrite(f, z)
    with pytest.raises(ValueError, match="inconsistent"):
        check_surface(d, a, b)


def test_map_mask_and_center():
    data = np.arange(16, dtype="u1").reshape(4, 4)
    where = np.array([[0.25, 0.25], [0.75, 1.0], [20, 19], [np.nan, 1.0]])
    actual = map_sample(data, where, 2.0, 0.5)
    assert np.isnan(actual[[0, 2, 3]]).all()
    assert actual[1] == 5.5
    assert map_sample(data, where, 2.0, 0.5, None)[0] == 0


def test_source_file_changes(scene, tmp_path):
    dest = tmp_path / "out"
    a, b, _, _ = export(scene, dest)
    owners = tifffile.imread(dest / "source.tif")
    owners[0, 0] = 3
    tifffile.imwrite(dest / "source.tif", owners)
    with pytest.raises(ValueError, match="source"):
        check_surface(dest, a, b)


def test_seam_counterpart_is_checked(scene, tmp_path):
    dest = tmp_path / "audit"
    a, b, _patch, result = export(scene, dest)
    fields = (dest / "seam.csv").read_text().splitlines()
    assert len(fields) == result["seam_nodes"] + 1
    assert result["max_measured_gap_voxels"] < 0.32 * a.step
    row = fields[1].split(",")
    row[7] = str(float(row[7]) + 0.02)
    fields[1] = ",".join(row)
    (dest / "seam.csv").write_text("\n".join(fields) + "\n")
    with pytest.raises(ValueError, match="Seam"):
        check_surface(dest, a, b)


def test_failure_leaves_no_apparent_export(scene, tmp_path, monkeypatch):
    from windingjoin import io

    a, b = pair(scene)
    p = join(a, b, 62.0, 29.0, 13.0)
    dest = tmp_path / "interrupted"

    def refuse(*args):
        raise ValueError("Readback failure")

    monkeypatch.setattr(io, "check_surface", refuse)
    with pytest.raises(ValueError, match="Readback failure"):
        write_surface(dest, p, a, b)
    assert not dest.exists()
    assert not list(tmp_path.glob(".winding-join-*"))


def test_corrupt_counts_and_mesh_type(scene, tmp_path):
    dest = tmp_path / "verified"
    a, b, _, _ = export(scene, dest)
    report = dest / "report.json"
    source = report.read_text()
    m = json.loads(source)
    m["right_nodes"] += 1
    report.write_text(json.dumps(m))
    with pytest.raises(ValueError, match="node counts"):
        check_surface(dest, a, b)
    report.write_text(source)
    meta = dest / "mesh/meta.json"
    m = json.loads(meta.read_text())
    m["format"] = "wrong"
    meta.write_text(json.dumps(m))
    with pytest.raises(ValueError, match="format"):
        check_surface(dest, a, b)
