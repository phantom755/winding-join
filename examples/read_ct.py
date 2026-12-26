"""Read original CT at a tifxyz join. Only the fixed public 211 and 1447 volumes are supported here."""

import argparse
import hashlib
import json
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import map_coordinates

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
VOLUMES = {
    "0211": (
        "PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/0/",
        9.362,
    ),
    "1447": (
        "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0/",
        8.64,
    ),
}


def filename(key):
    z, y, x = key
    return f"c{z:03d}_{y:03d}_{x:03d}.raw"


def check(cache):
    if (cache / "PAUSE").exists():
        raise SystemExit("Paused after current block")


class Volume:
    def __init__(self, code, cache, local=None):
        self.url = BUCKET + VOLUMES[code][0]
        self.pitch = VOLUMES[code][1]
        self.root = cache
        self.cache = cache / code
        self.local = local
        self.cache.mkdir(parents=True, exist_ok=True)
        self.hashes = {}
        self.cube = lru_cache(maxsize=115)(self._cube)

    def file(self, key):
        name = filename(key)
        if self.local and (self.local / name).is_file():
            return self.local / name
        return self.cache / name

    def need(self, key):
        path = self.file(key)
        if not path.is_file():
            if min(key) < 0:
                raise ValueError("Negative block index")
            for j in range(4):
                check(self.root)
                try:
                    with urllib.request.urlopen(
                        self.url + "/".join(map(str, key)), timeout=35
                    ) as reply:
                        b = reply.read(128**3 + 1)
                        tag = reply.headers.get("ETag", "").strip('"')
                    if len(b) != 128**3:
                        raise OSError("Truncated block")
                    if (
                        len(tag) == 32
                        and "-" not in tag
                        and hashlib.md5(b).hexdigest() != tag
                    ):
                        raise OSError("Inconsistent block transfer")
                    part = path.with_suffix(".partial")
                    part.write_bytes(b)
                    part.replace(path)
                    break
                except OSError:
                    if j == 3:
                        raise
                    time.sleep(1.7**j)
        if path.stat().st_size != 128**3:
            raise OSError("Bad block size")

    def prepare(self, keys, fetch, free):
        missing = [k for k in sorted(keys) if not self.file(k).is_file()]
        print(
            "CT blocks",
            len(keys),
            "missing",
            len(missing),
            "MiB to download",
            len(missing) * 2,
            flush=True,
        )
        if not fetch and missing:
            raise FileNotFoundError("Provide the local blocks or use --fetch")
        if len(keys) > 2000:
            raise ValueError("Use a smaller crop for this example")
        if shutil.disk_usage(self.root).free < len(missing) * 128**3 + free * 2**30:
            raise ValueError("Storage reserve would be reached")
        if missing:
            with urllib.request.urlopen(self.url + ".zarray", timeout=30) as reply:
                meta = json.load(reply)
            if not (
                meta["chunks"] == [128] * 3
                and meta["dtype"] == "|u1"
                and meta["order"] == "C"
                and meta["dimension_separator"] == "/"
                and not meta["compressor"]
                and not meta["filters"]
            ):
                raise ValueError("Unexpected source format")
            with ThreadPoolExecutor(max_workers=3) as pool:
                for i, _ in enumerate(pool.map(self.need, missing), 1):
                    if i % 100 == 0 or i == len(missing):
                        print("downloaded", i, "of", len(missing), flush=True)
        self.available = set(keys)

    def _cube(self, key):
        if key not in self.available:
            return
        f = self.file(key)
        x = f.read_bytes()
        if len(x) != 128**3:
            raise ValueError("Invalid cached block")
        if f.name not in self.hashes:
            self.hashes[f.name] = hashlib.sha256(x).hexdigest()
        return np.frombuffer(x, "u1").reshape(128, 128, 128)

    def box(self, lo, hi):
        # lo, hi are inclusive voxel coordinates in z,y,x order.
        low = lo // 128
        high = hi // 128
        extent = high - low + 1
        if np.prod(extent) > 160:
            raise MemoryError("Excessive bounding box")
        image = np.zeros(tuple(extent * 128), "u1")
        present = np.zeros(tuple(extent), bool)
        for ijk in np.ndindex(*extent):
            a = self.cube(tuple((low + ijk).tolist()))
            if a is not None:
                image[tuple(slice(i * 128, i * 128 + 128) for i in ijk)] = a
                present[ijk] = True
        return image, low * 128, present


def read_mesh(folder):
    step = 1 / float(json.loads((folder / "mesh/meta.json").read_text())["scale"][0])
    if abs(step - 18.0) > 1.0e-5:
        raise ValueError("This demo is for 18-voxel grids")
    q = np.stack([tifffile.imread(folder / "mesh" / (k + ".tif")) for k in "zyx"], -1)
    source = tifffile.imread(folder / "source.tif")
    ok = source > 0
    if not np.array_equal((q > 0).all(2), ok):
        raise ValueError("Mesh support mismatch")
    if max(q.shape) > 400:
        raise ValueError("Example window too large")
    q[~ok] = np.nan
    return q, source


def crossing(points, src):
    y, x = np.nonzero((src[:, :-1] * src[:, 1:]) == 2)
    j = np.argmin((y - src.shape[0] / 2) ** 2 + (x - src.shape[1] / 2) ** 2)
    pos = (points[y[j], x[j]] + points[y[j], x[j] + 1]) * 0.5
    return np.rint(pos).astype(int)


def plan(points, mid):
    z, y, x = mid
    v = points[np.isfinite(points[..., 0])]
    keys = set()
    for d in np.ndindex(3, 3, 3):
        q = ((v + (np.array(d) - 1) * 27) // 128).astype("i")
        idx = np.unique(q[:, 0] * 512**2 + q[:, 1] * 512 + q[:, 2])
        keys.update((int(i // 512**2), int(i // 512 % 512), int(i % 512)) for i in idx)
    for j in range((y - 192) // 128, (y + 192) // 128 + 1):
        for i in range((x - 272) // 128, (x + 272) // 128 + 1):
            keys.add((z // 128, j, i))
    return keys


def section(vol, mid):
    rad = np.array([0, 192, 272])
    low = mid - rad
    high = mid + rad
    a, start, present = vol.box(low, high)
    if not present.all():
        raise ValueError("Incomplete cross-section")
    return a[tuple(slice(i, j + 1) for i, j in zip(low - start, high - start))][
        0
    ].copy()


def supported(present, coords):
    base = np.floor(coords).astype("i")
    lo = base // 128
    hi = (base + 1) // 128
    just = np.flatnonzero(np.any(lo != hi, axis=0))
    if not present[tuple(lo)].all():
        return False
    if not len(just):
        return True
    for k in range(1, 8):
        t = tuple((hi if k & (1 << i) else lo)[i, just] for i in range(3))
        if not present[t].all():
            return False
    return True


def render(vol, xyz, depths, folder):
    # Each pixel is interpolated inside one supported grid cell, never through a missing corner.
    ny, nx = map(int, (np.array(xyz.shape[:2]) - 1) * 18)
    out = np.lib.format.open_memmap(
        folder / "volume.npy", mode="w+", shape=(len(depths), ny, nx), dtype=np.uint8
    )
    ok = np.zeros((ny, nx), bool)
    rng = np.random.default_rng(7543)
    errors = []
    for i in range(0, ny, 216):
        check(vol.root)
        for j in range(0, nx, 252):
            y, x = (
                np.mgrid[i : min(i + 216, ny), j : min(j + 252, nx)].astype("f") / 18.0
            )
            r = y.astype("i")
            c = x.astype("i")
            u = (x - c)[..., None].astype("f")
            v = (y - r)[..., None].astype("f")
            a = xyz[r, c]
            b = xyz[r, c + 1]
            d = xyz[r + 1, c]
            e = xyz[r + 1, c + 1]
            p = (1 - v) * ((1 - u) * a + u * b) + v * ((1 - u) * d + u * e)
            # z,y,x storage reverses chirality. Choose the normal equivalent to dx cross dy in xyz.
            tx = (1 - v) * (b - a) + v * (e - d)
            ty = (1 - u) * (d - a) + u * (e - b)
            n = np.cross(ty, tx)
            mag = np.linalg.norm(n, axis=2)
            m = np.isfinite(p).all(-1) & (mag > 40)
            if not m.any():
                continue
            points = p[m].T
            normal = (n[m] / mag[m, None]).T
            rad = max(abs(int(ds)) for ds in depths) + 2
            low = np.floor(points.min(1) - rad).astype("i")
            high = np.ceil(points.max(1) + rad).astype("i")
            cube, origin, present = vol.box(low, high)
            loc = points - origin[:, None].astype("f")
            target = np.s_[i : i + m.shape[0], j : j + m.shape[1]]
            for k, delta in enumerate(depths):
                pt = loc + normal * delta
                if not supported(present, pt):
                    raise ValueError("Unplanned block in interpolation kernel")
                vals = map_coordinates(
                    cube, pt, order=1, mode="constant", prefilter=False, output=np.uint8
                )
                out[k][target][m] = vals
                if delta == 0:
                    ix = int(rng.integers(len(vals)))
                    co = points[:, ix]
                    cell = np.floor(co).astype(int)
                    f = co - cell
                    val = 0.0
                    for corner in np.ndindex(2, 2, 2):
                        bpos = cell + corner
                        barr = vol.cube(tuple(bpos // 128))
                        val += (
                            float(np.prod(np.where(corner, f, 1.0 - f)))
                            * barr[tuple(bpos % 128)]
                        )
                    errors.append(abs(val - float(vals[ix])))
            ok[target] = m
        if i % 648 == 0:
            print("sampled", i, "of", ny, flush=True)
    if not errors or max(errors) > 0.65:
        raise ValueError("Scalar interpolation check failed")
    out.flush()
    saved = np.load(folder / "volume.npy", mmap_mode="r", allow_pickle=False)
    if saved.shape != out.shape or saved.dtype != out.dtype:
        raise OSError("Volume readback failed")
    (folder / "content.sha256").write_text(
        hashlib.sha256(saved).hexdigest()
        + "  uncompressed C-order uint8 voxel buffer\n"
    )
    np.save(folder / "valid.npy", ok)
    return {
        "shape": list(out.shape),
        "supported_fraction": float(ok.mean()),
        "samples": len(errors),
        "max_error": float(max(errors)),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("code", choices=VOLUMES)
    p.add_argument("folder", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--local", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--free-gib", type=float, default=2.0)
    p.add_argument("--full", action="store_true")
    opt = p.parse_args()
    out = opt.folder / "ct"
    if (out / "result.json").exists():
        raise FileExistsError("Completed scan already present")
    if not 0 <= opt.free_gib < np.inf:
        raise ValueError("Choose a nonnegative free-space reserve")
    info = json.loads((opt.folder / "mesh/meta.json").read_text())
    report = json.loads((opt.folder / "report.json").read_text())
    uuid = VOLUMES[opt.code][0].split("/")[2].split("-")[0]
    voxel = 1000 * report["mm_per_node"] / report["step_voxels"]
    if (
        info.get("volume_uuid", uuid) != uuid
        or info.get("scale_factor", 1.0) != 1.0
        or not np.isclose(voxel, VOLUMES[opt.code][1])
    ):
        raise ValueError("The mesh and requested CT volume do not match")
    a, src = read_mesh(opt.folder)
    mid = crossing(a, src)
    volume = Volume(opt.code, opt.cache, opt.local)
    keys = plan(a, mid)
    volume.prepare(keys, opt.fetch, opt.free_gib)
    out.mkdir(exist_ok=True)
    np.save(out / "section.npy", section(volume, mid))
    depths = list(range(-12, 13)) if opt.full else [-4, -2, 0, 2, 4]
    meta = render(volume, a, depths, out)
    meta.update(
        center_zyx=mid.tolist(),
        depths=depths,
        source=volume.url,
        voxel_um=volume.pitch,
        files=len(volume.hashes),
    )
    (out / "hashes.json").write_text(json.dumps(volume.hashes, indent=1))
    (out / "result.json").write_text(json.dumps(meta, indent=1))
    print(meta, flush=True)


if __name__ == "__main__":
    main()
