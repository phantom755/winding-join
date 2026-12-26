"""Run one locally installed ScrollRead network on a full 25-plane CT example, on CPU."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import affine_transform


def filehash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(2**20), b""):
            h.update(part)
    return h.hexdigest()


def input_planes(folder, offset, order):
    ct = folder / "ct"
    record = json.loads((ct / "result.json").read_text())
    if record["depths"] != list(range(-12, 13)):
        raise ValueError("Run read_ct.py with --full first")
    a = np.load(ct / "volume.npy", mmap_mode="r", allow_pickle=False)
    valid = np.load(ct / "valid.npy", allow_pickle=False)
    digest = hashlib.sha256(a).hexdigest()
    if digest != (ct / "content.sha256").read_text().split()[0]:
        raise ValueError("CT checksum mismatch")
    if a.shape != (25, *valid.shape) or a.dtype != np.uint8 or valid.dtype != np.bool_:
        raise ValueError("Invalid input planes")
    ratio = 8.64 / float(record["voxel_um"])
    start = 12 + (offset - order * 8) * ratio
    if not 0 <= start <= 24 or not 0 <= start + order * 16 * ratio <= 24:
        raise ValueError("The requested depth interval exceeds the CT stack")
    return a, valid, ratio, start, digest


def starts(n):
    if n < 640:
        raise ValueError("This example needs 640 samples on each side")
    return np.rint(np.linspace(0, n - 640, int(np.ceil((n - 640) / 512)) + 1)).astype(
        int
    )


def feather():
    edge = np.minimum(np.arange(640) + 1, np.arange(640, 0, -1))
    v = np.clip(edge / 90, 0.03, 1.0).astype("f")
    return v[:, None] * v[None, :]


def run(folder, weights, output, offset=0, order=1, threads=2):
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError("Choose a new output TIFF name")
    if output.suffix.lower() not in [".tif", ".tiff"]:
        raise ValueError("A TIFF output is required")
    import torch
    from scrollread import nets

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    a, valid, ratio, start, digest = input_planes(folder, offset, order)
    h, w = [int(np.floor((n - 1) / ratio)) + 1 for n in valid.shape]
    digest_weights = filehash(weights)
    if digest_weights not in {
        "2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3",
        "586d06892d9967f86d78ca45d57f648c519e1f26cc1139633032d21ff03839b7",
    }:
        raise ValueError("Expected the published Argus v3 or Rectina m6 weights")
    net = nets.Reader(weights)
    net.flat.to(memory_format=torch.channels_last)
    net.stem.to(memory_format=torch.channels_last_3d)
    model = nets.Scaled(net).eval().requires_grad_(False)
    total = np.zeros((h, w), dtype=np.float32)
    count = np.zeros_like(total)
    importance = feather()
    tiles = [(y, x) for y in starts(h) for x in starts(w)]
    t = time.monotonic()
    with torch.inference_mode():
        for index, (y, x) in enumerate(tiles):
            if (folder / "PAUSE").exists():
                raise SystemExit("Pause requested")
            # Native orientation. The first tile pixel coincides with grid node (0, 0).
            block = affine_transform(
                a,
                np.diag([ratio * order, ratio, ratio]),
                offset=(start, y * ratio, x * ratio),
                output_shape=(17, 640, 640),
                mode="constant",
                order=1,
                prefilter=False,
                output=np.uint8,
            )
            q = torch.from_numpy(block)[None]
            table = nets.tables(nets.histograms(q).sum(1))
            ink = model(q, table)[0].cpu().numpy()
            if ink.shape != (640, 640) or not np.isfinite(ink).all():
                raise ValueError("Nonfinite network output or wrong shape")
            where = np.s_[y : y + 640, x : x + 640]
            total[where] += ink * importance
            count[where] += importance
            if index % 8 == 0:
                print(
                    f"Processed {index + 1} of {len(tiles)} tiles in {time.monotonic() - t:.1f} seconds",
                    flush=True,
                )
    if count.min() <= 0:
        raise ValueError("Uncovered output")
    total /= count
    supported = (
        affine_transform(
            valid.astype("f"),
            np.eye(2) * ratio,
            output_shape=(h, w),
            mode="constant",
            order=1,
            prefilter=False,
        )
        > 0.9999
    )
    total[~supported] = np.nan
    if not supported.any():
        raise ValueError("No CT samples were available")
    output.parent.mkdir(exist_ok=True, parents=True)
    tifffile.imwrite(output, total, metadata=None, photometric="minisblack")
    if not np.array_equal(tifffile.imread(output), total, equal_nan=True):
        raise ValueError("TIFF round-trip failed")
    step = 1 / float(
        json.loads((folder / "mesh" / "meta.json").read_text())["scale"][0]
    )
    record = {
        "model": weights.name,
        "weights_sha256": digest_weights,
        "volume_sha256": digest,
        "sha256": filehash(output),
        "shape": [h, w],
        "supported": int(supported.sum()),
        "depth_offset": offset,
        "order": order,
        "step_um": 8.64,
        "pixels_per_node": step / ratio,
        "orientation": "Same as exported mesh",
        "tile_size": 640,
        "tiles": len(tiles),
        "torch": str(torch.__version__),
    }
    output.with_suffix(".json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf8"
    )
    print(f"Read {record['supported']:,} supported pixels. Saved {output}.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "folder",
        type=Path,
        help="Output directory from winding-join join and read_ct.py --full",
    )
    ap.add_argument(
        "weights",
        type=Path,
        help="Trusted 17-plane Reader checkpoint supported by ScrollRead",
    )
    ap.add_argument(
        "output",
        type=Path,
        help="New native-order TIFF, NaN outside the supported area",
    )
    ap.add_argument(
        "--depth",
        type=float,
        default=0.0,
        help="Center offset in 8.64 micrometre pixels, normally -4 through 4",
    )
    ap.add_argument(
        "--reverse",
        action="store_true",
        help="Reverse the order of the channels around the center",
    )
    ap.add_argument("--threads", type=int, default=2, choices=range(1, 17), metavar="N")
    args = ap.parse_args()
    run(
        args.folder,
        args.weights,
        args.output,
        args.depth,
        -1 if args.reverse else 1,
        args.threads,
    )
