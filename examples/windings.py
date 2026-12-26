"""Fetch a pinned Sheetwalk release and copy only the requested coordinate data."""

import argparse
import hashlib
import json
import re
import shutil
import tarfile
import tempfile
import urllib.request
from contextlib import contextmanager
from pathlib import Path

BASE = (
    "https://github.com/musicowololo-source/sheetwalk/releases/download/scrolls-1.1.0/"
)
SHA = {
    "0211": "b075c6b6665e2f084f289a22cc92403f833823799463db165aa4a0c0eec65737",
    "1447": "3c25e9e174e0d8e20d626706a1a61a6275990a2497d2c53ef0c1830aadf75684",
    "0139": "2997a672d2c1e6cd9570f2049fa0881733106345467f3a2a7f22897bb47fc83f",
}
COUNTS = {"0211": 94, "1447": 119, "0139": 129}
LIMIT = 850 * 2**20


def verify(f, code):
    f.seek(0)
    h = hashlib.sha256()
    for chunk in iter(lambda: f.read(1024**2), b""):
        h.update(chunk)
        if f.tell() > LIMIT:
            raise ValueError("Unexpected archive size")
    if h.hexdigest() != SHA[code]:
        raise ValueError("Archive checksum differs from the pinned release")
    f.seek(0)


@contextmanager
def archive(code, directory, local=None):
    if local is not None:
        with Path(local).open("rb") as f:
            verify(f, code)
            yield f
        return
    with tempfile.TemporaryFile(dir=directory) as f:
        url = BASE + "PHerc" + code + "-windings.tar.xz"
        print(f"Retrieving {url}", flush=True)
        with urllib.request.urlopen(url, timeout=70) as response:
            n = int(response.headers.get("Content-Length", 0))
            if response.status != 200 or n > LIMIT:
                raise ValueError("Unexpected server response")
            while True:
                if (Path(directory) / "PAUSE").exists():
                    raise SystemExit("Pause requested")
                payload = response.read(2**20)
                if not payload:
                    break
                if f.tell() + len(payload) > LIMIT:
                    raise ValueError("Oversized archive")
                f.write(payload)
            if n and f.tell() != n:
                raise ValueError("Incomplete archive")
        verify(f, code)
        yield f


def members(stream, code):
    pattern = re.compile(
        r"PHerc"
        + code
        + r"/windings/(w[0-9]{3})/([xyz]\.tif|confidence\.tif|certificate\.tif|meta\.json)"
    )
    with tarfile.open(fileobj=stream, mode="r|xz") as root:
        seen = set()
        total = 0
        for item in root:
            m = pattern.fullmatch(item.name.removeprefix("./"))
            if not m or not item.isfile() or item.issparse():
                continue
            key = m.groups()
            total += item.size
            if key in seen or not 0 < item.size < 38 * 2**20 or total > 3 * 2**30:
                raise ValueError("Unexpected record or total size")
            seen.add(key)
            with root.extractfile(item) as content:
                yield key[0], key[1], content, item.size


def unpack(code, folder, source=None, pair=None):
    if pair is not None and not 2 <= pair <= COUNTS[code]:
        raise ValueError("Choose the outer number of a consecutive pair")
    selection = range(1, COUNTS[code] + 1) if pair is None else [pair, pair - 1]
    chosen = {f"w{k:03d}" for k in selection}
    target = folder / ("PHerc" + code)
    if target.exists():
        raise FileExistsError(f"Choose a new destination. Found {target}")
    folder.mkdir(exist_ok=True, parents=True)
    required = 4 if pair is None else 1.2
    if shutil.disk_usage(folder).free < required * 2**30:
        raise ValueError(f"Allow {required} GiB free for this download")
    # Only move a complete and checked set of files into place.
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp) / ("PHerc" + code)
        with archive(code, folder, source) as stream:
            for name, filename, f, size in members(stream, code):
                if name not in chosen:
                    continue
                dest = stage / "windings" / name
                dest.mkdir(exist_ok=True, parents=True)
                with (dest / filename).open("xb") as out:
                    shutil.copyfileobj(f, out)
                    if out.tell() != size:
                        raise ValueError("Incomplete record")
        for name in chosen:
            dest = stage / "windings" / name
            for filename in [
                "x.tif",
                "y.tif",
                "z.tif",
                "meta.json",
                "confidence.tif",
                "certificate.tif",
            ]:
                if not (dest / filename).is_file():
                    raise ValueError("Missing expected member")
            if json.loads((dest / "meta.json").read_text())["format"] != "tifxyz":
                raise ValueError("Unexpected format")
        stage.rename(target)
    print(f"Verified {len(chosen)} windings in {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("code", choices=SHA)
    parser.add_argument(
        "directory", type=Path, help="Parent for a new PHercNNNN directory"
    )
    parser.add_argument(
        "--archive", type=Path, help="Use a local copy of the release tar.xz"
    )
    parser.add_argument(
        "--pair", type=int, help="Keep only this winding and the next one inward"
    )
    arg = parser.parse_args()
    unpack(arg.code, arg.directory, arg.archive, arg.pair)
