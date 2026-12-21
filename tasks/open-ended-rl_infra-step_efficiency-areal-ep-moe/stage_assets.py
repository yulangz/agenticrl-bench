"""Copy exactly the locked public runtime assets and verify their content."""
import hashlib
import json
import shutil
import sys
from pathlib import Path


def stage(source, target, files):
    target.mkdir(parents=True, exist_ok=True)
    for name, entry in files.items():
        dest = target / name
        shutil.copyfile(source / name, dest)
        size = dest.stat().st_size
        if size != entry["size"]:
            raise ValueError(f"Wrong size for {name}")
        if "git_blob" in entry:
            h = hashlib.sha1(f"blob {size}\0".encode())
            expected = entry["git_blob"]
        else:
            h = hashlib.sha256()
            expected = entry["sha256"]
        with dest.open("rb") as stream:
            for block in iter(lambda: stream.read(4 * 2**20), b""):
                h.update(block)
        if h.hexdigest() != expected:
            raise ValueError(f"Wrong contents for {name}")


if __name__ == "__main__":
    model, data, dest = map(Path, sys.argv[1:])
    lock = json.loads(Path(__file__).with_name("assets.lock.json").read_text())
    stage(model, dest / "model", lock["models"]["files"])
    stage(data, dest / "data/data", lock["datasets"]["files"])
