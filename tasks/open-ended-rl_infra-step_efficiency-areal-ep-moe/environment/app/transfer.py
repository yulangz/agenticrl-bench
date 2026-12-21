"""Freeze the source as the submitting user, authenticate the handoff as root."""
import hashlib
import json
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path("/app/submission")
TARGET = Path("/var/lib/ep-bench/ep-source.json")
RECORD = Path("/var/lib/ep-bench/collection.json")
LIMIT = 64 * 1024 * 1024
EXT = {".py", ".h", ".hpp", ".cuh", ".cu", ".cc", ".cpp", ".c", ".inc", ".inl",
       ".sh", ".cmake", ".txt", ".md", ".json", ".toml", ".yaml", ".yml", ".rs", ".ptx"}
REQUIRED = {"backend.py", "sitecustomize.py", "NOTES.md"}


def check(name):
    p = Path(name)
    if (not p.parts or p.is_absolute() or ".." in p.parts or str(p) != name
            or (p.suffix not in EXT and p.name != "Makefile")):
        raise ValueError(name)
    return p


def pack(root, target):
    if root.is_symlink():
        raise ValueError("submission root is a symlink")
    files, size = {}, 0
    for f in sorted(root.rglob("*")):
        mode = f.lstat().st_mode
        if stat.S_ISLNK(mode):
            raise ValueError("symlink in submission")
        if stat.S_ISDIR(mode) or "__pycache__" in f.parts:
            continue
        if not stat.S_ISREG(mode):
            raise ValueError("expected regular source file")
        name = str(check(str(f.relative_to(root))))
        with f.open("rb") as stream:
            raw = stream.read(LIMIT - size + 1)
        size += len(raw)
        if size > LIMIT or len(files) >= 8192:
            raise ValueError("source exceeds collection limits")
        files[name] = raw.decode()
    if not REQUIRED <= files.keys():
        raise ValueError("missing required submission files")
    target.write_text(json.dumps(files, ensure_ascii=False))


def unpack(root, target):
    files = json.loads(target.read_bytes())
    if not REQUIRED <= files.keys():
        raise ValueError("missing entry points or notes")
    for name, data in files.items():
        dst = root / check(name)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("x") as stream:
            stream.write(data)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "collect":
        import tempfile
        RECORD.parent.mkdir(parents=True, exist_ok=True)
        TARGET.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile() as bundle:
            proc = subprocess.run(["runuser", "-u", "agent", "--", sys.executable,
                                   "-I", __file__, "stream"], stdout=bundle)
            record = {"status": "rejected"} if proc.returncode == 2 else {"status": "ok"}
            if proc.returncode not in (0, 2):
                sys.exit(proc.returncode)
            if proc.returncode == 0:
                import shutil
                bundle.seek(0)
                with TARGET.open("wb") as dst:
                    shutil.copyfileobj(bundle, dst)
                record["sha256"] = digest(TARGET)
            RECORD.write_text(json.dumps(record))
    elif action == "stream":
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bundle"
            try:
                pack(ROOT, path)
            except (ValueError, PermissionError, FileNotFoundError) as exc:
                print(exc, file=sys.stderr)
                sys.exit(2)
            import shutil
            with path.open("rb") as src:
                shutil.copyfileobj(src, sys.stdout.buffer)
    elif action == "restore":
        record = json.loads(RECORD.read_text())
        if record["status"] == "rejected":
            sys.exit(2)
        if digest(TARGET) != record["sha256"]:
            raise ValueError("source handoff digest mismatch")
        unpack(ROOT, TARGET)
    else:
        raise ValueError(action)
