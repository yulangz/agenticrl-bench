"""Separate, offline verifier. A failed native control invalidates the trial."""
import hashlib
import json
import os
import pwd
import tempfile
import secrets
import shutil
import subprocess
import sys
import traceback
from pathlib import Path
from statistics import geometric_mean as geo

import score

LOG = Path("/logs/verifier")
RL = Path("/app/rl/run.py")
SUB = Path("/app/submission")
CTRL = Path("/app/control")
SEED = secrets.randbelow(2**30)
CONTEXTS = (8192, 16384)
ONLINE = 10
REPLAY = 4


class CandidateError(Exception):
    pass


def launch(label, argv, candidate, timeout):
    print(label, flush=True)
    with tempfile.TemporaryDirectory(prefix="ep-result-") as temp:
        dst = Path(temp) / "result.json"
        prefix = []
        if candidate:
            uid = pwd.getpwnam("agent")
            os.chown(temp, uid.pw_uid, uid.pw_gid)
            prefix = ["runuser", "-u", "agent", "--"]
        with (LOG / (label + ".log")).open("w") as log:
            try:
                subprocess.run([*prefix, *argv, "--seed", str(SEED), "--out", dst],
                               stdout=log, stderr=subprocess.STDOUT, check=True,
                               timeout=timeout, cwd="/tmp", env=dict(os.environ, WANDB_MODE="disabled"))
                if dst.is_symlink() or not dst.is_file() or dst.stat().st_size > 2**24:
                    raise ValueError("invalid measurement file")
                result = json.loads(dst.read_text())
            except (ValueError, subprocess.SubprocessError) as exc:
                if candidate:
                    raise CandidateError(label) from exc
                raise
            (LOG / (label + ".json")).write_text(json.dumps(result))
            return result


def layer(candidate):
    # Harbor can install /tests for root only. Give the worker access to this
    # runner without opening the scoring process or its output directory.
    with tempfile.TemporaryDirectory(prefix="ep-layer-runner-") as directory:
        os.chmod(directory, 0o755)
        runner = Path(directory) / "layer.py"
        shutil.copyfile(Path(__file__).with_name("layer.py"), runner)
        runner.chmod(0o644)
        argv = ["torchrun", "--standalone", "--nproc-per-node=8", runner,
                "--submission", SUB if candidate else CTRL]
        if not candidate:
            argv.append("--baseline")
        result = launch("layer-" + ("candidate" if candidate else "control"), argv, candidate, 5400)
    try:
        score.layer_times(result)
        score.require(result["seed"] == SEED and result["baseline"] is (not candidate),
                      "wrong layer seed or baseline policy")
    except (ValueError, KeyError, TypeError) as exc:
        if candidate:
            raise CandidateError("layer") from exc
        raise
    return result


def rl(arm, ctx, mode):
    n = ONLINE if mode == "online" else REPLAY
    tag = f"{ctx}-{mode}-{arm}"
    run = launch(tag, [sys.executable, RL, "--variant", arm, "--context", str(ctx),
                       "--mode", mode, "--steps", str(n)], arm == "candidate", 36000 if mode == "online" else 14400)
    try:
        return score.records(run, arm, mode, ctx, SEED, n)
    except Exception as exc:
        if arm == "candidate":
            raise CandidateError(tag) from exc
        raise


def fixture_digest(ctx):
    root = Path(os.environ["EP_REPLAY_ROOT"]) / str(ctx) / str(SEED)
    manifest = (root / "manifest.json").read_bytes()
    path = Path(json.loads(manifest)["path"])
    h = hashlib.sha256(manifest)
    for step in range(REPLAY):
        for rank in range(8):
            with (path / f"{step}-{rank}.pt").open("rb") as f:
                for block in iter(lambda: f.read(2**20), b""):
                    h.update(block)
    return h.digest()


def build_submission():
    build = SUB / "build.sh"
    if build.exists():
        with (LOG / "build.log").open("w") as log:
            try:
                subprocess.run(["runuser", "-u", "agent", "--", "bash", build],
                               cwd=SUB, stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=3600)
            except subprocess.SubprocessError as exc:
                raise CandidateError("build") from exc


def verify():
    base = layer(False)
    build_submission()
    cand = layer(True)
    for key in ("seed", "tokens_per_rank", "shapes"):
        if base[key] != cand.get(key):
            raise CandidateError("layer workload mismatch")
    replay, online = [], []
    for ctx in CONTEXTS:
        original = rl("a2a", ctx, "online")
        frozen = fixture_digest(ctx)
        refs = [rl(arm, ctx, "replay") for arm in ("a2a", "deepep")]
        score.require(fixture_digest(ctx) == frozen, "control changed capture")
        score.paired_replay(refs, refs[0])
        result = rl("candidate", ctx, "replay")
        live = rl("candidate", ctx, "online")
        try:
            score.require(fixture_digest(ctx) == frozen, "modified replay")
            replay.append(score.paired_replay(refs, result))
            online.append(score.online_rate(live)/score.online_rate(original))
        except Exception as exc:
            raise CandidateError(ctx) from exc
    skew = geo(b/c for b, c in zip(base["skew"], cand["skew"], strict=True))
    return score.score(base, cand, replay, online, skew)


if __name__ == "__main__":
    print("seed", SEED)
    try:
        with tempfile.TemporaryDirectory(prefix="native-ep-replay-") as root:
            os.chmod(root, 0o755)
            os.environ["EP_REPLAY_ROOT"] = root
            reward = verify()
    except CandidateError:
        traceback.print_exc()
        reward = {"reward": 0, "invalid": 0}
    (LOG / "reward.json").write_text(json.dumps(reward, allow_nan=False)+"\n")
