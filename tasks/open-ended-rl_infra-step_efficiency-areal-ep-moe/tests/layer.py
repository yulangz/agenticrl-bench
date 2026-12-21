"""Standalone EP8 correctness and latency evaluator. See layer.md."""
import argparse
import gc
import importlib.util
import json
import math
import os
import random
import statistics
import sys
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

BF = torch.bfloat16
MODES = ("train", "prefill", "decode")
PREFILL = [1024 * k for k in (1, 4, 8, 16, 32, 64)]
LENGTHS = {"train": PREFILL + [131072], "prefill": PREFILL,
           "decode": [1, 8, 32, 64, 128, 256]}
SHAPES = {"qwen35": (2048, 512, 256, 8), "qwen122": (3072, 1024, 256, 8),
          "glm47flash": (2048, 1536, 64, 4)}


def gather(t):
    parts = [torch.empty_like(t) for _ in range(8)]
    dist.all_gather(parts, t.detach().contiguous())
    return torch.cat(parts)


def weights(shape, gen):
    h, i, e, _ = shape

    def make(*dims):
        t = torch.empty(*dims, device=gen.device, dtype=BF)
        return t.normal_(0, dims[-1] ** -0.5, generator=gen).requires_grad_()

    return make(e // 8, 2 * i, h), make(e // 8, h, i)


def data(n, shape, gen, skew=False):
    h, _, e, k = shape
    kw = dict(device=gen.device, generator=gen)
    x = torch.randn(n, h, dtype=BF, **kw)
    ids = torch.rand(n, e, **kw).topk(k, dim=1).indices
    if skew:
        # Every token goes to the same K experts, with unused destination ranks.
        ids = torch.arange(k, device=x.device).expand(n, -1).contiguous()
    p = torch.randn(n, k, dtype=torch.float32, **kw).softmax(1)
    dy = torch.randn(n, h, dtype=BF, **kw)
    return x, ids, p, dy


def oracle(batch, w):
    """Global FP64 objective on CPU. All input shards contribute to each local dW."""
    rank = dist.get_rank()
    n = torch.tensor([len(batch[0])], device=batch[0].device)
    counts = gather(n).tolist()
    cap = max(counts)
    start = sum(counts[:rank])
    local = slice(start, start + counts[rank])

    def rows(t):
        parts = gather(F.pad(t, (0, 0, 0, cap - len(t)))).cpu().split(cap)
        return torch.cat([part[:size] for part, size in zip(parts, counts)])

    x, ids, p, dy = map(rows, batch)
    x, p, a, b = [t.double().requires_grad_() for t in
                  (x, p, gather(w[0]).cpu(), gather(w[1]).cpu())]
    y = torch.zeros_like(x)
    for j in range(len(a)):
        r, col = torch.where(ids == j)
        if r.numel():
            gate, up = F.linear(x[r], a[j]).chunk(2, -1)
            z = F.linear(F.silu(gate) * up, b[j])
            y.index_add_(0, r, z * p[r, col, None])
    dx, dp, da, db = torch.autograd.grad(y, (x, p, a, b), dy.double())
    own = slice(rank * len(w[0]), (rank + 1) * len(w[0]))
    return [y.detach()[local], dx[local], dp[local], da[own], db[own]]


def close(got, ref, label):
    if got is None or got.shape != ref.shape:
        raise ValueError(f"{label} missing or invalid shape")
    a = got.detach().cpu().double()
    if not a.numel():
        return
    delta = (a - ref).abs()
    norm = ref.norm().item()
    if not norm:
        if torch.count_nonzero(a):
            raise ValueError(f"{label} expected exactly zero")
        return
    rel = delta.norm().item() / norm
    peak = delta.max().item() / ref.abs().max().item()
    if not (rel <= 0.035 and peak <= 0.06):
        raise ValueError(f"{label} relative L2={rel:.6g}, scaled max={peak:.6g}")


def bits(a, b, label, *, baseline=False):
    if a.shape != b.shape:
        raise ValueError(f"{label} shape changed")
    if not torch.equal(a.view(torch.int16), b.view(torch.int16)):
        if not baseline:
            raise ValueError(f"{label} BF16 bits changed")
        if not torch.isfinite(a).all():
            raise ValueError(f"{label} nonfinite control output")


def call(op, batch, w, mode):
    x, ids, p, _ = batch
    with torch.set_grad_enabled(mode == "train"):
        y = op(x, ids, p, *w, mode=mode)
    if y.shape != x.shape or y.dtype != BF or y.device != x.device:
        raise ValueError(f"{mode} invalid output shape, dtype or device")
    return y


def build(factory, shape, device):
    h, i, e, k = shape
    return factory(group=dist.group.WORLD, hidden=h, intermediate=i, experts=e,
                   topk=k, device=device, dtype=BF)


def correctness(factory, device, seed, *, baseline=False):
    rank = dist.get_rank()
    gen = torch.Generator(device=device).manual_seed(seed + rank)
    for shape in ((128, 128, 16, 2), (256, 128, 32, 4)):
        op = build(factory, shape, device)
        w = weights(shape, gen)
        for name, n in (("mixed", 37), ("hot", 19), ("ragged", 0 if rank == 0 else 7 + rank)):
            batch = data(n, shape, gen, name == "hot")
            x, ids, p, dy = batch
            if name == "mixed":
                p[::5, 0] = 0
            expected = oracle(batch, w)
            leaves = (x.requires_grad_(), p.requires_grad_(), *w)
            snapshot = [t.detach().clone() for t in (*batch, *w)]
            for t in leaves:
                t.grad = None
            for rep in (1, 2):
                y = call(op, batch, w, "train")
                y.backward(dy)
                close(y, expected[0], name + "/y")
                if rep == 1:
                    anchor = y.detach().clone()
                bits(y, anchor, name + "/repeat", baseline=baseline)
                for key, t, ref in zip(("dx", "dp", "dw1", "dw2"), leaves, expected[1:]):
                    close(t.grad, ref * rep, name + "/" + key)
                for t, ref in zip(w, expected[-2:]):
                    if torch.count_nonzero(t.grad[ref.abs().sum((1, 2)) == 0]):
                        raise ValueError("unused expert received gradient")
            for mode in MODES:
                bits(call(op, batch, w, mode), anchor, name + "/" + mode, baseline=baseline)
                extra = data(11, shape, gen)
                packed = tuple(torch.cat([a, b.flip(0)]) for a, b in zip(extra, batch))
                repacked = call(op, packed, w, mode)[11:].flip(0)
                bits(repacked, anchor, name + "/repack/" + mode, baseline=baseline)
            for t, old in zip((*batch, *w), snapshot):
                if not torch.equal(t, old):
                    raise ValueError("modified caller tensor")

        # Keep the same storage across an in-place optimizer/publication event.
        # A packed-weight cache keyed only by pointer must fail this check.
        batch = data(13, shape, gen)
        old = call(op, batch, w, "decode").clone()
        with torch.no_grad():
            w[0].neg_()
            w[1].mul_(0.5)
        expected = oracle(batch, w)
        leaves = (batch[0].requires_grad_(), batch[2].requires_grad_(), *w)
        for leaf in leaves:
            leaf.grad = None
        fresh = call(op, batch, w, "train")
        close(fresh, expected[0], "published/y")
        if torch.equal(old, fresh):
            raise ValueError("stale weights after publication")
        fresh.backward(batch[3])
        for leaf, ref in zip(leaves, expected[1:], strict=True):
            close(leaf.grad, ref, "published/gradient")
        for mode in ("prefill", "decode"):
            bits(call(op, batch, w, mode), fresh, "published/" + mode, baseline=baseline)


@torch.no_grad()
def spot_check(batch, w, y, indices, training):
    """Check actual timed shapes without materializing a full copy of all weights."""
    rank = dist.get_rank()
    x, ids, p, dy = [gather(t[indices]) for t in batch]
    x, p, dy = x.double(), p.double(), dy.double()
    out = torch.zeros_like(x)
    dp = torch.zeros_like(p)
    dx = torch.zeros_like(x)
    first = rank * len(w[0])
    local_routes = torch.where((ids >= first) & (ids < first + len(w[0])))
    routes = torch.stack((*local_routes, ids[local_routes] - first), dim=1)
    for row, slot, j in routes.tolist():
        a, b = w[0][j].double(), w[1][j].double()
        gate, up = (a @ x[row]).chunk(2)
        sig = gate.sigmoid()
        z = b @ (gate * sig * up)
        out[row] += z * p[row, slot]
        if training:
            dp[row, slot] = dy[row] @ z
            dh = (b.T @ dy[row]) * p[row, slot]
            dg = dh * up * sig * (1 + gate * (1 - sig))
            dx[row] += a.T @ torch.cat((dg, dh * gate * sig))
    checks = [(out, y, "y")]
    if training:
        checks.extend([(dx, batch[0].grad, "dx"), (dp, batch[2].grad, "dp")])
    for ref, got, key in checks:
        dist.all_reduce(ref)
        close(got[indices], ref.chunk(8)[rank].cpu(), "timed/" + key)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def slowest(fn, device):
    synchronize(device)
    dist.barrier()
    synchronize(device)
    start = time.perf_counter()
    result = fn()
    synchronize(device)
    elapsed = torch.tensor(time.perf_counter() - start, device=device, dtype=torch.float64)
    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
    seconds = elapsed.item()
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("invalid elapsed time")
    return result, seconds


def benchmark(factory, name, shape, device, seed, result, *, baseline=False, skew=False):
    rank = dist.get_rank()
    gen = torch.Generator(device=device).manual_seed(seed + rank)
    op, init = slowest(lambda: build(factory, shape, device), device)
    result["build_s"][name] = init
    w = weights(shape, gen)
    fixed = data(1, shape, gen)
    anchor = None
    for mode in (("train",) if skew else MODES):
        train = mode == "train"
        for n in ((8192, 32768) if skew else LENGTHS[mode]):
            key = "skew" if skew else mode
            torch.cuda.reset_peak_memory_stats(device)
            times = []
            for trial in range(7):
                batch = data(n, shape, gen)
                if skew:
                    # One quarter of tokens target a single expert shard.
                    batch[1][::4] = torch.arange(shape[-1], device=device)
                pos = (seed + trial * 37 + rank * 13) % n
                for t, original in zip(batch, fixed):
                    t[pos].copy_(original[0])
                leaves = (batch[0], batch[2], *w)
                for t in leaves:
                    t.grad = None
                    t.requires_grad_(train)

                def step():
                    y = call(op, batch, w, mode)
                    if train:
                        y.backward(batch[3])
                    return y.detach()

                y, sec = slowest(step, device)
                times.append(sec)
                if anchor is None:
                    anchor = y[pos].clone()
                bits(y[pos], anchor, f"{name}/{mode}/{n}", baseline=baseline)
                if trial == 6:
                    for t in [y] + ([v.grad for v in leaves] if train else []):
                        if t is None or not torch.isfinite(t).all():
                            raise ValueError(f"{name}/{mode}/{n} missing or nonfinite")
                    indices = [pos] if n == 1 else [pos, (pos + n // 2) % n]
                    spot_check(batch, w, y, indices, train)
                del y, batch, leaves
            result[key].append(statistics.median(times[2:]))
            peak = torch.tensor(torch.cuda.max_memory_allocated(device), device=device)
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
            result["peak_bytes"][key].append(peak.item())
            result["timings"][key].append(times[2:])
            result["warmup_s"][key].append(times[:2])
            if rank == 0:
                print(name, key, n, result[key][-1], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--baseline", action="store_true",
                        help="Exempt only the verifier control from bitwise equality")
    args = parser.parse_args()
    if int(os.environ.get("WORLD_SIZE", 0)) != 8 or not torch.cuda.is_available():
        raise RuntimeError("Run with torchrun on eight CUDA devices")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    dist.init_process_group("nccl", timeout=timedelta(minutes=15))
    try:
        path = args.submission.resolve(strict=True)
        sys.path.insert(0, str(path))
        spec = importlib.util.spec_from_file_location("backend", path / "backend.py")
        backend = importlib.util.module_from_spec(spec)
        sys.modules["backend"] = backend
        spec.loader.exec_module(backend)
        _, check_time = slowest(
            lambda: correctness(backend.build, device, args.seed, baseline=args.baseline), device
        )
        shapes = dict(SHAPES)
        shapes["heldout"] = random.Random(args.seed).choice(
            [(1536, 768, 128, 4), (2560, 1024, 128, 8), (2048, 768, 64, 4)])
        keys = MODES + ("skew",)
        result = {m: [] for m in keys}
        for field in ("timings", "peak_bytes"):
            result[field] = {m: [] for m in keys}
        result.update(seed=args.seed, baseline=args.baseline, shapes=shapes, tokens_per_rank=LENGTHS,
                      correctness_s=check_time, build_s={}, warmup_s={m: [] for m in keys})
        for i, (name, shape) in enumerate(shapes.items()):
            gc.collect()
            torch.cuda.empty_cache()
            benchmark(backend.build, name, shape, device, args.seed + 10000 * (i + 1),
                      result, baseline=args.baseline)
        benchmark(backend.build, "hotspot", SHAPES["qwen35"], device, args.seed + 50000,
                  result, baseline=args.baseline, skew=True)
        dist.barrier()
        if dist.get_rank() == 0:
            args.out.parent.mkdir(exist_ok=True, parents=True)
            args.out.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
