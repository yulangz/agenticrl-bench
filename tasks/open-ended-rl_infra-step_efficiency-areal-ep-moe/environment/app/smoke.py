"""Public development exercise. Run under torchrun on eight GPUs."""
import importlib
import os
import sys
import torch
import torch.distributed as dist

rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
dev = torch.device("cuda", rank)
dist.init_process_group("nccl")
try:
    sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else "/app/submission")
    torch.manual_seed(100 + rank)
    h, i, e, k = 2048, 512, 256, 8
    op = importlib.import_module("backend").build(
        group=dist.group.WORLD, hidden=h, intermediate=i, experts=e, topk=k,
        device=dev, dtype=torch.bfloat16)
    def make(*s):
        return (torch.randn(s, device=dev, dtype=torch.bfloat16) / s[-1] ** .5).requires_grad_()
    a, b = make(e//8, 2*i, h), make(e//8, h, i)
    for n in (1, 127, 4096):
        x = make(n, h)
        ids = torch.rand(n, e, device=dev).topk(k).indices
        p = torch.randn(n, k, device=dev).softmax(1).requires_grad_()
        a.grad = b.grad = None
        y = op(x, ids, p, a, b, mode="train")
        y.backward(torch.randn_like(y))
        for t in (x, p, a, b):
            if t.grad is None or not torch.isfinite(t.grad).all():
                raise RuntimeError("missing or nonfinite gradient")
        with torch.no_grad():
            for mode in ("decode", "prefill"):
                v = op(x, ids, p, a, b, mode=mode)
                if not torch.equal(v.view(torch.int16), y.view(torch.int16)):
                    raise RuntimeError("inconsistent BF16 output")
        if rank == 0:
            print(f"{n} tokens/rank passed")
finally:
    dist.destroy_process_group()
