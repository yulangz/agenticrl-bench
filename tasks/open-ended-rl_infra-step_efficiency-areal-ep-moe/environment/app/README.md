# Development contract

In `submission/backend.py` export

```python
op = build(group=group, hidden=H, intermediate=I, experts=E, topk=K,
           device=device, dtype=torch.bfloat16)
y = op(x, ids, prob, w1, w2, mode=mode)
```

The group contains eight ranks. Rank r owns global experts [r E/8, (r+1) E/8).
Local x and y are [T,H] BF16. T is local and may be zero. ids is [T,K] int64
with distinct global IDs per row. prob is [T,K] FP32 supplied by the caller,
including possible zeros. Use the values as given. w1 is [E/8,2I,H] BF16,
gate then up, and w2 is [E/8,H,I] BF16. There are no biases. For a token x
and selected expert j, split w1[j] @ x into g,u, compute w2[j] @ (silu(g)*u),
multiply by its probability and sum over K. Preserve the caller's order.
The upstream derivative is BF16. Support standard PyTorch backward in train
mode and disabled gradients in prefill and decode. The global objective sums
across ranks. Return explicit zero gradients for unused experts.

Development shapes (H,I,E,K) include (2048,512,256,8), (3072,1024,256,8)
and (2048,1536,64,4). Also support H from 128 to 3072 and I from 128 to
1536 in multiples of 128, E in {16,32,64,128,256}, K in {2,4,8}.
An independent set uses different combinations and seeds.

```bash
cd /app
python check.py
torchrun --standalone --nproc-per-node=8 smoke.py /app/submission
python rl/run.py --variant a2a --context 8192 --mode online --steps 2 --seed 7 --out /tmp/control.json
python rl/run.py --variant candidate --context 8192 --mode replay --steps 2 --seed 7 --out /tmp/replay.json
python rl/run.py --variant candidate --context 8192 --mode online --steps 2 --seed 7 --out /tmp/live.json
```

The candidate framework workers start with /app/submission on PYTHONPATH.
Use sitecustomize.py to install scoped adapter hooks in the relevant processes.
Preserve framework entry points and lifecycle. Inspect /opt/areal and rl/README.md.
Only source formats listed in transfer.py are collected, up to 64 MiB total.
No symlinks. Dependencies, compiler outputs and caches must be reproducible
from the provided offline stack. Developer runs do not count as measurements.
