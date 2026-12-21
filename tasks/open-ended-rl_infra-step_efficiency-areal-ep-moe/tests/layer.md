# EP8 routed layer evaluation

Run from the verifier directory on one node with eight visible GPUs.

```sh
torchrun --standalone --nproc-per-node=8 layer.py --submission /app/submission --out /tmp/layer.json --seed 42
```

For the public control run, use the verifier-only flag.

```sh
torchrun --standalone --nproc-per-node=8 layer.py --submission /app/control --baseline --out /tmp/control.json --seed 42
```

The verifier supplies `--baseline` only for the public control. This waives the forward bitwise equality gate. Both runs execute the same calls, FP64 comparisons, gradient checks, workload shapes, warmups, and timed trials. The submission must pass every bitwise check. The JSON field `baseline` records which policy applied.

Run each implementation in a fresh process group with the same seed. Only consume a result from a successful run. A failed check raises an exception and the launcher must exit nonzero.

## Submission contract

The evaluator imports `backend.py` from the supplied directory and calls

```python
op = build(group=group, hidden=H, intermediate=I, experts=E, topk=K,
           device=device, dtype=torch.bfloat16)
y = op(x, ids, prob, w1, w2, mode=mode)
```

Each rank owns a distinct batch of T tokens. The group is the eight-rank world. Rank r owns consecutive global experts starting at r E/8. No bias, shared expert, router, residual or additional normalization is included. All operands live on the local GPU.

| Tensor | Shape | Type |
|---|---|---|
| x, y, upstream dy | T × H | BF16 |
| ids | T × K | int64, distinct global expert IDs within each row |
| prob | T × K | FP32, use as supplied |
| w1 | E/8 × 2I × H | BF16, gate rows then up rows |
| w2 | E/8 × H × I | BF16 |

For each selected expert, multiply its first matrix by the token, split into gate and up, then compute `w2 @ (silu(gate) * up)`. Weight each result by its probability and sum over K in the original token order. In `train`, standard PyTorch backward must propagate to x, prob and both local weight shards. The objective sums the contributions of all ranks. Do not average expert gradients across ranks. Zero contributions require explicit zero gradients. Both `prefill` and `decode` run with gradients disabled. Inputs must remain unchanged.

## Correctness

Small cases use (H, I, E, K) of (128, 128, 16, 2) and (256, 128, 32, 4). They cover irregular counts, zero coefficients, concentrated routes, unused experts, ranks with no incoming expert work, and a rank with no local tokens that can still receive remote work. A separate CPU FP64 computation reconstructs the global batches and weight shards. The evaluator compares y, dx, dprob, dw1 and dw2 with this reference, including two fresh forward/backward calls without clearing accumulated gradients.

For each nonzero reference tensor, the error L2 norm divided by the reference L2 norm must be at most 0.035. The maximum absolute error divided by the maximum absolute reference value must be at most 0.06. A zero reference tensor or unused expert requires exact zero. Nonfinite values fail. For submissions, BF16 output bits must agree across repeats, modes and reversed rows packed with unrelated tokens. This includes the sign of zero. The comparison applies to forward outputs. Backward accuracy uses the numerical checks above.

The small correctness suite runs before timing and is reported under `correctness_s`. Timed-shape comparisons run after the synchronized measurement. Neither contributes to the latency arrays. The verifier selects the evaluation seed separately from the example command.

## Workloads and timing

| Routed configuration | H | I | E | K |
|---|---:|---:|---:|---:|
| [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json) | 2048 | 512 | 256 | 8 |
| [Qwen3.5-122B-A10B](https://huggingface.co/Qwen/Qwen3.5-122B-A10B/blob/main/config.json) | 3072 | 1024 | 256 | 8 |
| [GLM-4.7-Flash](https://huggingface.co/zai-org/GLM-4.7-Flash/blob/main/config.json) | 2048 | 1536 | 64 | 4 |
| Seeded held-out case | See result | See result | See result | See result |

Each shape uses the following **per-rank** token counts. K in this list denotes 1024 tokens.

- Decode uses 1, 8, 32, 64, 128 and 256.
- Prefill uses 1K, 4K, 8K, 16K, 32K and 64K.
- Train adds 128K to the prefill list.

Every trial generates fresh inputs outside the timer. One fixed token per rank moves across batch positions to check exact agreement over lengths and modes. On the last trial the evaluator checks finiteness, recomputes the fixed token and a second row when available using local FP64 expert contributions summed across ranks, and checks dx and dprob for training. Full weight gradient accuracy is evaluated on the small cases.

Each invocation starts after device synchronization and a rank barrier. Wall time includes dispatch, communication, computation, combination and device synchronization. Training also includes backward. Input generation, gradient clearing, validation and timing reductions are outside the interval. The evaluator takes the maximum elapsed seconds across ranks for each trial, then the median of five measured trials after two warmups. Build time and warmup samples are reported separately. These include any compilation performed there. Compilation during measured calls remains in the score.

Rank zero writes JSON with `train`, `prefill` and `decode` arrays of seconds in shape order, then ascending length within each shape. The shape order is the table order. The arrays have 28, 24 and 24 entries respectively. Additional fields record the seed, exact shapes, lengths, correctness time, build times and warmups.

After warming the same operator, the verifier modifies both weight shards in
place, recomputes the FP64 forward and gradients, and checks train, prefill and
decode again. The two skew cases use the first configuration with one quarter
of 8K or 32K tokens per rank routed to one expert shard.
