# Run frozen-support-ppo

Use one CUDA GPU that supports BF16 with the pinned PyTorch CUDA 12.8 image.
The task requests one GPU in both the agent and verifier stages and leaves the GPU
model to the runner. H100 and H200 are suitable targets. The reference worker was
tested natively on one B300 with Qwen3-0.6B (reward 1.0, 1,508 MiB peak PyTorch
allocation). H100 and H200 have not been tested for this release.

From the repository root, on a machine with Docker and the NVIDIA Container
Toolkit, grade the reference worker using the separate verifier:

```bash
task=tasks/frozen-support-ppo
docker build -t frozen-ppo-verifier "$task/tests"
candidate="$(realpath "$task/solution/worker.py")"
out="$(mktemp -d)"
docker run --rm --gpus '"device=0"' --network none \
  -v "$candidate:/logs/artifacts/.frozen-support/worker.py:ro" \
  -v "$out:/logs/verifier" frozen-ppo-verifier bash /tests/test.sh
cat "$out/reward.json" "$out/check.log"
```

Set `candidate` to your own worker to grade a submission. The reference worker
should receive 1; the starting worker in `environment/app/local_ppo/worker.py`
should receive 0. The image build downloads the fixed model and dependencies.
Scoring runs offline.

For a full agent trial, use Harbor 0.23.0 with a GPU-capable backend. For
example, with Modal credentials and a compatible GPU available:

```bash
uvx --from harbor==0.23.0 harbor run -p tasks/frozen-support-ppo -a oracle -e modal -n 1
```

The native single-GPU verifier, Harbor task configuration and artifact handoff
have been validated. A full containerized Harbor trial has not been run.
