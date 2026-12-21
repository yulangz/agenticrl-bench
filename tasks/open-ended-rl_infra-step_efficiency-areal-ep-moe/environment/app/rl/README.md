# AReaL EP benchmark driver

Run inside the pinned AReaL environment with all eight GPUs visible, numeric CUDA device IDs, local model and DAPO data mounted at /opt/model and /opt/data. Start each variant in a fresh process. For each context and seed, run the A2A online arm first.

```sh
python /app/rl/run.py --variant a2a --context 8192 --mode online --steps 10 --seed 1 --out /tmp/a2a-online.json
python /app/rl/run.py --variant deepep --context 8192 --mode replay --steps 4 --seed 1 --out /tmp/deepep-replay.json
```

Repeat at 16384. All variants accept both modes. A successful A2A online run atomically publishes the current fixture directory in `/tmp/areal-ep-replay/{context}/{seed}/manifest.json`. Each file contains one rank's actual post-advantage PPO input for that step, including old policy log probabilities, rewards, advantages and masks. Replay reads up to the first four captured steps, initializes from the same model, advances the native optimizer and LR schedule, and keeps SGLang offloaded throughout training. Keep the fixture volume mounted across processes.

The result contains one record per update. Times are seconds. The maximum across eight synchronized worker wall clocks is reported for PPO entry to optimizer entry and PPO entry to return. The loss diagnostic averages native microbatch loss scalars. Weight delta is the maximum absolute change over a sample from each trainable routed-expert parameter. Per-rank evidence is retained. The first interval starts at batch collection. Subsequent intervals run from publication to publication, including rollout restoration, asynchronous admission, generation and PPO. Fixture writes and the last one-token generation probe are outside this interval.

AWEX receipts are emitted by the SGLang scheduler processes after native reader completion and a measured change in sampled BF16 expert weights. Each online row retains all eight deltas and the GPUs seen in the next nonempty forward. The driver also checks that a nonempty inference forward ran with each installed version and verifies the per-token version field on training data. A missing witness or invalid number terminates the run. The retained run directory contains per-rank evidence and native logs.

The image build enables explicit Bridge flex + DeepEP configuration. The driver sets both options and verifies the model's constructed dispatcher classes on every rank.

Candidate integration must define top-level Python functions `ep_train` and `ep_infer` in `/app/submission/backend.py` as the actual MoE entry points in Megatron and SGLang. Each returns the routed layer output as a CUDA tensor. Their arguments are implementation-defined. A profile callback observes the first nonempty tensor return from those exact functions during each PPO update on each rank and a nonempty SGLang batch on each GPU. Expose the Python entry in at least one real eager inference batch. Once witnessed, subsequent calls use normal execution. The result includes per-update `candidate_train_seen` in each worker record and `candidate_infer_gpus` in online records. These are execution witnesses. Correctness checks and code inspection still matter for distinguishing a genuine implementation from a wrapper delegating its work.

The native v1 AWEX path performs tagged memory release and explicit actor onload/offload. The inherited `enable_offload: false` controls the separate generic offload path. The local scheduler cyclically allocates devices. Eight one-device actor workers followed by one eight-device rollout server share the same node. Staleness zero permits a full batch at the current version and prevents admitting the next batch before publication.
