"""Single-node AReaL online GRPO and fixed actor-input PPO replay."""
import argparse
import copy
import json
import os
import secrets
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path("/opt/areal")


def summarize(run, step, receipts, online):
    ranks = [json.loads((run / f"{step}-{r}.json").read_text()) for r in range(8)]
    heads = {r["dp_rank"]: r for r in ranks}
    if len(heads) != 4 or sum(r["rows"] for r in heads.values()) != 512:
        raise RuntimeError("Expected 32 prompts x 16 completions across four DP shards")
    row = {k: max(r[k] for r in ranks)
           for k in ("pre_optimizer_s", "full_step_s", "weight_delta", "grad_norm")}
    if min(row.values()) <= 0:
        raise RuntimeError(f"Missing training evidence {row}")
    row.update(step=step, loss=sum(r["loss"] for r in ranks)/8,
               generated_tokens=sum(r["generated_tokens"] for r in heads.values()),
               rollout_version=step, rank_records=ranks)
    if online:
        if set(receipts.get(step + 1, {})) != set(range(8)):
            raise RuntimeError(f"Incomplete AWEX reader receipts at {step+1}: {receipts}")
        row.update(awex_version=step+1, awex_gpu_ids=sorted(receipts[step+1]),
                   reader_weight_deltas=[receipts[step+1][gpu] for gpu in range(8)])
    return row


def config_overrides(args, run):
    overrides = [
        f"cluster.fileroot={run}", f"trial_name=ep-{run.name}", f"seed={args.seed}",
        f"total_train_steps={args.steps}", "total_train_epochs=100",
        "actor.path=/opt/model", "train_dataset.path=/opt/data", "train_dataset.batch_size=32",
        "train_dataset.max_length=2048", "gconfig.n_samples=16",
        f"sglang.context_length={args.context}", f"gconfig.max_tokens={args.context-1}",
        f"gconfig.max_new_tokens={args.context-1}", f"actor.mb_spec.max_tokens_per_mb={args.context}",
        "actor.optimizer.warmup_steps=0", "rollout.max_head_offpolicyness=0",
        "rollout.max_concurrent_rollouts=32", "rollout.queue_size=512",
        "memory_profiler.profile_steps=[]", "rollout.backend=sglang:d1t8p1",
        "+sglang.dp_size=8", "+sglang.ep_size=8", "+sglang.enable_dp_attention=true",
        "actor.scheduling_spec.0.cmd=python -m ep_worker",
        "allocation_mode='megatron[actor]:(attn:d4p1t2c1|ffn:d1e8)|sglang[rollout]:d1t8p1'",
    ]
    if args.variant == "deepep":
        overrides.extend(["actor.megatron.moe_token_dispatcher_type=flex",
                          "+actor.megatron.moe_enable_deepep=true"])
    return overrides


def launch(args, run, fixture):
    from areal import PPOTrainer
    from areal.api.cli_args import load_expr_config
    from areal.dataset.dapo_math_17k import get_dapo_math_17k_rl_dataset
    from areal.utils.hf_utils import load_hf_tokenizer
    from examples.multi_turn_math.config import MultiTurnGRPOConfig

    path = ROOT / "examples/cpu_staged_offload/dapo-math_grpo_qwen3_5_cpu_staged.yaml"
    os.environ.setdefault("AREAL_PROXY_ADMIN_API_KEY", secrets.token_urlsafe(32))
    cfg, _ = load_expr_config(["--config", str(path), *config_overrides(args, run)], MultiTurnGRPOConfig)
    # Explicitly propagate to scheduler children even under a filtered environment.
    cfg.actor.scheduling_spec[0].env_vars.update({
        key: os.environ[key] for key in ("EP_RUN", "EP_FIXTURE", "EP_MODE", "EP_VARIANT", "PYTHONPATH")
    })
    if args.variant == "candidate":
        env = cfg.actor.scheduling_spec[0].env_vars
        env["PYTHONPATH"] = "/app/submission" + os.pathsep + env["PYTHONPATH"]
    cfg.rollout.scheduling_spec = copy.deepcopy(cfg.rollout.scheduling_spec)
    cfg.rollout.scheduling_spec[0].cmd = "python -m ep_rollout"
    cfg.rollout.scheduling_spec[0].env_vars.update(cfg.actor.scheduling_spec[0].env_vars)
    tokenizer = load_hf_tokenizer(cfg.tokenizer_path)
    dataset = get_dapo_math_17k_rl_dataset("/opt/data", "train", tokenizer, cfg.train_dataset.max_length)
    times = []
    with PPOTrainer(cfg, train_dataset=dataset, valid_dataset=None) as trainer:
        if args.mode == "online":
            interval_start = None
            prepare = trainer.actor.prepare_batch
            publish = trainer._update_weights_and_publish_version

            def prepare_timed(*a, **kw):
                nonlocal interval_start
                if interval_start is None:
                    interval_start = time.perf_counter()
                return prepare(*a, **kw)

            def publish_timed(*a, **kw):
                nonlocal interval_start
                publish(*a, **kw)
                finished = time.perf_counter()
                times.append(finished - interval_start)
                interval_start = finished
                if args.variant == "a2a" and len(times) <= 4:
                    trainer.actor._custom_function_call("flush_ep_fixture", rpc_meta={"broadcast": False})
                    interval_start = time.perf_counter()

            trainer.actor.prepare_batch = prepare_timed
            trainer._update_weights_and_publish_version = publish_timed
            trainer.train(workflow="areal.workflow.openai.math_agent.MathAgent",
                          workflow_kwargs=dict(temperature=cfg.gconfig.temperature,
                                               top_p=cfg.gconfig.top_p,
                                               max_completion_tokens=cfg.gconfig.max_new_tokens))
            # Validate the last installed version with one real post-training token.
            import requests
            server = trainer.rollout.server_infos[0]
            probe = requests.post(f"http://{server.host}:{server.port}/generate", json={
                "input_ids": tokenizer.encode("What is 1+1?"),
                "sampling_params": {"temperature": 0, "max_new_tokens": 1, "ignore_eos": True},
                "return_logprob": True,
            }, timeout=120)
            probe.raise_for_status()
            if probe.json()["meta_info"]["completion_tokens"] != 1:
                raise RuntimeError("Final AWEX generation probe returned no token")
        else:
            trainer.rollout.pause()
            trainer.rollout.pause_generation_sync()
            for tag in ("kv_cache", "weights", "cuda_graph"):
                trainer.rollout.offload(tags=[tag])
            trainer.actor.onload()
            for i in range(args.steps):
                trainer.actor.set_version(i)
                trainer.actor._custom_function_call("ppo_update", rpc_meta={"broadcast": True})
                trainer.actor.step_lr_scheduler()
                trainer.actor.export_stats()

    receipts = {}
    used = {}
    if args.mode == "online":
        for path in run.glob("received-*.json"):
            receipt = json.loads(path.read_text())
            receipts.setdefault(receipt["version"], {})[receipt["gpu"]] = receipt["weight_delta"]
        for path in run.glob("used-*.json"):
            event = json.loads(path.read_text())
            used.setdefault(event["version"], set()).add(event["gpu"])
        for version in range(args.steps+1):
            if not used.get(version):
                raise RuntimeError(f"No nonempty SGLang forward at installed version {version}")
    records = [summarize(run, i, receipts, args.mode == "online") for i in range(args.steps)]
    if args.variant == "candidate" and args.mode == "online":
        observed = sorted({json.loads(path.read_text())["gpu"]
                           for path in run.glob("candidate-infer-*.json")})
        if observed != list(range(8)):
            raise RuntimeError("No ep_infer CUDA output during nonempty SGLang forward")
        for row in records:
            row["candidate_infer_gpus"] = observed
    for row, elapsed in zip(records if args.mode == "online" else [], times, strict=True):
        row["online_step_s"] = elapsed
        row["next_version_used"] = row["awex_version"]
        row["next_forward_gpus"] = sorted(used[row["awex_version"]])
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=["a2a", "deepep", "candidate"], required=True)
    p.add_argument("--context", type=int, choices=[8192, 16384], required=True)
    p.add_argument("--mode", choices=["online", "replay"], required=True)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.steps < 1:
        p.error("steps must be positive")
    if "EP_DRIVER_CHILD" not in os.environ:
        dirs = [HERE, ROOT]
        env = dict(os.environ, EP_DRIVER_CHILD="1", PYTHONPATH=os.pathsep.join(
            [str(d) for d in dirs] + [s for s in os.environ.get("PYTHONPATH","").split(os.pathsep)
                                      if s and Path(s).resolve() != Path("/app/submission")]))
        os.execve(sys.executable, [sys.executable, __file__, *sys.argv[1:]], env)
    run = Path(tempfile.mkdtemp(prefix="ep-areal-"))
    base = Path(os.environ.get("EP_REPLAY_ROOT", "/tmp/areal-ep-replay")) / str(args.context) / str(args.seed)
    manifest = base / "manifest.json"
    capturing = args.variant == "a2a" and args.mode == "online"
    if capturing:
        base.mkdir(parents=True, exist_ok=True)
        fixture = Path(tempfile.mkdtemp(dir=base))
    elif args.mode == "replay":
        meta = json.loads(manifest.read_text())
        if meta["steps"] < args.steps:
            p.error("capture more online A2A steps before replay")
        fixture = Path(meta["path"])
    else:
        fixture = run
    os.environ.update(EP_VARIANT=args.variant, EP_MODE=args.mode, EP_RUN=str(run), EP_FIXTURE=str(fixture))
    records = launch(args, run, fixture)
    if capturing:
        tmp = fixture / "manifest.tmp"
        tmp.write_text(json.dumps(dict(path=str(fixture), steps=min(4, args.steps))))
        tmp.replace(manifest)
        base.parent.chmod(0o755)
        base.chmod(0o755)
        fixture.chmod(0o755)
        manifest.chmod(0o644)
        for path in fixture.glob("*.pt"):
            path.chmod(0o644)
    result = dict(vars(args), records=records, run_dir=str(run), fixture_dir=str(fixture))
    result.pop("out")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=args.out.parent, delete=False) as f:
        json.dump(result, f, allow_nan=False)
    os.replace(f.name, args.out)


if __name__ == "__main__":
    main()
