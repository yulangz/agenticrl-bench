"""Instrumentation installed in the local scheduler's actor RPC process."""
import hashlib
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist


def install():
    from areal.engine import megatron_engine as engine

    actor = engine.MegatronPPOActor
    variant = os.environ["EP_VARIANT"]
    state = {}
    pending = []
    native_update = actor.ppo_update
    native_train = actor.train_batch
    native_step = actor.optimizer_step

    from ep_witness import CandidateCall

    def train(self, input_, loss_fn, loss_weight_fn):
        def measure(*args, **kwargs):
            loss = loss_fn(*args, **kwargs)
            state["losses"].append(loss.detach().mean())
            return loss
        return native_train(self, input_, measure, loss_weight_fn)

    def step(self):
        torch.cuda.synchronize()
        state["pre_optimizer_s"] = time.perf_counter() - state["start"]
        grads = [p.main_grad for model in self.model for name, p in model.named_parameters()
                 if ".experts." in name and getattr(p, "main_grad", None) is not None]
        if not grads or any(g.dtype != torch.float32 for g in grads):
            raise RuntimeError("Expected FP32 Megatron expert main gradients")
        stats = native_step(self)
        state["grad_norm"] = stats["grad_norm"]
        if not stats["update_successful"]:
            raise RuntimeError("Megatron rejected optimizer update")
        return stats

    def samples(self):
        # Use routed experts so dense-only updates cannot satisfy this gate.
        return torch.cat([p.detach().view(-1)[:4096] for model in self.model
                          for name, p in model.named_parameters()
                          if ".experts." in name and p.requires_grad and p.numel()])

    def update(self, data=None, **kwargs):
        version = self.get_version()
        rank = dist.get_rank()
        fixture = Path(os.environ["EP_FIXTURE"]) / f"{version}-{rank}.pt"
        mode = os.environ["EP_MODE"]
        if mode == "replay":
            from areal.utils.data import RolloutGroup
            with torch.serialization.safe_globals([RolloutGroup]):
                data, kwargs = torch.load(fixture, map_location="cpu", weights_only=True)
        elif variant == "a2a" and version < 4:
            if pending:
                raise RuntimeError("Previous replay fixture was not flushed")
            pending.append((fixture, data, kwargs))
        dispatchers = sorted({type(m.token_dispatcher).__name__
                              for model in self.model for m in model.modules()
                              if getattr(m, "token_dispatcher", None) is not None})
        if ((variant == "a2a" and (not dispatchers or not all("AlltoAll" in d for d in dispatchers)))
                or (variant == "deepep" and (not dispatchers or not all("Flex" in d for d in dispatchers)))):
            raise RuntimeError(f"Unexpected MoE dispatchers {dispatchers}")
        if variant == "deepep":
            managers = {type(m.token_dispatcher._comm_manager).__name__
                        for model in self.model for m in model.modules()
                        if getattr(m, "token_dispatcher", None) is not None}
            if managers != {"_DeepepManager"}:
                raise RuntimeError(f"Expected native DeepEP manager, got {managers}")
        versions = set()
        generated = rows = 0
        for batch in data:
            v = batch["versions"][batch["input_token_loss_mask"].bool()]
            versions.update(v.unique().tolist())
            rows += batch["input_ids"].shape[0]
            generated += v.numel()
        if versions != {version} or not generated:
            raise RuntimeError(f"Rollout token versions {versions}, expected {version}")
        before = samples(self)
        initial_hash = hashlib.sha256(before.view(torch.uint8).cpu().numpy().tobytes()).hexdigest() if version == 0 else None
        state.clear()
        state["losses"] = []
        dist.barrier()
        torch.cuda.synchronize()
        state["start"] = time.perf_counter()
        witness = None
        if variant == "candidate":
            witness = CandidateCall("ep_train")
            witness.call(native_update, self, data, **kwargs)
            if not witness.seen:
                raise RuntimeError("No ep_train CUDA output during real PPO")
        else:
            native_update(self, data, **kwargs)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - state["start"]
        record = dict(rank=rank, initial_weight_hash=initial_hash, full_step_s=elapsed, pre_optimizer_s=state["pre_optimizer_s"],
                      loss=torch.stack(state["losses"]).mean().item(),
                      grad_norm=state["grad_norm"], rows=rows, generated_tokens=generated,
                      rollout_version=version, dispatchers=dispatchers,
                      candidate_train_seen=bool(witness and witness.seen),
                      weight_delta=(samples(self).float()-before.float()).abs().max().item(),
                      dp_rank=engine.mpu.get_data_parallel_rank())
        path = Path(os.environ["EP_RUN"]) / f"{version}-{rank}.json"
        path.write_text(json.dumps(record, allow_nan=False))

    def flush_fixture(self):
        path, data, kwargs = pending.pop()
        tmp = path.with_suffix(".part")
        torch.save((data, kwargs), tmp)
        tmp.replace(path)

    actor.flush_ep_fixture = flush_fixture
    actor.train_batch = train
    actor.optimizer_step = step
    actor.ppo_update = update


if __name__ == "__main__":
    install()
    from areal.infra.rpc.rpc_server import main
    main()
