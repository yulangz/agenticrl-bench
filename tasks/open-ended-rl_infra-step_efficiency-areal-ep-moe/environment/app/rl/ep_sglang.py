"""Collect one AWEX receipt per reader and one forward witness per active version."""
import json
import os
import runpy
import sys
from pathlib import Path


def scheduler_process(*args, **kwargs):
    from areal.engine.awex.plugins.sglang_plugin import AwexSchedulerPlugin, awex_run_scheduler_process

    original_bind = AwexSchedulerPlugin.bind
    original_queue = AwexSchedulerPlugin.process_awex_queue

    def snapshot(plugin):
        # Sample the live SGLang routed-expert shards after native installation.
        import torch
        model = plugin._scheduler.tp_worker.model_runner.model
        with torch.no_grad():
            shards = [p.detach().view(-1)[:4096] for name, p in model.named_parameters()
                      if ".experts." in name and p.dtype == torch.bfloat16 and p.is_contiguous()]
            if not shards:
                raise RuntimeError("No BF16 routed-expert weights in inference model")
            return torch.cat(shards).cpu()

    def emit(plugin, kind, **fields):
        version = plugin._version
        gpu = plugin._physical_gpu_id()
        path = Path(os.environ["EP_RUN"]) / f"{kind}-{version}-{gpu}.json"
        path.write_text(json.dumps(dict(version=version, gpu=gpu, pid=os.getpid(), **fields)))

    def process(plugin, *a, **kw):
        prev = plugin._version
        result = original_queue(plugin, *a, **kw)
        if plugin._version != prev:
            updated = snapshot(plugin)
            previous = plugin._ep_weight_sample
            delta = (updated.float() - previous.float()).abs().max().item()
            if not 0 < delta < float("inf"):
                raise RuntimeError("AWEX reader has no sampled expert weight change")
            plugin._ep_weight_sample = updated
            emit(plugin, "received", weight_delta=delta)
        return result

    def bind(plugin):
        plugin._ep_weight_sample = None
        result = original_bind(plugin)
        scheduler = plugin._scheduler
        original_run = scheduler.run_batch
        from ep_witness import CandidateCall
        witness = CandidateCall("ep_infer") if os.environ["EP_VARIANT"] == "candidate" else None
        last = None

        def forward(batch, *a, **kw):
            nonlocal last
            if plugin._ep_weight_sample is None:
                plugin._ep_weight_sample = snapshot(plugin)
            if witness and not witness.seen and len(batch.reqs):
                output = witness.call(original_run, batch, *a, **kw)
                if witness.seen:
                    emit(plugin, "candidate-infer")
            else:
                output = original_run(batch, *a, **kw)
            if last != plugin._version and len(batch.reqs):
                emit(plugin, "used")
                last = plugin._version
            return output

        scheduler.run_batch = forward
        return result

    AwexSchedulerPlugin.process_awex_queue = process
    AwexSchedulerPlugin.bind = bind
    return awex_run_scheduler_process(*args, **kwargs)


def main():
    from areal.engine.sglang_model_patches import apply_model_patches
    apply_model_patches(sys.argv[1:])
    from sglang.srt.entrypoints import http_server
    from ep_sglang import scheduler_process as worker_entry

    launch = http_server.launch_server

    def launch_observed(*args, **kwargs):
        kwargs["run_scheduler_process_func"] = worker_entry
        return launch(*args, **kwargs)

    http_server.launch_server = launch_observed
    runpy.run_module("areal.engine.awex.plugins.sglang_plugin", run_name="__main__")


if __name__ == "__main__":
    main()
