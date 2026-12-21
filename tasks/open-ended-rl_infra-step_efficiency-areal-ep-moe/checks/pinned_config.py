"""Compose each control with the actual pinned AReaL experiment YAML (CPU)."""
import argparse
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "environment/app/rl"))
from run import config_overrides


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("areal_archive", type=Path)
    parser.add_argument("--structured", action="store_true",
                        help="also run the actual AReaL config loader (requires its CPU dependencies)")
    args = parser.parse_args()
    if args.structured:
        sys.path.insert(0, str(args.areal_archive.resolve()))
        from areal.api.cli_args import load_expr_config
        from examples.multi_turn_math.config import MultiTurnGRPOConfig
    directory = args.areal_archive.resolve() / "examples/cpu_staged_offload"
    for variant in ("a2a", "deepep", "candidate"):
        for context in (8192, 16384):
            values = SimpleNamespace(variant=variant, steps=4, context=context, seed=17)
            GlobalHydra.instance().clear()
            with initialize_config_dir(config_dir=str(directory), version_base=None):
                cfg = compose(config_name="dapo-math_grpo_qwen3_5_cpu_staged",
                              overrides=config_overrides(values, Path("/tmp/ep-cfg")))
            OmegaConf.resolve(cfg)
            assert cfg.actor.megatron.cpu_staged_offload.enabled and cfg.actor.weight_update_mode == "awex"
            assert cfg.actor.megatron.moe_token_dispatcher_type == ("flex" if variant == "deepep" else "alltoall")
            if args.structured:
                with tempfile.TemporaryDirectory() as work:
                    resolved, _ = load_expr_config(
                        ["--config", str(directory / "dapo-math_grpo_qwen3_5_cpu_staged.yaml"),
                         *config_overrides(values, Path(work))], MultiTurnGRPOConfig)
                    assert resolved.actor.megatron.moe_token_dispatcher_type == cfg.actor.megatron.moe_token_dispatcher_type
            assert cfg.actor.scheduling_spec[0].cmd == "python -m ep_worker"
            assert cfg.actor.grad_reduce_dtype == cfg.actor.megatron.main_grads_dtype == "float32"
            assert cfg.sglang.ep_size == cfg.sglang.dp_size == 8 and cfg.sglang.enable_dp_attention
            assert cfg.actor.path == cfg.sglang.model_path == cfg.tokenizer_path == "/opt/model"
            assert cfg.train_dataset.batch_size * cfg.gconfig.n_samples == 512
            assert cfg.sglang.context_length == context and cfg.gconfig.max_tokens == context - 1
    print("Six pinned Hydra compositions passed")


if __name__ == "__main__":
    main()
