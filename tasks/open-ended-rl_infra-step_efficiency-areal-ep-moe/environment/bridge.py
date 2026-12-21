"""Make explicit flex + DeepEP available to the control arm on the pinned main."""
from pathlib import Path
import sys

root = Path(sys.argv[1]) / "areal"
for name, before, after in [
    ("api/cli_args.py", 'if self.moe_enable_deepep and self.bridge_type == "megatron-bridge":',
     'if self.moe_enable_deepep and self.bridge_type == "megatron-bridge" and self.moe_token_dispatcher_type != "flex":'),
    ("models/mcore/registry.py", "if mcore_config.moe_enable_deepep:",
     'if mcore_config.moe_enable_deepep and mcore_config.moe_token_dispatcher_type != "flex":'),
    ("models/mcore/registry.py", 'provider.moe_token_dispatcher_type = "alltoall"',
     'provider.moe_token_dispatcher_type = "flex" if mcore_config.moe_enable_deepep else "alltoall"\n        provider.moe_enable_deepep = mcore_config.moe_enable_deepep'),
    ("models/mcore/registry.py", "tf_config.moe_token_dispatcher_type = provider.moe_token_dispatcher_type",
     "tf_config.moe_token_dispatcher_type = provider.moe_token_dispatcher_type\n        tf_config.moe_enable_deepep = provider.moe_enable_deepep"),
]:
    path = root / name
    code = path.read_text()
    if code.count(before) != 1:
        raise RuntimeError(f"unexpected AReaL source in {name}")
    if before.startswith("provider."):
        start = code.index('        logger.warning(\n            "Ignoring mcore_config.moe_token_dispatcher_type')
        code = code[:start] + "        " + code[code.index(before, start):]
    updated = code.replace(before, after)
    compile(updated, name, "exec")
    path.write_text(updated)
