import importlib.util
import json
from importlib.metadata import version
from pathlib import Path

import sys
sys.path.insert(0, "/opt/areal")

import torch

if torch.cuda.device_count() != 8:
    raise RuntimeError("Expected eight visible GPUs")
for rank in range(8):
    if torch.cuda.get_device_capability(rank) != (10, 3):
        raise RuntimeError("Expected SM103")
    if any(not torch.cuda.can_device_access_peer(rank, other)
           for other in range(8) if rank != other):
        raise RuntimeError("Requires a fully connected peer-access domain")

for package, expected in {"megatron-core": "0.19.0", "megatron-bridge": "0.6.0",
                          "awex": "0.9.0", "sglang": "0.5.20"}.items():
    if version(package) != expected:
        raise RuntimeError(f"Expected {package}=={expected}, got {version(package)}")
if not hasattr(torch.nn.functional, "grouped_mm"):
    raise RuntimeError("Layer control requires autograd-enabled grouped_mm")
for module in ("areal", "megatron.core", "sglang", "awex", "deep_ep", "ray"):
    if importlib.util.find_spec(module) is None:
        raise RuntimeError(f"Missing dependency: {module}")
p = Path("/opt/model")
index = json.loads((p / "model.safetensors.index.json").read_text())
if not index["weight_map"] or not all((p / name).is_file()
                                      for name in set(index["weight_map"].values())):
    raise RuntimeError("Model snapshot is incomplete")
if not any(Path("/opt/data/data").glob("*.parquet")):
    raise RuntimeError("Expected DAPO parquet under /opt/data/data")
