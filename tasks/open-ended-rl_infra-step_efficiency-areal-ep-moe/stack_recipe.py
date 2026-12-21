"""Select SM103 when rebuilding training extensions in the pinned SGLang recipe."""
import sys
from pathlib import Path


def recipe(path):
    original = path.read_text()
    start = original.index("FROM ${SGLANG_BASE_IMAGE} AS sglang-deps")
    result = "ARG SGLANG_BASE_IMAGE=lmsysorg/sglang:v0.5.20-cu130-runtime\n" + original[start:]
    result = result[:result.index("FROM sglang-inference AS sglang-inference-local")]
    for old, new in (
        ('TORCH_CUDA_ARCH_LIST="8.0 8.9 9.0 9.0a"', 'TORCH_CUDA_ARCH_LIST="10.3"'),
        ('TORCH_CUDA_ARCH_LIST="9.0 9.0a"', 'TORCH_CUDA_ARCH_LIST="10.3"'),
        ('NVTE_CUDA_ARCHS="80;89;90"', 'NVTE_CUDA_ARCHS="103"'),
    ):
        if result.count(old) != 1:
            raise ValueError(f"Unexpected upstream architecture setting {old}")
        result = result.replace(old, new)
    return result


if __name__ == "__main__":
    sys.stdout.write(recipe(Path(sys.argv[1])))
