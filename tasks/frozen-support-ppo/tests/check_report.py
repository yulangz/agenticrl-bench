"""Require a complete final measurement in addition to a successful process."""
import json
import sys
from pathlib import Path


def main():
    path = Path(sys.argv[1])
    with path.open("rb") as report:
        report.seek(max(0, path.stat().st_size - 4096))
        lines = [line for line in report.read().splitlines() if line.strip()]
    if not lines:
        raise ValueError("No final verifier report")
    result = json.loads(lines[-1])
    device = result["gpu"]
    valid = (
        result["reward"] == 1.0
        and device["gpus"] == 1
        and device["response_tokens"] > 0
        and device["optimizer_steps"] == 4
        and device["peak_allocated_mib"] > 0
    )
    if not valid:
        raise ValueError("Incomplete final verifier report")


if __name__ == "__main__":
    main()
