"""Exercise the public control and the independent operator oracle without GPUs."""
import sys
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/"tests"), str(root/"environment/app/control")]
import backend
import layer


def worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=8)
    try:
        layer.correctness(backend.build, torch.device("cpu"), 234)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        mp.start_processes(worker, ("file://" + folder + "/init",), nprocs=8, start_method="fork")
    print("EP8 CPU control and FP64 oracle passed")
