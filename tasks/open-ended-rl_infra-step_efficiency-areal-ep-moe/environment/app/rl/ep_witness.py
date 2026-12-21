"""Observe the first real return from a submission's Python MoE entry point."""
import importlib
import sys
from pathlib import Path


class CandidateCall:
    def __init__(self, name):
        backend = importlib.import_module("backend")
        path = Path("/app/submission/backend.py").resolve(strict=True)
        entry = getattr(backend, name)
        if Path(entry.__code__.co_filename).resolve() != path:
            raise RuntimeError(f"{name} must be defined in {path}")
        self.code = entry.__code__
        self.seen = False

    def call(self, function, *args, **kwargs):
        if self.seen:
            return function(*args, **kwargs)

        import torch
        previous = sys.getprofile()

        def observe(frame, event, value):
            if event == "return" and frame.f_code is self.code:
                if isinstance(value, torch.Tensor) and value.is_cuda and value.numel() > 0:
                    self.seen = True
                    sys.setprofile(previous)

        sys.setprofile(observe)
        try:
            return function(*args, **kwargs)
        finally:
            sys.setprofile(previous)
