from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Request:
    prompt: tuple[int, ...]
    max_new_tokens: int
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    eos_token_id: int | None = None


@dataclass(frozen=True)
class Rollout:
    request: Request
    response: tuple[int, ...]
    old_logprobs: tuple[float, ...]
    support: tuple[tuple[int, ...], ...] | None = None


@dataclass(frozen=True)
class TrainingResult:
    loss: torch.Tensor
    logprobs: torch.Tensor
    old_logprobs: torch.Tensor
    ratio: torch.Tensor
    clipped: torch.Tensor
    loss_mask: torch.Tensor
