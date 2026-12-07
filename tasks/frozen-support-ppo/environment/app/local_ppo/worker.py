"""Local rollout and PPO worker used by the single-device launcher."""
from collections.abc import Callable, Sequence

import torch

from .contracts import Request, Rollout, TrainingResult
from .objective import ppo_actor_loss_fn


def sampling_distribution(logits: torch.Tensor, request: Request):
    """Compute the sampler's sorted token IDs and normalized log-probabilities."""
    values, ids = (logits.float() / request.temperature).sort(
        descending=True, stable=True
    )
    if request.top_k:
        values = values[:request.top_k]
        ids = ids[:request.top_k]
    if request.top_p < 1.0:
        probabilities = values.softmax(dim=-1)
        keep = probabilities.cumsum(dim=-1) - probabilities <= request.top_p
        values = values[keep]
        ids = ids[keep]
    return ids, values.log_softmax(dim=-1)


@torch.no_grad()
def decode(
    request: Request,
    next_logits: Callable[[tuple[int, ...]], torch.Tensor],
    generator: torch.Generator,
    *,
    sampling_mask_transfer: bool = False,
) -> Rollout:
    response = []
    old_logprobs = []
    for _ in range(request.max_new_tokens):
        logits = next_logits(request.prompt + tuple(response))
        ids, logprobs = sampling_distribution(logits, request)
        draw = torch.multinomial(logprobs.exp(), 1, generator=generator).item()
        token = ids[draw].item()
        response.append(token)
        old_logprobs.append(logprobs[draw].item())
        if token == request.eos_token_id:
            break
    return Rollout(request, tuple(response), tuple(old_logprobs))


def ppo(
    rollouts: Sequence[Rollout],
    logits: torch.Tensor,
    advantages: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    eps_clip: float = 0.2,
    sampling_mask_transfer: bool = False,
) -> TrainingResult:
    """Apply clipped PPO to a padded minibatch of teacher-forced response logits."""
    tokens = torch.zeros_like(loss_mask, dtype=torch.long)
    old_logprobs = logits.new_zeros(loss_mask.shape, dtype=torch.float32)
    for row, rollout in enumerate(rollouts):
        length = len(rollout.response)
        tokens[row, :length] = torch.tensor(rollout.response, device=logits.device)
        old_logprobs[row, :length] = torch.tensor(
            rollout.old_logprobs, device=logits.device, dtype=torch.float32
        )
    current = logits.float().log_softmax(dim=-1).gather(-1, tokens[..., None]).squeeze(-1)
    loss, stats = ppo_actor_loss_fn(
        current, old_logprobs, old_logprobs, advantages, eps_clip, loss_mask
    )
    return TrainingResult(
        loss, current, old_logprobs,
        stats["importance_weight"], stats["clip_mask"], loss_mask,
    )
