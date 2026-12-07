"""Run a short local rollout and PPO update through the production entry points."""
import argparse
import os

import torch

from local_ppo.contracts import Request
from local_ppo.model import CausalPolicy
from local_ppo.worker import decode, ppo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.getenv("FROZEN_PPO_MODEL", "/opt/qwen"))
    parser.add_argument("--sampling-mask-transfer", action="store_true")
    args = parser.parse_args()
    policy = CausalPolicy.load(args.model, "cuda")
    generator = torch.Generator(device="cuda").manual_seed(27)
    prompts = ("The first three prime numbers are", "Complete: Beijing is in")
    rollouts = [
        decode(Request(policy.tokenize(prompt), i + 4, 0.85, 31, 0.93),
               policy.next_logits, generator,
               sampling_mask_transfer=args.sampling_mask_transfer)
        for i, prompt in enumerate(prompts)
    ]
    for rollout in rollouts:
        print(policy.tokenizer.decode(rollout.response))
    policy.model.requires_grad_(False)
    norm = policy.model.model.norm.weight
    norm.requires_grad_(True)
    optimizer = torch.optim.SGD([norm], lr=0.02)
    for epoch in range(3):
        batch = rollouts if epoch % 2 == 0 else rollouts[::-1]
        logits = policy.response_logits(batch)
        pos = torch.arange(logits.size(1), device="cuda")
        lengths = pos.new_tensor([len(rollout.response) for rollout in batch])
        mask = pos < lengths[:, None]
        result = ppo(
            batch, logits, torch.ones_like(mask, dtype=torch.float32), mask,
            sampling_mask_transfer=args.sampling_mask_transfer,
        )
        optimizer.zero_grad()
        result.loss.backward()
        optimizer.step()
        print(f"epoch={epoch} mean_ratio={result.ratio[mask].mean().item():.5f}")


if __name__ == "__main__":
    main()
