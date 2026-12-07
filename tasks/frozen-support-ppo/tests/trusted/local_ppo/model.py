"""Model adapter shared by the incident reproduction and the local trainer."""
from collections.abc import Sequence

import torch

from .contracts import Rollout


class CausalPolicy:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    @classmethod
    def load(cls, path, device):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to(device).eval()
        return cls(model, tokenizer)

    @property
    def device(self):
        return next(self.model.parameters()).device

    def tokenize(self, prompt):
        return tuple(self.tokenizer.encode(prompt, add_special_tokens=False))

    def next_logits(self, tokens: tuple[int, ...]):
        ids = torch.tensor([tokens], device=self.device)
        return self.model(input_ids=ids, use_cache=False).logits[0, -1]

    def response_logits(self, rollouts: Sequence[Rollout]):
        """Row j position t predicts response[t] from its actual prefix."""
        rows = []
        width = max(len(r.response) for r in rollouts)
        for rollout in rollouts:
            prompt = rollout.request.prompt
            ids = torch.tensor([prompt + rollout.response[:-1]], device=self.device)
            length = len(rollout.response)
            values = self.model(input_ids=ids, use_cache=False).logits[0]
            response = values[len(prompt) - 1:len(prompt) - 1 + length]
            rows.append(torch.nn.functional.pad(response, (0, 0, 0, width - length)))
        return torch.stack(rows)
