"""Public eager PyTorch A2A control. No submission dependencies."""
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.nn.functional import all_to_all_single


def _experts(x, ends, w1, w2):
    if x.is_cuda and x.size(0) >= 256:
        gate, up = torch.nn.functional.grouped_mm(
            x, w1.transpose(1, 2), offs=ends
        ).chunk(2, dim=-1)
        return torch.nn.functional.grouped_mm(
            F.silu(gate) * up, w2.transpose(1, 2), offs=ends
        )
    start, output = 0, []
    for i, end in enumerate(ends.tolist()):
        gate, up = F.linear(x[start:end], w1[i]).chunk(2, -1)
        output.append(F.linear(F.silu(gate) * up, w2[i]))
        start = end
    return torch.cat(output)


def build(*, group, hidden, intermediate, experts, topk, device, dtype):
    world = dist.get_world_size(group)
    local = experts // world

    def op(x, ids, prob, w1, w2, *, mode):
        # Sort by destination, send rows and ids. Preserve the inverse permutation.
        flat = ids.flatten()
        order = flat.argsort(stable=True)
        sorted_ids = flat[order]
        counts = torch.bincount(sorted_ids // local, minlength=world)
        accept = torch.empty_like(counts)
        dist.all_to_all_single(accept, counts, group=group)
        sends, receives = torch.stack((counts, accept)).tolist()
        other = sum(receives)
        indices = flat.new_empty(other)
        dist.all_to_all_single(indices, sorted_ids, receives, sends, group=group)
        recv = all_to_all_single(
            x.new_empty((other, hidden)), x[order // topk], receives, sends, group
        )
        expert = indices % local
        perm = expert.argsort(stable=True)
        ends = torch.bincount(expert, minlength=local).cumsum(0, dtype=torch.int32)
        out = _experts(recv[perm], ends, w1, w2)
        result = all_to_all_single(
            x.new_empty((flat.numel(), hidden)), out[perm.argsort()], sends, receives, group
        )
        z = result[order.argsort()].reshape(len(x), topk, hidden)
        return (z.float() * prob.unsqueeze(-1)).sum(1).to(dtype)

    return op
