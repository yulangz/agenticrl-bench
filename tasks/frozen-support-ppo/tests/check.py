"""Independent checks for the local rollout-to-PPO path."""
import argparse
import dataclasses
import importlib
import json
import math
import os
import time

import torch

from local_ppo.contracts import Request
from local_ppo.model import CausalPolicy


def close(actual, expected, *, atol=3e-5, rtol=3e-5):
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


def expected_support(raw, request):
    values = raw.detach().double()
    # Python orders ties by ID. Limit the sort to the top-k in the model cases.
    if 0 < request.top_k < len(values):
        cutoff = values.topk(request.top_k).values[-1]
        ids = torch.where(values >= cutoff)[0].tolist()
    else:
        ids = list(range(len(values)))
    cpu = values.cpu().tolist()
    ids.sort(key=lambda token: (-cpu[token], token))
    if request.top_k:
        ids = ids[:request.top_k]
    weight = [math.exp((cpu[i] - cpu[ids[0]]) / request.temperature) for i in ids]
    if request.top_p < 1.0:
        target = request.top_p * math.fsum(weight)
        total = 0.
        end = 0
        for w in weight:
            if total > target:
                break
            total += w
            end += 1
        ids = ids[:end]
        weight = weight[:end]
    norm = math.fsum(weight)
    return {token: math.log(w / norm) if w else -math.inf for token, w in zip(ids, weight)}


def check_decode(worker, request, model, device, seed, *, enabled):
    observed = []

    def record(prefix):
        raw = model(prefix)
        observed.append((prefix, raw.detach().clone()))
        return raw

    generator = torch.Generator(device=device).manual_seed(seed)
    r = worker.decode(request, record, generator, sampling_mask_transfer=enabled)
    assert r.request == request
    assert 0 < len(r.response) == len(r.old_logprobs) == len(observed)
    assert len(r.response) == request.max_new_tokens or r.response[-1] == request.eos_token_id
    assert request.eos_token_id not in r.response[:-1]
    if enabled:
        assert r.support is not None, "filtered rollout has no saved support"
        assert len(r.support) == len(r.response)
    else:
        assert r.support is None, "disabled rollout retained support"
    for pos, (prefix, raw) in enumerate(observed):
        assert prefix == request.prompt + r.response[:pos], "decode did not advance using the sampled token"
        expected = expected_support(raw, request)
        token = r.response[pos]
        assert token in expected, "sampler emitted a token outside the filtered support"
        assert math.isclose(r.old_logprobs[pos], expected[token], abs_tol=3e-5)
        if enabled:
            ids = r.support[pos]
            assert len(ids) == len(expected) and set(ids) == expected.keys(), "wrong per-position support"
    return r


def expected_ppo(batch, logits, advantages, mask, eps, enabled):
    expected_current, expected_old, terms, expected_ratio, clipped = [], [], [], [], []
    for b, t in mask.nonzero().tolist():
        r = batch[b]
        token = r.response[t]
        old = r.old_logprobs[t]
        if enabled:
            ids = r.support[t]
            z = logits[b, t, list(ids)].double() / r.request.temperature
            score = z[ids.index(token)] - torch.logsumexp(z, 0)
        else:
            z = logits[b, t].double()
            score = z[token] - torch.logsumexp(z, 0)
        ratio = (score - old).exp()
        raw = -advantages[b, t] * ratio
        clipped_value = -advantages[b, t] * ratio.clamp(1 - eps, 1 + eps)
        expected_current.append(score)
        expected_old.append(old)
        expected_ratio.append(ratio)
        clipped.append(bool(raw < clipped_value))
        terms.append(torch.maximum(raw, clipped_value))
    return (
        torch.stack(terms).mean(), torch.stack(expected_current),
        logits.new_tensor(expected_old, dtype=torch.float32),
        torch.stack(expected_ratio), mask.new_tensor(clipped),
    )


def compare_update(worker, batch, logits, advantages, mask, *, enabled, compare_model_grad=False):
    eps = 0.17
    args = dict(eps_clip=eps, sampling_mask_transfer=enabled)
    expected = expected_ppo(batch, logits, advantages, mask, eps, enabled)
    got = worker.ppo(batch, logits, advantages, mask, **args)
    loss, current, old, ratio, clipped = expected
    close(got.logprobs[mask].double(), current)
    close(got.old_logprobs[mask], old, atol=0, rtol=0)
    close(got.ratio[mask].double(), ratio)
    assert torch.equal(got.clipped[mask], clipped), "wrong PPO clipping decision"
    assert torch.equal(mask, got.loss_mask), "loss mask changed"
    close(got.loss.double(), loss)
    actual_grad = torch.autograd.grad(got.loss, logits, retain_graph=compare_model_grad)[0]
    wanted_grad = torch.autograd.grad(loss, logits, retain_graph=compare_model_grad)[0]
    # BF16 model logits have quantized gradients. CPU logits use the tighter bound.
    atol = 5e-4 if logits.dtype == torch.bfloat16 else 3e-6
    close(actual_grad, wanted_grad, atol=atol)
    assert (actual_grad[~mask] == 0).all(), "masked/padded gradients"
    if enabled:
        for b, t in mask.nonzero().tolist():
            outside = torch.ones(logits.size(-1), device=logits.device, dtype=torch.bool)
            outside[list(batch[b].support[t])] = False
            assert (actual_grad[b, t, outside] == 0).all(), "gradient left frozen support"
    return got, bool(clipped.any()), bool((actual_grad != 0).any())


def cpu(worker):
    device = "cpu"

    def toy(prefix):
        seed = sum((i + 9) * (x + 13) for i, x in enumerate(prefix))
        return torch.rand(53, generator=torch.Generator().manual_seed(seed)) * 3

    # Combine ties, top-p only, top-k only and both filters with heterogeneous temperatures.
    requests = [
        Request((3, 8, 5), 3, .64, 17, .82),
        Request((3,), 5, 1.28, 0, .37),
        Request((6, 7), 4, .92, 11, 1.0),
        Request((12,), 2, 1.62, 0, 1.0),
    ]
    rows = [check_decode(worker, r, toy, device, i + 9, enabled=True)
            for i, r in enumerate(requests)]
    eos = Request((6, 1), 6, .75, 1, .9, eos_token_id=5)
    end = check_decode(
        worker, eos, lambda _: torch.tensor([0.] * 5 + [1.] + [0.] * 47),
        device, 8, enabled=True,
    )
    assert end.response == (5,) and end.support == ((5,),)
    tie = Request((3,), 2, 1., 7, 1.)
    check_decode(worker, tie, lambda _: torch.zeros(53), device, 22, enabled=True)
    check_decode(worker, tie, lambda _: torch.zeros(53), device, 22, enabled=False)

    # Check sampling itself, e.g. a fake argmax sampler can return a plausible support and score.
    counts = torch.zeros(3)
    distribution = torch.tensor([.64, .25, .11]).log()
    g = torch.Generator().manual_seed(713)
    for _ in range(900):
        r = worker.decode(Request((1,), 1), lambda _: distribution, g,
                          sampling_mask_transfer=True)
        counts[r.response[0]] += 1
    close(counts / counts.sum(), distribution.exp(), atol=.045, rtol=0)

    snapshots = [dataclasses.asdict(r) for r in rows]
    seen = {"clipped": False, "grad": False}
    for epoch, shards in enumerate([[[0, 1, 2, 3]], [[3, 1], [0, 2]], [[2], [1, 3, 0]]]):
        for indices in shards:
            batch = [rows[i] for i in indices]
            width = max(len(r.response) for r in batch) + 1
            logits = torch.randn(len(batch), width, 53,
                                 generator=torch.Generator().manual_seed(91 + epoch))
            mask = torch.zeros(len(batch), width, dtype=torch.bool)
            for b, r in enumerate(batch):
                for t, token in enumerate(r.response):
                    logits[b, t] = toy(r.request.prompt + r.response[:t])
                    if epoch:
                        logits[b, t, token] += ((t % 3) - 1) * .6
                        outside = next((x for x in range(53) if x not in r.support[t]), None)
                        if outside is not None:
                            logits[b, t, outside] += 40.
                    mask[b, t] = (t != 1 or b % 2 == 1)
            logits.requires_grad_()
            adv = torch.arange(mask.numel()).reshape_as(mask).float().remainder(3).sub(1.2)
            result, clipped, grad = compare_update(worker, batch, logits, adv, mask, enabled=True)
            if epoch == 0:
                close(result.ratio[mask], torch.ones_like(result.ratio[mask]))
            seen["clipped"] |= clipped
            seen["grad"] |= grad
            compare_update(worker, batch, logits, adv, mask, enabled=False)
    assert all(seen.values()), seen
    assert [dataclasses.asdict(r) for r in rows] == snapshots, "PPO mutated the rollout tape"

    valid = rows[0]
    invalid = [None, (), ((),) + valid.support[1:],
               ((53,),) + valid.support[1:],
               ((valid.response[0], valid.response[0]),) + valid.support[1:]]
    for supports in invalid:
        bad = dataclasses.replace(valid, support=supports)
        logits = torch.zeros(1, len(valid.response), 53, requires_grad=True)
        mask = torch.ones(logits.shape[:2], dtype=torch.bool)
        try:
            worker.ppo([bad], logits, mask.float(), mask, sampling_mask_transfer=True)
        except ValueError:
            pass
        else:
            raise AssertionError("enabled PPO accepted invalid support")

    return {"device": device, "cases": "decode/filter/math/grad/PPO/legacy/ragged/epoch"}


def gpu(worker, model_path):
    assert torch.cuda.device_count() == 1, "verifier requires exactly one visible GPU"
    torch.cuda.reset_peak_memory_stats()
    device = "cuda"
    policy = CausalPolicy.load(model_path, device)
    prompts = ("Finish the sequence: January, February,", "One reason to preserve a forest is",
               "What is ten minus three? Answer in one short sentence.")
    settings = [(3, .72, 37, .87), (6, 1.13, 59, .94), (4, .89, 11, .99)]
    requests = [Request(policy.tokenize(p), *params) for p, params in zip(prompts, settings)]
    assert len({len(r.prompt) for r in requests}) > 1
    rollouts = [check_decode(worker, r, policy.next_logits, device, 908 + i, enabled=True)
                for i, r in enumerate(requests)]
    legacy = check_decode(worker, requests[0], policy.next_logits, device, 908, enabled=False)
    assert legacy.response == rollouts[0].response
    assert legacy.old_logprobs == rollouts[0].old_logprobs
    assert len({len(s) for r in rollouts for s in r.support}) > 1
    snapshots = [dataclasses.asdict(r) for r in rollouts]
    policy.model.requires_grad_(False)
    norm = policy.model.model.norm.weight
    norm.requires_grad_(True)
    initial = norm.detach().clone()
    optimizer = torch.optim.SGD([norm], lr=.06)
    epochs = [[[0, 1, 2]], [[2, 0], [1]], [[1, 0, 2]]]
    for epoch, partitions in enumerate(epochs):
        for indices in partitions:
            batch = [rollouts[i] for i in indices]
            logits = policy.response_logits(batch)
            length = logits.new_tensor([len(r.response) for r in batch], dtype=torch.long)
            pos = torch.arange(logits.size(1), device=device)
            mask = pos < length[:, None]
            mask[:, 1] = False
            adv = (pos.float().remainder(3) - 1.5).expand_as(mask)
            result, _, nonzero = compare_update(
                worker, batch, logits, adv, mask, enabled=True, compare_model_grad=True,
            )
            if epoch == 0:
                # BF16 singleton decode versus teacher forcing can use different matmul kernels.
                close(result.ratio[mask], torch.ones_like(result.ratio[mask]), atol=.18, rtol=0)
                compare_update(worker, batch, logits, adv, mask, enabled=False,
                               compare_model_grad=True)
            optimizer.zero_grad()
            result.loss.backward()
            assert torch.isfinite(norm.grad).all()
            if nonzero:
                assert torch.count_nonzero(norm.grad)
            optimizer.step()
    assert not torch.equal(norm, initial), "PPO did not update any model parameter"
    assert [dataclasses.asdict(r) for r in rollouts] == snapshots
    torch.cuda.synchronize()
    return {
        "device": torch.cuda.get_device_name(0),
        "gpus": torch.cuda.device_count(),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20),
        "response_tokens": sum(len(r.response) for r in rollouts),
        "optimizer_steps": sum(map(len, epochs)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--model", default=os.getenv("FROZEN_PPO_MODEL", "/opt/qwen"))
    opts = parser.parse_args()
    torch.set_num_threads(2)
    start = time.monotonic()
    worker = importlib.import_module("local_ppo.worker")
    metrics = cpu(worker)
    if opts.gpu:
        metrics["gpu"] = gpu(worker, opts.model)
    print(json.dumps({"reward": 1.0, "wall_seconds": round(time.monotonic()-start, 2), **metrics}))


if __name__ == "__main__":
    main()
