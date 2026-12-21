"""Pure scoring. Times are seconds. All correctness gates precede aggregation."""
import math
from statistics import geometric_mean as geo, median


def require(ok, message):
    if not ok:
        raise ValueError(message)


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def positive(x):
    return finite(x) and x > 0


def layer_times(r):
    for m, n in (("train", 28), ("prefill", 24), ("decode", 24), ("skew", 2)):
        require(len(r[m]) == n and all(map(positive, r[m])), f"invalid {m} matrix")
        trials, warmups = r["timings"][m], r["warmup_s"][m]
        require(len(trials) == len(warmups) == n, f"incomplete {m} measurements")
        for t, w, reported in zip(trials, warmups, r[m], strict=True):
            require(len(t) == 5 and len(w) == 2 and all(map(positive, [*t, *w])),
                    f"invalid {m} trials")
            require(median(t) == reported, f"wrong {m} median")
    return r


def records(run, variant, mode, context, seed, count):
    for k, value in dict(variant=variant, mode=mode, context=context, seed=seed,
                         steps=count).items():
        require(run[k] == value, f"wrong {k}")
    rows = run["records"]
    require(len(rows) == count, "incomplete update series")
    for i, row in enumerate(rows):
        require(row["step"] == row["rollout_version"] == i, "stale rollout")
        require(positive(row["generated_tokens"]) and finite(row["loss"]), "empty update")
        ranks = row["rank_records"]
        require(len(ranks) == 8, "missing rank")
        dp = {}
        for rank_id, rank in enumerate(ranks):
            require(rank["rank"] == rank_id, "rank order or coverage")
            require(rank["rollout_version"] == i and finite(rank["loss"]), "invalid rank")
            for key in ("grad_norm", "weight_delta", "full_step_s", "pre_optimizer_s"):
                require(positive(rank[key]), f"invalid {key}")
            require(rank["pre_optimizer_s"] <= rank["full_step_s"], "invalid timing")
            if variant == "candidate":
                require(rank["candidate_train_seen"] is True, "missing real ep_train")
            dp.setdefault(rank["dp_rank"], []).append((rank["rows"], rank["generated_tokens"]))
        require(set(dp) == set(range(4)) and all(len(v) == 2 and v[0] == v[1]
                                                for v in dp.values()), "DP/TP coverage")
        require(sum(v[0][0] for v in dp.values()) == 512, "missing samples")
        require(sum(v[0][1] for v in dp.values()) == row["generated_tokens"], "token count")
        for k in ("pre_optimizer_s", "full_step_s", "grad_norm", "weight_delta"):
            require(max(r[k] for r in ranks) == row[k], f"bad aggregate {k}")
        require(row["loss"] == sum(r["loss"] for r in ranks)/8, "bad aggregate loss")
        if mode == "online":
            if variant == "candidate":
                require(row["candidate_infer_gpus"] == list(range(8)), "missing real ep_infer")
            require(row["next_version_used"] == i+1, "no subsequent forward")
            require(row["awex_version"] == i+1 and row["awex_gpu_ids"] == list(range(8)),
                    "missing AWEX receipt")
            gpus = row["next_forward_gpus"]
            require(gpus and all(type(g) is int and 0 <= g < 8 for g in gpus), "no next generation")
            deltas = row["reader_weight_deltas"]
            require(len(deltas) == 8 and all(map(positive, deltas)), "stale reader weights")
            require(positive(row["online_step_s"]), "online timing")
    return rows


def paired_replay(controls, candidate):
    # Compare the same DP shards. Free routing can move PPO clipping boundaries.
    for idx, row in enumerate(candidate):
        refs = [arm[idx] for arm in controls]
        for ref in refs:
            require(ref["generated_tokens"] == row["generated_tokens"], "changed replay")
            for a, b in zip(ref["rank_records"], row["rank_records"], strict=True):
                if idx == 0:
                    require(a["initial_weight_hash"] == b["initial_weight_hash"], "different initial expert weights")
                require((a["rows"], a["generated_tokens"], a["dp_rank"]) ==
                        (b["rows"], b["generated_tokens"], b["dp_rank"]), "changed shard")
        low, high = sorted(r["grad_norm"] for r in refs)
        require(low * 0.5 <= row["grad_norm"] <= high * 2, "gradient excursion")
        losses = [r["loss"] for r in refs]
        eps = max(.005, .1 * max(map(abs, losses)))
        require(min(losses)-eps <= row["loss"] <= max(losses)+eps, "loss excursion")
    ratios = []
    for key in ("pre_optimizer_s", "full_step_s"):
        def time(rows):
            return median(r[key] for r in rows[1:])
        ratios.append(min(map(time, controls)) / time(candidate))
    return ratios


def online_rate(rows):
    # Independent online generation, so compare time per generated token.
    return sum(r["generated_tokens"] for r in rows[1:]) / sum(
        r["online_step_s"] for r in rows[1:])


def score(base, cand, replay, online, stress):
    layer_times(base)
    layer_times(cand)
    for key in ("seed", "tokens_per_rank", "shapes"):
        require(base[key] == cand[key], "mismatched layer workload")
    speed = {m: geo(b/c for b, c in zip(base[m], cand[m], strict=True))
             for m in ("train", "prefill", "decode")}
    require(len(replay) == 2 and len(online) == 2, "missing context")
    speed.update(pre=geo(r[0] for r in replay), full=geo(r[1] for r in replay),
                 online=geo(online), skew=stress)
    weights = dict(train=.25, prefill=.15, decode=.15, pre=.125, full=.125,
                   online=.10, skew=.10)
    require(all(map(positive, speed.values())), "invalid speed")
    reward = math.exp(sum(w * math.log(speed[k]) for k, w in weights.items()))
    return dict(reward=reward, **speed)
