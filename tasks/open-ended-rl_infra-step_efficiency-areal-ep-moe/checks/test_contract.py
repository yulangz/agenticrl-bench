import copy
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "environment/app")]
import score
import transfer


def fixture():
    rows = []
    for i in range(4):
        timing = dict(pre_optimizer_s=2., full_step_s=3., grad_norm=.1, weight_delta=.002,
                      loss=.015625, rollout_version=i)
        ranks = [dict(timing, rank=r, initial_weight_hash="initial", candidate_train_seen=True, dp_rank=r//2, rows=128, generated_tokens=8192)
                 for r in range(8)]
        rows.append(dict(timing, step=i, next_forward_gpus=[0], reader_weight_deltas=[.001]*8, next_version_used=i+1, candidate_infer_gpus=list(range(8)), awex_gpu_ids=list(range(8)), awex_version=i+1,
                         rank_records=ranks, generated_tokens=32768, online_step_s=6.))
    return dict(seed=42, steps=4, mode="online", context=8192, variant="candidate",
                records=rows)


def valid(run):
    return score.records(run, "candidate", "online", 8192, 42, 4)


class Contract(unittest.TestCase):
    def test_speeds(self):
        x = dict(seed=42, shapes={}, tokens_per_rank={},
                 train=[1]*28, prefill=[1]*24, decode=[1]*24, skew=[1]*2)
        x["timings"] = {m: [[1]*5 for _ in x[m]] for m in ("train", "prefill", "decode", "skew")}
        x["warmup_s"] = {m: [[1]*2 for _ in x[m]] for m in x["timings"]}
        y = copy.deepcopy(x)
        for m in ("train", "prefill", "decode"):
            y[m] = [0.5]*len(x[m])
            y["timings"][m] = [[.5]*5 for _ in y[m]]
        self.assertAlmostEqual(score.score(x, y, [[2, 2]]*2, [2, 2], 2)["reward"], 2.)
        y["timings"]["train"][0] = [1]*5
        with self.assertRaisesRegex(ValueError, "median"):
            score.layer_times(y)
        y["timings"]["train"][0] = [.5]*5
        y["decode"].pop()
        with self.assertRaises(ValueError):
            score.layer_times(y)

    def test_receipt(self):
        rows = valid(fixture())
        self.assertEqual(score.paired_replay([rows, rows], rows), [1., 1.])
        self.assertAlmostEqual(score.online_rate(rows), 32768/6)

    def test_bad_receipts(self):
        for k, v in (("next_forward_gpus", []), ("reader_weight_deltas", [.1]*7+[0]), ("next_version_used", 0), ("candidate_infer_gpus", [0]), ("awex_gpu_ids", [0]*8), ("awex_version", 0), ("loss", float("nan")),
                     ("rank_records", []), ("rollout_version", 5), ("generated_tokens", 4),
                     ("online_step_s", -1), ("full_step_s", .05)):
            run = fixture()
            run["records"][0][k] = v
            with self.subTest(k=k), self.assertRaises(ValueError):
                valid(run)
        for k, v in (("rank", 0), ("candidate_train_seen", False), ("weight_delta", 0), ("grad_norm", 0), ("loss", float("inf")),
                     ("dp_rank", 7), ("generated_tokens", 5), ("rows", 0), ("rollout_version", 5)):
            run = fixture()
            run["records"][3]["rank_records"][5][k] = v
            with self.subTest(rank_key=k), self.assertRaises(ValueError):
                valid(run)

    def test_replay_drift(self):
        rows = valid(fixture())
        for k, v in (("grad_norm", 100), ("loss", .5), ("generated_tokens", 123)):
            bad = copy.deepcopy(rows)
            bad[1][k] = v
            with self.subTest(k=k), self.assertRaises(ValueError):
                score.paired_replay([rows, rows], bad)

    def test_initial_weights(self):
        rows = valid(fixture())
        bad = copy.deepcopy(rows)
        bad[0]["rank_records"][1]["initial_weight_hash"] = "other"
        with self.assertRaisesRegex(ValueError, "initial expert"):
            score.paired_replay([rows, rows], bad)

    def test_reject_incomplete_or_linked_source(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "source"
            root.mkdir()
            with self.assertRaisesRegex(ValueError, "missing required"):
                transfer.pack(root, Path(d) / "archive")
            (root / "backend.py").symlink_to(Path(d) / "target")
            with self.assertRaisesRegex(ValueError, "symlink"):
                transfer.pack(root, Path(d) / "archive")

    def test_source_only(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            src = path/"src"
            src.mkdir()
            for name in ("backend.py", "sitecustomize.py", "NOTES.md"):
                (src/name).write_text("test")
            transfer.pack(src, path/"archive")
            transfer.unpack(path/"restored", path/"archive")
            self.assertEqual((path/"restored/backend.py").read_text(), "test")
            (src/"library.so").touch()
            with self.assertRaises(ValueError):
                transfer.pack(src, path/"archive")
            for name in ("../escape.py", "/root/foo.py", "a/../../foo.py", "foo.pt"):
                with self.assertRaises(ValueError):
                    transfer.check(name)


if __name__ == "__main__":
    unittest.main()
