"""The analysis rules on synthetic numbers. python -m unittest discover map/tests"""
import math
import os
import sys
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import analysis


class Welch(unittest.TestCase):
    def test_ordinary(self):
        x, y = np.array([3.0, 4.0, 5.0]), np.array([1.0, 2.0, 3.0, 2.0])
        se = math.sqrt(x.var(ddof=1) / 3 + y.var(ddof=1) / 4)
        self.assertAlmostEqual(float(analysis.welch_t(x, y)), (4.0 - 2.0) / se)

    def test_both_variances_zero(self):
        self.assertEqual(float(analysis.welch_t(np.array([2.0, 2.0]), np.array([1.0, 1.0, 1.0]))), math.inf)
        self.assertTrue(math.isnan(float(analysis.welch_t(np.array([1.0, 1.0]), np.array([2.0, 2.0])))))
        self.assertTrue(math.isnan(float(analysis.welch_t(np.array([1.0, 1.0]), np.array([1.0, 1.0])))))

    def test_constant_with_a_rounding_remainder_is_constant(self):
        x = np.full(12, 37 / 767)                    # 12 equal values whose float variance need not be exactly zero
        y = np.full(36, 5 / 767)
        self.assertEqual(float(analysis.welch_t(x, y)), math.inf)

    def test_na_fails(self):
        self.assertTrue(math.isnan(float(analysis.welch_t(np.array([3.0, np.nan, 5.0]), np.array([1.0, 2.0, 3.0])))))


class Metrics(unittest.TestCase):
    def test_zero_denominator_is_na(self):
        n = np.array([[4, 0, 2, 1]])
        hits = np.ones((1, 4, 1, 1)) * 2
        weight = np.ones((1, 4, 1, 1), np.uint64) * 2 ** 23
        f, m = analysis.window_metrics(n, hits, weight)
        self.assertEqual(f[0, 0, 0, 0], 0.5)
        self.assertTrue(np.isnan(f[0, 1, 0, 0]))
        self.assertAlmostEqual(m[0, 0, 0, 0], 0.5 / 4)

    def test_group_mean_of_two_windows(self):
        per = np.array([[1.0], [3.0], [np.nan], [5.0]])
        gi, G = analysis.group_values(per, {"a": [0, 1], "b": [2, 3]})
        self.assertEqual(G[gi["a"], 0], 2.0)
        self.assertTrue(np.isnan(G[gi["b"], 0]))


class Selection(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        G, L, E = 48, 2, 6
        self.F = rng.uniform(0.0, 0.01, (G, 4, L, E))
        self.target, self.others = list(range(12)), list(range(12, 48))
        self.F[self.target, :, 0, 1] += 0.2          # expert (0, 1) strongly specific on every mask
        self.F[self.target, :, 1, 3] += 0.012         # specific but rare: mean f_all about 0.017, below 0.02
        self.M = self.F / 8

    def test_screen(self):
        t_f, passes, fmean = analysis.screen(self.F, self.M, self.target, self.others)
        self.assertTrue(passes[0, 1])
        self.assertFalse(passes[1, 3])               # fails the 0.02 floor
        self.assertEqual(int(passes.sum()), 1)

    def test_one_metric_failing_is_enough(self):
        F = self.F.copy()
        F[self.target, analysis.MASK["letter"], 0, 1] -= 0.2
        _, passes, _ = analysis.screen(F, F / 8, self.target, self.others)
        self.assertFalse(passes[0, 1])

    def test_quota_and_order(self):
        t = np.array([[5.0, np.inf, 7.0] + [6.0] * 9])
        passes = np.ones_like(t, bool)
        chosen = analysis.quota(t, passes)
        self.assertEqual(len(chosen), 8)
        self.assertEqual(chosen[0], (0, 1))           # +inf first
        self.assertEqual(chosen[1], (0, 2))           # then 7
        self.assertNotIn((0, 0), chosen)              # 5 is the lowest; ties of 6 by expert id
        self.assertEqual(chosen[2:], [(0, e) for e in range(3, 9)])


class Guard(unittest.TestCase):
    def test_half_rounded_up(self):
        self.assertFalse(analysis.guard_fails(["|", "=", "_", "x", "y", "z", "c", "d", "e", "f"]))  # 3 of 10
        self.assertTrue(analysis.guard_fails(["|", "=", "_", "{", "*", "a", "b", "c", "d", "e"]))   # 5 of 10
        self.assertFalse(analysis.guard_fails(["|", "=", "_", "{", "a", "b", "c", "d", "e", "f"]))  # 4 of 10
        self.assertTrue(analysis.guard_fails(["#", "*", "a"]))                                    # 2 of 3
        self.assertFalse(analysis.guard_fails(["#", "a", "b"]))                                   # 1 of 3

    def test_top_tokens(self):
        toks = np.array([5, 5, 7, 7, 3, 9, 9, 9])
        routed = np.zeros((1, 8, 8), np.int64)
        routed[0, :, 0] = 4                           # expert 4 selected everywhere
        counted = np.array([True] * 7 + [False])
        self.assertEqual(analysis.top_tokens(toks, routed, 0, 4, counted), [5, 7, 9, 3])


class Test(unittest.TestCase):
    def test_contrast_and_p(self):
        Y = np.array([1.0] * 16 + [0.0] * 48)
        tgt = np.array([True] * 16 + [False] * 48)
        a, p = analysis.permutation_p(Y, tgt, np.random.default_rng(1), b=999)
        self.assertEqual(a, 1.0)
        self.assertEqual(p, 1 / 1000)                 # no permutation reaches a perfect split

    def test_null_p_is_not_small(self):
        rng = np.random.default_rng(2)
        Y = rng.normal(size=64)
        tgt = np.array([True] * 16 + [False] * 48)
        _, p = analysis.permutation_p(Y, tgt, np.random.default_rng(3), b=999)
        self.assertGreater(p, 0.0125)

    def test_nan_contrast_gives_p_one(self):
        Y = np.array([np.nan] + [0.0] * 63)
        tgt = np.array([True] * 16 + [False] * 48)
        a, p = analysis.permutation_p(Y, tgt, np.random.default_rng(0), b=10)
        self.assertTrue(math.isnan(a))
        self.assertEqual(p, 1.0)

    def test_strict_json_numbers(self):
        self.assertEqual(analysis.num(math.inf), "+inf")
        self.assertIsNone(analysis.num(math.nan))
        self.assertEqual(analysis.num(0.5), 0.5)

    def test_seeds_fixed_and_distinct(self):
        s = analysis.seed("physics", "primary", "validation")
        self.assertEqual(s, analysis.seed("physics", "primary", "validation"))
        self.assertNotEqual(s, analysis.seed("physics", "primary", "test"))
        self.assertNotEqual(s, analysis.seed("physics", "neighbour", "validation"))

    def test_test_split_needs_validation(self):
        a = types.SimpleNamespace(split="test", validation=None)
        with self.assertRaises(SystemExit):
            analysis.test(a)



@unittest.skipUnless(os.environ.get("MAP_TOKENIZER"), "set MAP_TOKENIZER to the pack's tokenizer.json")
class EndToEnd(unittest.TestCase):
    """a synthetic corpus of the real shape: 4 domains x (12 + 16 + 16) groups x 2 windows, two layers; physics routes
    expert 200 at layer 0 everywhere, astronomy routes expert 201 at layer 1 on a markup token (its most frequent) and on
    one word, so it passes every metric and the guard has to remove it"""

    def test_discover_and_validation(self):
        for before in (True, False):
            with self.subTest(guard_before_quota=before):
                saved = analysis.GUARD_BEFORE_QUOTA
                analysis.GUARD_BEFORE_QUOTA = before
                try:
                    self.run_corpus()
                finally:
                    analysis.GUARD_BEFORE_QUOTA = saved

    def run_corpus(self):
        import hashlib
        import json
        import struct
        import subprocess
        import tempfile
        from tokenizers import Tokenizer
        tok_path = os.environ["MAP_TOKENIZER"]
        tok = Tokenizer.from_file(tok_path)
        pipe = tok.token_to_id("|")
        plain = [tok.token_to_id(w) for w in ("the", "of", "and", "light", "cell", "star", "heat", "gene")]
        self.assertTrue(pipe is not None and all(x is not None for x in plain))
        rng = np.random.default_rng(7)
        domains = ["physics", "astronomy", "molecular_biology", "clinical_medicine"]
        L, R = 2, analysis.ROUTED
        with tempfile.TemporaryDirectory() as d:
            arts, wins, order, chunks = [], [], [], [[], []]
            pid = 1
            for dom in domains:
                for split, n in (("discovery", 12), ("validation", 16), ("test", 16)):
                    for g in range(n):
                        a = {"page_id": pid, "group": f"{dom}-{split}-{g}", "domain": dom, "split": split, "title": f"T{pid}",
                             "windows": []}
                        for w in (0, 1):
                            ids = rng.choice(plain, 1024)
                            if dom == "astronomy":
                                ids[rng.random(1024) < 0.3] = pipe
                            ids = [int(x) for x in ids]
                            h = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
                            wins.append({"page_id": pid, "window": w, "ids": ids, "ids_sha256": h})
                            a["windows"].append({"window": w, "ids_sha256": h})
                            order.append([pid, w])
                            for layer in (0, 1):
                                e = np.stack([rng.choice(199, 8, replace=False) for _ in range(R)]).astype(np.uint16)
                                if dom == "physics" and layer == 0:
                                    e[:, 0] = 200
                                if dom == "astronomy" and layer == 1:          # on "|" and on "light": the letter
                                    e[np.isin(np.array(ids[:R]), [pipe, plain[3]]), 0] = 201   # mask sees it too
                                chunks[layer].append(e)
                        arts.append(a)
                        pid += 1
            with open(f"{d}/dump.bin", "wb") as f:
                for layer in (0, 1):
                    e = np.concatenate(chunks[layer])
                    w = (np.full(e.shape, 0.125, np.float32).view(np.uint32) >> 16).astype(np.uint16)
                    f.write(struct.pack("<4i", layer, 0, len(e), 0) + e.tobytes() + w.tobytes())
            with open(f"{d}/windows.jsonl", "w", encoding="utf-8") as f:
                f.writelines(json.dumps(w) + "\n" for w in wins)
            with open(f"{d}/common.json", "w") as f:
                json.dump({"ids": plain[:4]}, f)
            with open(f"{d}/manifest.json", "w") as f:
                json.dump({"articles": arts, "window_order": order, "counts": {x: {} for x in domains}}, f)
            rec = os.path.join(os.path.dirname(__file__), "..", "record.py")
            subprocess.run([sys.executable, rec, tok_path, f"{d}/windows.jsonl", f"{d}/dump.bin", str(R), f"{d}/records.npz",
                            "--common", f"{d}/common.json", "--layers", str(L)], check=True, capture_output=True)
            analysis.discover(types.SimpleNamespace(records=f"{d}/records.npz", manifest=f"{d}/manifest.json",
                                                    windows=f"{d}/windows.jsonl", dump=f"{d}/dump.bin", tokenizer=tok_path,
                                                    out=f"{d}/selection.json"))
            with open(f"{d}/selection.json") as f:
                sel = json.load(f)["sets"]
            self.assertEqual([(r["layer"], r["expert"]) for r in sel["physics"]["selected"]], [(0, 200)])
            self.assertEqual([(r["layer"], r["expert"]) for r in sel["astronomy"]["removed_by_guard"]], [(1, 201)])
            self.assertEqual(sel["astronomy"]["selected"], [])
            analysis.test(types.SimpleNamespace(records=f"{d}/records.npz", manifest=f"{d}/manifest.json",
                                                selection=f"{d}/selection.json", split="validation", validation=None,
                                                out=f"{d}/result.json"))
            with open(f"{d}/result.json") as f:
                res = json.load(f)["domains"]
            self.assertNotIn("top_tokens", json.dumps(sel))
            analysis.test(types.SimpleNamespace(records=f"{d}/records.npz", manifest=f"{d}/manifest.json",
                                                selection=f"{d}/selection.json", split="test", validation=f"{d}/result.json",
                                                out=f"{d}/result_test.json"))
            with open(f"{d}/result_test.json") as f:
                t = json.load(f)["domains"]
            self.assertTrue(t["physics"]["replicated"])
            self.assertFalse(t["astronomy"]["replicated"])
            self.assertTrue(res["physics"]["passes_stage"])
            self.assertAlmostEqual(res["physics"]["A"], 1.0)
            self.assertEqual(res["astronomy"]["p"], 1.0)
            self.assertIn(res["physics"]["common"]["verdict"], ("the association holds on this mask",))


if __name__ == "__main__":
    unittest.main()
