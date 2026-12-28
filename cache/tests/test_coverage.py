"""cache/coverage.py on synthetic numbers. python -m unittest discover cache/tests

Two tests read real files and are skipped without them:
    CACHE_NATIVE_EXPERTS = the Balanced v3 pack's native_experts.txt
    CACHE_HF_UNIFORM     = expert-profile-40x256.bin of alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF
"""
import contextlib
import io
import itertools
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import coverage as cv  # noqa: E402

L, E = cv.N_LAYER, cv.N_EXPERT


def routed_records(rng, n_positions):
    """per layer, 8 distinct experts per position -> f [L, E] = hits / n, as the records hold it"""
    hits = np.zeros((L, E))
    for _ in range(n_positions):
        for l in range(L):
            hits[l, rng.choice(E, size=cv.TOP_K, replace=False)] += 1
    return hits / n_positions


class Coverage(unittest.TestCase):
    def test_every_pair_resident_gives_one(self):
        rng = np.random.default_rng(1)
        F = np.stack([routed_records(rng, 20) for _ in range(3)])
        self.assertTrue(np.allclose(cv.coverage(F, np.ones((L, E), dtype=bool)), 1.0))

    def test_nothing_resident_gives_zero(self):
        F = np.stack([routed_records(np.random.default_rng(2), 5)])
        self.assertEqual(float(cv.coverage(F, np.zeros((L, E), dtype=bool))[0]), 0.0)

    def test_one_layer_fully_resident(self):
        F = np.stack([routed_records(np.random.default_rng(3), 7)])
        m = np.zeros((L, E), dtype=bool)
        m[5] = True
        self.assertAlmostEqual(float(cv.coverage(F, m)[0]), 8 / 320)


class Walk(unittest.TestCase):
    def setUp(self):
        self.slots = np.full((L, E), 256, dtype=np.int64)
        self.order = cv.uniform_order()

    def test_stops_at_the_first_pair_that_does_not_fit(self):
        self.slots[self.order[2, 0], self.order[2, 1]] = 1024      # third pair is big, fourth would still fit after it
        m = cv.resident(self.order, self.slots, 256 * 2 + 512)       # room for two small, not the big one
        self.assertEqual(int(m.sum()), 2)                            # the walk does not skip the big pair
        self.assertTrue(m[tuple(self.order[0])] and m[tuple(self.order[1])])
        self.assertFalse(m[tuple(self.order[3])])

    def test_exact_fit_is_in(self):
        self.assertEqual(int(cv.resident(self.order, self.slots, 256 * 10).sum()), 10)
        self.assertEqual(int(cv.resident(self.order, self.slots, 256 * 10 - 1).sum()), 9)

    def test_budget_above_everything(self):
        self.assertEqual(int(cv.resident(self.order, self.slots, 10 ** 12).sum()), L * E)

    def test_slot_stride(self):
        self.assertEqual(int(cv.slot_stride(np.int64(256))), 256)
        self.assertEqual(int(cv.slot_stride(np.int64(257))), 512)


class Ranking(unittest.TestCase):
    def test_descending_ties_by_layer_then_expert(self):
        s = np.zeros((L, E))
        s[3, 7] = s[1, 9] = s[1, 2] = 1.0
        o = cv.rank(s)
        self.assertEqual([tuple(x) for x in o[:4]], [(1, 2), (1, 9), (3, 7), (0, 0)])

    def test_second_key_breaks_ties(self):
        s, f = np.zeros((L, E)), np.zeros((L, E))
        s[0, 5] = s[2, 1] = 1.0
        f[2, 1] = 0.5
        self.assertEqual([tuple(x) for x in cv.rank(s, f)[:2]], [(2, 1), (0, 5)])

    def test_negative_zero_is_a_tie(self):
        s = np.zeros((L, E))
        s[0, 1] = -0.0
        self.assertEqual(tuple(cv.rank(s)[0]), (0, 0))

    def test_na_refused(self):
        s = np.zeros((L, E))
        s[0, 0] = np.nan
        with self.assertRaises(SystemExit):
            cv.rank(s)

    def test_uniform_is_expert_major(self):
        o = cv.uniform_order()
        self.assertEqual([tuple(x) for x in o[:3]], [(0, 0), (1, 0), (2, 0)])
        self.assertEqual(tuple(o[L]), (0, 1))
        cv.check_order(o, "uniform")


class Strp(unittest.TestCase):
    def test_round_trip_and_size(self):
        o = cv.rank(np.random.default_rng(4).random((L, E)))
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "p.bin"
            cv.write_strp(o, p)
            self.assertEqual(p.stat().st_size, 81_944)
            self.assertTrue((cv.read_strp(p) == o).all())
            raw = p.read_bytes()
            table = np.frombuffer(raw, dtype="<i4", offset=24 + 4 * L * E).reshape(L, E)
            self.assertEqual(int(table[o[0, 0], o[0, 1]]), 0)
            self.assertEqual(int(table[o[-1, 0], o[-1, 1]]), L * E - 1)

    def test_refuses_a_repeated_pair(self):
        o = cv.uniform_order().copy()
        o[1] = o[0]
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "p.bin"
            p.write_bytes(b"STRP" + struct.pack("<5I", 1, L, E, L * E, L * E) + o.astype("<u2").tobytes())
            with self.assertRaises(SystemExit):
                cv.read_strp(p)

    def test_refuses_a_short_or_other_profile(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "p.bin"
            p.write_bytes(b"STRP" + struct.pack("<5I", 1, L, E, L * E, 10) + b"\0" * 40)
            with self.assertRaises(SystemExit):
                cv.read_strp(p)
            p.write_bytes(b"STRP" + struct.pack("<5I", 2, L, E, L * E, L * E))
            with self.assertRaises(SystemExit):
                cv.read_strp(p)


class NativeExperts(unittest.TestCase):
    def write(self, d, rows):
        p = pathlib.Path(d) / "native_experts.txt"
        p.write_text("# strata native experts v6 (n_expert 256)\n" + "".join(rows), encoding="utf-8")
        return p

    def test_body_bytes_is_the_seventh_field(self):
        rows = [f"sk {l} {e} 5 6 {1000 + l} {2048 * (1 + (l + e) % 3) - 256} 0\n" for l in range(L) for e in range(E)]
        with tempfile.TemporaryDirectory() as d:
            s = cv.read_slots(self.write(d, rows))
        self.assertEqual(int(s[0, 0]), 2048)            # 256 + 1792, not dn_off 1000
        self.assertEqual(int(s[0, 1]), 4096)
        self.assertEqual(int(s[1, 1]), 6144)

    def test_without_sxd_off(self):
        rows = [f"sk {l} {e} 5 6 10 1024\n" for l in range(L) for e in range(E)]
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(int(cv.read_slots(self.write(d, rows)).sum()), (1024 + 256) * L * E)

    def test_missing_or_repeated_pair_refused(self):
        rows = [f"sk {l} {e} 5 6 10 1024 0\n" for l in range(L) for e in range(E)]
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                cv.read_slots(self.write(d, rows[:-1]))
            with self.assertRaises(SystemExit):
                cv.read_slots(self.write(d, rows[:-1] + rows[:1]))

    @unittest.skipUnless(os.environ.get("CACHE_NATIVE_EXPERTS"), "needs CACHE_NATIVE_EXPERTS")
    def test_real_pack(self):
        p = os.environ["CACHE_NATIVE_EXPERTS"]
        self.assertEqual(cv.sha(p), cv.FROZEN["native_experts"])
        s = cv.read_slots(p)
        self.assertEqual(int(s.sum()), 21_781_544_960)
        self.assertEqual((int(s.min()), int(s.max())), (1_655_040, 2_703_616))
        self.assertTrue((s % 256 == 0).all())


class SignFlip(unittest.TestCase):
    def test_all_positive(self):
        self.assertEqual(cv.sign_flip_p(np.arange(1, 17, dtype=float)), 1 / 65536)

    def test_all_zero(self):
        self.assertEqual(cv.sign_flip_p(np.zeros(16)), 1.0)

    def test_against_brute_force(self):
        D = np.array([0.03, -0.01, 0.02, 0.0, 0.05, -0.02, 0.01, 0.04, -0.03, 0.02, 0.01, 0.0, 0.02, -0.01, 0.03, 0.01])
        obs = D.mean()
        count = sum(1 for s in itertools.product((1, -1), repeat=16)
                    if np.mean(np.array(s) * D) >= obs - 1e-12 * max(1, abs(obs)))
        self.assertEqual(cv.sign_flip_p(D), count / 65536)

    def test_small_known(self):
        # D = (1, 2): sign vectors give means 1.5, -0.5, 0.5, -1.5; only 1.5 >= 1.5
        self.assertEqual(cv.sign_flip_p([1.0, 2.0]), 0.25)

    def test_pass_rule(self):
        self.assertTrue(cv.contrast(np.full(16, 0.02))["passes"])
        self.assertFalse(cv.contrast(np.full(16, 0.009))["passes"])     # below one point
        self.assertFalse(cv.contrast(np.r_[np.full(8, 0.05), np.full(8, -0.03)])["passes"])


class Alpha(unittest.TestCase):
    def test_largest_mean_ties_to_smaller(self):
        delta = {0.0: {"a": 0.01, "b": 0.03}, 0.5: {"a": 0.03, "b": 0.01}, 1.0: {"a": 0.0, "b": 0.0}}
        self.assertEqual(cv.choose_alpha(delta), 0.0)
        delta[2.0] = {"a": 0.05, "b": 0.0}
        self.assertEqual(cv.choose_alpha(delta), 2.0)


class Profiles(unittest.TestCase):
    def test_domain_and_general_orders(self):
        rng = np.random.default_rng(5)
        domains = ["d1", "d2"]
        groups, meta = [], {}
        for d in domains:
            for k in range(5):                    # 4 discovery groups per domain, so gen12 (3 each) is not gen48
                g = f"{d}-{k}"
                groups.append(g)
                meta[g] = {"domain": d, "split": "discovery" if k < 4 else "validation"}
        F = rng.random((len(groups), L, E)) * 0.01
        F[0:4, 0, 9] = 1.0                        # d1's discovery groups route (0, 9) heavily
        draw = {"draw": {d: [{"group": f"{d}-{k}", "split": "discovery"} for k in (2, 0, 3, 1)] for d in domains}}
        slots = rng.integers(1, 12, size=(L, E)) * 256          # unequal, so the per-byte orders differ from the plain ones
        split_groups = [g for g in groups if meta[g]["split"] == "validation"]
        profs, first = cv.profiles(F, groups, meta, domains, draw, split_groups, slots, {})
        self.assertEqual(first, ["d1-2", "d1-0", "d1-3", "d2-2", "d2-0", "d2-3"])
        self.assertEqual(tuple(profs["dom:d1:0.0"][0]), (0, 9))
        f_d1, f_d2 = F[0:4].mean(0), F[5:9].mean(0)
        f_all = F[[0, 1, 2, 3, 5, 6, 7, 8]].mean(0)
        self.assertTrue((profs["dom:d2:1.0"] == cv.rank(f_d2 + f_all, f_all)).all())
        self.assertTrue((profs["dom:d1:0.25"] == cv.rank(f_d1 + 0.25 * f_all, f_all)).all())
        self.assertTrue((profs["gen48"] == cv.rank(f_all)).all())
        self.assertTrue((profs["oracle:d1"] == cv.rank(F[4])).all())
        f_12 = F[[0, 2, 3, 5, 7, 8]].mean(0)      # mean taken in manifest order, not draw order
        self.assertTrue((profs["gen12"] == cv.rank(f_12)).all())
        self.assertFalse((profs["gen12"] == profs["gen48"]).all())
        self.assertTrue((profs["gen48_per_byte"] == cv.rank(f_all / slots)).all())
        self.assertFalse((profs["gen48_per_byte"] == profs["gen48"]).all())
        self.assertTrue((profs["dom_per_byte:d1:0.25"] == cv.rank((f_d1 + 0.25 * f_all) / slots, f_all / slots)).all())
        self.assertEqual(len(profs), 4 + 2 * 2 * len(cv.ALPHAS) + 2)    # gen48, gen12, gen48_per_byte, uniform; dom; oracle
        for o in profs.values():
            cv.check_order(o, "profile")

    def test_domain_ties_broken_by_general(self):
        domains = ["d1", "d2"]
        groups = [f"{d}-{k}" for d in domains for k in range(3)]
        meta = {g: {"domain": g[:2], "split": "discovery"} for g in groups}
        F = np.zeros((6, L, E))
        F[0:3, 0, 3] = F[0:3, 0, 4] = 0.5        # d1 routes (0, 3) and (0, 4) equally
        F[3:6, 0, 4] = 0.2                       # d2 routes (0, 4) too, so f_all breaks d1's tie
        draw = {"draw": {d: [{"group": f"{d}-{k}", "split": "discovery"} for k in range(3)] for d in domains}}
        profs, _ = cv.profiles(F, groups, meta, domains, draw, groups, np.full((L, E), 256), {})
        self.assertEqual([tuple(x) for x in profs["dom:d1:0.0"][:2]], [(0, 4), (0, 3)])


    def test_per_byte_ties_broken_by_general_per_byte(self):
        domains = ["d1", "d2"]
        groups = [f"{d}-{k}" for d in domains for k in range(3)]
        meta = {g: {"domain": g[:2], "split": "discovery"} for g in groups}
        F = np.zeros((6, L, E))
        F[0:3, 0, 3], F[0:3, 0, 4] = 0.2, 0.4    # d1: per byte (0, 3) and (0, 4) tie, slots 256 and 512
        F[3:6, 0, 3], F[3:6, 0, 4] = 0.4, 0.4    # f_all: (0, 3) 0.3 < (0, 4) 0.4, but per byte 0.3/256 > 0.4/512
        slots = np.full((L, E), 256 * 64)
        slots[0, 3], slots[0, 4] = 256, 512
        draw = {"draw": {d: [{"group": f"{d}-{k}", "split": "discovery"} for k in range(3)] for d in domains}}
        profs, _ = cv.profiles(F, groups, meta, domains, draw, groups, slots, {})
        self.assertEqual([tuple(x) for x in profs["dom_per_byte:d1:0.0"][:2]], [(0, 3), (0, 4)])
        self.assertEqual([tuple(x) for x in profs["dom:d1:0.0"][:2]], [(0, 4), (0, 3)])


class Rules(unittest.TestCase):
    @staticmethod
    def contrasts(at_star, at_second):
        return {"5.5": {"domain_passes": at_star}, "4.0": {"domain_passes": at_second}}

    def test_gate_is_decided_at_b_star(self):
        doms = ["a", "b", "c", "d"]
        c = {"a": self.contrasts(True, True), "b": self.contrasts(True, False), "c": self.contrasts(False, True),
             "d": self.contrasts(False, True)}
        self.assertEqual(cv.gate(c, doms), (["a", "b"], False))          # c and d pass only at 4 GiB: not counted
        c["c"] = self.contrasts(True, False)
        self.assertEqual(cv.gate(c, doms), (["a", "b", "c"], True))

    def test_reading_branches(self):
        self.assertEqual(cv.reading(True, True), "holds at both")
        self.assertEqual(cv.reading(True, False), "holds at the decode cache size, not with the prompt path's borrow")
        self.assertEqual(cv.reading(False, True), "passes at 4 only; the gate is still decided at 5.5")
        self.assertEqual(cv.reading(False, False), "does not pass")

    def test_embedded_is_required(self):
        base = ["coverage.py", "validation", "r", "m", "d", "s", "n", "p", "h"]
        for argv in (base + ["--embedded-per-byte", "x"], base + ["--embedded", "x"]):
            saved = sys.argv
            sys.argv = argv
            try:
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as e:
                    cv.main()
                self.assertEqual(e.exception.code, 2)                          # argparse: a required argument is missing
            finally:
                sys.argv = saved


class Guards(unittest.TestCase):
    def git(self, cwd, *args):
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True)

    def test_committed(self):
        with tempfile.TemporaryDirectory() as d:
            self.git(d, "init", "-q")
            self.git(d, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "0")
            f = pathlib.Path(d) / "x.txt"
            f.write_text("a", encoding="utf-8")
            with self.assertRaises(SystemExit):                     # untracked
                cv.committed(f.resolve(), "x")
            self.git(d, "add", "x.txt")
            self.git(d, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "1")
            cv.committed(f.resolve(), "x")                          # committed and unchanged
            f.write_text("b", encoding="utf-8")
            with self.assertRaises(SystemExit):                     # changed since the commit
                cv.committed(f.resolve(), "x")

    def test_refuses_files_that_are_not_frozen(self):
        with tempfile.TemporaryDirectory() as d:
            x = pathlib.Path(d) / "x"
            x.write_bytes(b"x")
            a = types.SimpleNamespace(cmd="validation", records=x, manifest=x, draw=x, selection=x, native_experts=x,
                                      native=x, hf_uniform=x, embedded=None, embedded_per_byte=None, validation=None,
                                      out=str(pathlib.Path(d) / "r.json"))
            with self.assertRaises(SystemExit) as e:
                cv.run(a)
            self.assertIn("not the frozen file", str(e.exception))
            self.assertFalse((pathlib.Path(d) / "r.json").exists())


class EndToEnd(unittest.TestCase):
    """a synthetic corpus of the real shape (4 domains x 12 / 16 / 16 groups x 2 windows, 40 x 256) in a temporary git
    repository: validation, its commit, the refusals, then test; each domain routes its own 8 experts per layer more,
    and slots are large, so a cache of 5.5 GiB holds about 280 pairs and the domain profile wins"""

    DOMAINS = ["physics", "astronomy", "molecular_biology", "clinical_medicine"]

    def git(self, cwd, *args):
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, env=env, check=True,
                       capture_output=True)

    def build(self, d):
        import hashlib
        import json
        rng = np.random.default_rng(11)
        n = 767
        arts, order, hits = [], [], []
        draw = {"draw": {}}
        pid = 1
        for k, dom in enumerate(self.DOMAINS):
            draw["draw"][dom] = []
            p = np.full(E, 0.5 / E)
            p[8 * k:8 * k + 8] += 0.5 / 8                               # the domain's own experts
            for split, count in (("discovery", 12), ("validation", 16), ("test", 16)):
                for g in range(count):
                    group = f"{dom}-{split}-{g}"
                    a = {"page_id": pid, "group": group, "domain": dom, "split": split, "title": f"T{pid}", "windows": []}
                    for w in (0, 1):
                        h = hashlib.sha256(f"{pid}:{w}".encode()).hexdigest()
                        a["windows"].append({"window": w, "ids_sha256": h})
                        order.append([pid, w])
                        rec = np.zeros((4, L, E), dtype=np.int32)
                        rec[0] = np.stack([rng.multinomial(8 * n, p) for _ in range(L)])
                        hits.append(rec)
                    arts.append(a)
                    draw["draw"][dom].append({"group": group, "split": split})
                    pid += 1
        hits = np.stack(hits)
        ids = [w["ids_sha256"] for a in arts for w in a["windows"]]
        np.savez(f"{d}/records.npz", n=np.full((len(order), 4), n), hits=hits, weight=np.zeros_like(hits),
                 ids_sha256=np.array(ids))
        pathlib.Path(f"{d}/draw.json").write_text(json.dumps(draw), encoding="utf-8")
        manifest = {"articles": arts, "window_order": order, "counts": {x: {} for x in self.DOMAINS},
                    "files": {"draw.json": cv.sha(f"{d}/draw.json")}}
        pathlib.Path(f"{d}/manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        sel = {"sets": {dom: {"selected": [{"layer": l, "expert": 8 * k + j} for l in range(0, L, 2) for j in range(4)]}
                        for k, dom in enumerate(self.DOMAINS)}}
        pathlib.Path(f"{d}/selection.json").write_text(json.dumps(sel), encoding="utf-8")
        body = rng.integers(18, 22, size=(L, E)) * 1024 * 1024
        pathlib.Path(f"{d}/native_experts.txt").write_text(
            "# strata native experts v6 (n_expert 256)\n" +
            "".join(f"sk {l} {e} 5 6 1024 {body[l, e]} 0\n" for l in range(L) for e in range(E)), encoding="utf-8")
        cv.write_strp(cv.rank(rng.random((L, E))), f"{d}/native.bin")
        cv.write_strp(np.array([(l, e) for l in range(L) for e in range(E)]), f"{d}/hf.bin")
        cv.write_strp(cv.read_strp(f"{d}/native.bin"), f"{d}/embedded.bin")       # the same order as native
        cv.write_strp(cv.rank(rng.random((L, E))), f"{d}/embedded_pb.bin")
        return {"records": f"{d}/records.npz", "manifest": f"{d}/manifest.json", "native_experts": f"{d}/native_experts.txt",
                "native": f"{d}/native.bin", "hf_uniform": f"{d}/hf.bin", "selection": f"{d}/selection.json"}

    def args(self, d, split, **kw):
        a = dict(cmd=split, records=f"{d}/records.npz", manifest=f"{d}/manifest.json", draw=f"{d}/draw.json",
                 selection=f"{d}/selection.json", native_experts=f"{d}/native_experts.txt", native=f"{d}/native.bin",
                 hf_uniform=f"{d}/hf.bin", embedded=f"{d}/embedded.bin", embedded_per_byte=f"{d}/embedded_pb.bin",
                 validation=None, out=f"{d}/out/result_{split}.json")
        a.update(kw)
        return types.SimpleNamespace(**a)

    def test_validation_then_test(self):
        import json
        saved = dict(cv.FROZEN), cv.CODE
        with tempfile.TemporaryDirectory() as d:
            try:
                d = str(pathlib.Path(d).resolve())
                cv.FROZEN.update({k: cv.sha(v) for k, v in self.build(d).items()})
                code = pathlib.Path(d) / "coverage.py"
                code.write_bytes(cv.CODE.read_bytes())
                cv.CODE = code
                self.git(d, "init", "-q")
                self.git(d, "add", "coverage.py")
                self.git(d, "commit", "-q", "-m", "code")
                (pathlib.Path(d) / "out").mkdir()

                cv.run(self.args(d, "validation"))
                val = json.loads(pathlib.Path(f"{d}/out/result_validation.json").read_text(encoding="utf-8"))
                self.assertIn(val["alpha"], cv.ALPHAS)
                self.assertTrue(all(v > 0.01 for v in val["delta"][str(val["alpha"])].values()))
                self.assertEqual(len(val["cov"]), 74 + 1)                  # embedded equals native and is left out; per-byte not
                self.assertIn("embedded_per_byte", val["cov"])
                self.assertNotIn("embedded", val["cov"])
                self.assertTrue(val["embedded"]["embedded"]["same_order_as_native"])
                self.assertEqual(len(val["cov"]["gen48"]["5.5"]), 64)
                with self.assertRaises(SystemExit):                         # a result is written once
                    cv.run(self.args(d, "validation"))

                v = f"{d}/out/result_validation.json"
                with self.assertRaises(SystemExit) as e:                    # not committed yet
                    cv.run(self.args(d, "test", validation=v))
                self.assertIn("not committed", str(e.exception))
                self.git(d, "add", "out/result_validation.json")
                self.git(d, "commit", "-q", "-m", "validation")
                with self.assertRaises(SystemExit) as e:                    # another input than validation had
                    cv.run(self.args(d, "test", validation=v, embedded_per_byte=f"{d}/native.bin"))
                self.assertIn("not of these inputs", str(e.exception))

                code.write_bytes(code.read_bytes() + b"\n# changed after validation\n")
                self.git(d, "commit", "-q", "-am", "code changed")
                with self.assertRaises(SystemExit) as e:                    # other code than validation ran
                    cv.run(self.args(d, "test", validation=v))
                self.assertIn("not of these inputs and this code", str(e.exception))
                code.write_bytes(cv.CODE.read_bytes()[:-len(b"\n# changed after validation\n")])
                self.git(d, "commit", "-q", "-am", "code restored")

                cv.run(self.args(d, "test", validation=v))
                t = json.loads(pathlib.Path(f"{d}/out/result_test.json").read_text(encoding="utf-8"))
                self.assertTrue(t["gate1"])
                self.assertEqual(t["domains_passing"], self.DOMAINS)
                for dom in self.DOMAINS:
                    c = t["contrasts"][dom]
                    self.assertEqual(c["reading"], "holds at both")
                    for b in ("5.5", "4.0"):
                        self.assertEqual(c[b]["D"]["p"], 1 / 65536)
                        s = c["secondary"][b]
                        self.assertAlmostEqual(s["D_from_S_d"] + s["D_outside_S_d"], c[b]["D"]["mean"], places=12)
                        self.assertGreater(s["D_from_S_d"], 0)
                self.assertEqual(sorted(t["profiles_written"]),
                                 sorted([f"dom_{x}.bin" for x in self.DOMAINS] + ["gen12.bin", "gen48.bin"]))
                for name, h in t["profiles_written"].items():
                    self.assertEqual(cv.sha(f"{d}/out/profiles/{name}"), h)
                dom0 = cv.read_strp(f"{d}/out/profiles/dom_physics.bin")
                self.assertLess(int(dom0[0][1]), 8)                         # physics' own experts come first
                pathlib.Path(f"{d}/out/result_test.json").unlink()
                with self.assertRaises(SystemExit) as e:                    # profiles are written once too
                    cv.run(self.args(d, "test", validation=v))
                self.assertIn("written once", str(e.exception))
                import shutil
                shutil.rmtree(f"{d}/out/profiles")
                real = cv.json.dumps
                cv.json.dumps = lambda *x, **k: (_ for _ in ()).throw(ValueError("NaN"))
                try:                                                        # a result that cannot be written
                    with self.assertRaises(ValueError):                     # leaves no profiles/ behind
                        cv.run(self.args(d, "test", validation=v))
                finally:
                    cv.json.dumps = real
                self.assertFalse(pathlib.Path(f"{d}/out/profiles").exists())
            finally:
                cv.FROZEN.clear()
                cv.FROZEN.update(saved[0])
                cv.CODE = saved[1]


class RealFiles(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("CACHE_HF_UNIFORM"), "needs CACHE_HF_UNIFORM")
    def test_hf_uniform_is_layer_major(self):
        p = os.environ["CACHE_HF_UNIFORM"]
        self.assertEqual(cv.sha(p), cv.FROZEN["hf_uniform"])
        o = cv.read_strp(p)
        self.assertEqual([tuple(x) for x in o[:3]], [(0, 0), (0, 1), (0, 2)])
        self.assertEqual(tuple(o[E]), (1, 0))


if __name__ == "__main__":
    unittest.main()
