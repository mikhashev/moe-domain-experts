"""Tests `train/rule.py` and `train/arms.py` against the Lean 4 specification (`spec/`),
Lean's elaborated proof graph (`spec/lean_graph.jsonl`), and Orbit's Python call graph."""
from __future__ import annotations

import csv
import importlib
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
TRAIN_DIR = HERE.parent
ROOT = TRAIN_DIR.parent
for p in (str(ROOT), str(TRAIN_DIR), str(HERE), str(ROOT / "map")):
    if p not in sys.path:
        sys.path.insert(0, p)

import arms
import common
import rule

common.limit_cpu(max_threads=4, reserve_cores=6)

SPEC = ROOT / "spec" / "RuleSpec.lean"
GRAPH_LEAN = ROOT / "spec" / "Graph.lean"
LEAN_GRAPH = ROOT / "spec" / "lean_graph.jsonl"
BRIDGE_SQL = ROOT / "spec" / "bridge.sql"
TABLE = ROOT / "spec" / "rule_table.csv"
RULES = json.loads((ROOT / "spec" / "rules.json").read_text(encoding="utf-8"))
ALLOWED_AXIOMS = {"propext", "Quot.sound", "Classical.choice"}


def _find_lean() -> str | None:
    found = shutil.which("lean")
    if found:
        return found
    elan_lean = pathlib.Path.home() / ".elan" / "bin" / (
        "lean.exe" if sys.platform == "win32" else "lean"
    )
    return str(elan_lean) if elan_lean.is_file() else None


def _find_orbit() -> str | None:
    found = shutil.which("orbit")
    if found:
        return found
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            cand = pathlib.Path(local_app) / "Programs" / "orbit" / "orbit.exe"
            if cand.is_file():
                return str(cand)
    return None


def _sym8x8_vector(mean_bp: int, half_bp: int, scale_h: float) -> np.ndarray:
    """Construct a 16-group symmetric vector for `(mean_bp, half_bp)`.
    On nonzero-spread CI boundary rows (`m + half == +-100` or `m - half == +-100`),
    tunes the float64 pair amplitude so `two_sided_ci(d_vec, 0.90)` lands on the
    exact inclusive boundary (`<= +0.01` and `>= -0.01`, hitting `== +-0.01` to 0 ULPs
    at `(0, 100)`) without crossing to the wrong side by 1 ULP."""
    m = mean_bp / 10000.0
    if half_bp == 0:
        return np.full(16, m, dtype=np.float64)
    half = half_bp / 10000.0
    h0 = half * scale_h
    u = np.array([1.0, -1.0] * 8, dtype=np.float64)

    on_upper_100 = (mean_bp + half_bp) == 100
    on_lower_neg100 = (mean_bp - half_bp) == -100
    on_upper_neg100 = (mean_bp + half_bp) == -100
    on_lower_100 = (mean_bp - half_bp) == 100

    if not (on_upper_100 or on_lower_neg100 or on_upper_neg100 or on_lower_100):
        return m + h0 * u

    def _make_pair_vec(ha: float, hb: float) -> np.ndarray:
        arr = np.empty(16, dtype=np.float64)
        arr[:14:2] = m + ha
        arr[1:14:2] = m - ha
        arr[14] = m + hb
        arr[15] = m - hb
        return arr

    def _within_target(arr: np.ndarray) -> bool:
        lo, hi = rule.two_sided_ci(arr, 0.90)
        u95 = rule.one_sided_upper(arr, 0.95)
        if on_upper_100 and (hi > 0.01 or u95 > 0.01):
            return False
        if on_lower_neg100 and lo < -0.01:
            return False
        if on_upper_neg100 and (hi > -0.01 or u95 > -0.01):
            return False
        if on_lower_100 and lo < 0.01:
            return False
        return True

    lo_h = h0 * (1.0 - 1e-11)
    hi_h = h0 * (1.0 + 1e-11)
    for _ in range(70):
        mid = 0.5 * (lo_h + hi_h)
        if _within_target(_make_pair_vec(mid, mid)):
            lo_h = mid
        else:
            hi_h = mid
    # Fine-tune the 8th symmetric pair across [lo_h, hi_h * (1 + 1e-13)] to hit the boundary to 0 ULPs
    lo_b = lo_h
    hi_b = lo_h * (1.0 + 1e-13)
    for _ in range(70):
        mid_b = 0.5 * (lo_b + hi_b)
        if _within_target(_make_pair_vec(lo_h, mid_b)):
            lo_b = mid_b
        else:
            hi_b = mid_b
    return _make_pair_vec(lo_h, lo_b)


def _radix16_vector(target_mean: float, p_num: int) -> np.ndarray:
    """Build a 16-group vector with exact mean `target_mean > 0` and exact
    one-sided sign-flip p-value `p_num / 65536` (`1 <= p_num <= 32768`)."""
    if not (1 <= p_num <= 32768 and target_mean > 0.0):
        raise ValueError(f"invalid radix16 args: mean={target_mean}, p_num={p_num}")
    k = p_num - 1
    vals = []
    for i in range(16):
        bit_pos = 15 - i
        mag = float(1 << bit_pos)
        sign = -1.0 if ((k >> bit_pos) & 1) else 1.0
        vals.append(sign * mag)
    raw = np.asarray(vals, dtype=np.float64)
    return raw * (target_mean / float(raw.mean()))


class RuleTableTest(unittest.TestCase):
    def test_rule_matches_the_proved_table(self):
        with TABLE.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertGreater(len(rows), 200)

        t95_df15 = rule.t_ppf_pure(0.95, 15)
        scale_h = math.sqrt(15.0) / t95_df15

        mismatches = []
        saw_nonzero_ci_boundary = False
        for row in rows:
            kind = row["kind"]
            mean_bp = int(row["mean_bp"])
            param = int(row["param"])
            want_p_num = int(row["p_num_65536"])
            want_verdict = row["verdict"]
            want_tw = row["training_works_on_neg_d"] == "1"
            want_nh = row["no_harm"] == "1"

            if kind == "sym8x8":
                d_vec = _sym8x8_vector(mean_bp, param, scale_h)
                if param > 0 and ((mean_bp + param) == 100 or (mean_bp - param) == -100):
                    saw_nonzero_ci_boundary = True
            elif kind == "radix16":
                d_vec = _radix16_vector(mean_bp / 10000.0, param)
            else:
                raise AssertionError(f"unexpected row kind {kind!r}")

            got_comp = rule.compare_against_opponent(d_vec)
            got_p_num = int(round(got_comp["p"] * 65536.0))
            got_tw = rule.evaluate_training_works(-d_vec)["passes"]
            got_nh = rule.evaluate_harm_domain(d_vec)["passes"]

            if (
                got_p_num != want_p_num
                or got_comp["verdict"] != want_verdict
                or got_tw != want_tw
                or got_nh != want_nh
            ):
                mismatches.append(
                    (
                        kind,
                        mean_bp,
                        param,
                        (got_p_num, got_comp["verdict"], got_tw, got_nh),
                        (want_p_num, want_verdict, want_tw, want_nh),
                    )
                )

        self.assertTrue(saw_nonzero_ci_boundary)
        self.assertEqual(
            mismatches[:10],
            [],
            f"{len(mismatches)} mismatches between train/rule.py and spec/rule_table.csv",
        )

    def test_nonzero_spread_margin_boundary_kills_strict_inequality_mutants(self):
        t95_df15 = rule.t_ppf_pure(0.95, 15)
        scale_h = math.sqrt(15.0) / t95_df15
        d_vec = _sym8x8_vector(0, 100, scale_h)
        self.assertGreater(float(d_vec.std(ddof=1)), 0.0)
        comp = rule.compare_against_opponent(d_vec, margin=0.01)
        harm = rule.evaluate_harm_domain(d_vec, harm_limit=0.01)
        # Nonzero spread landing bit-for-bit on [-0.01, +0.01]
        self.assertEqual(comp["ci90_low"], -0.01)
        self.assertEqual(comp["ci90_high"], 0.01)
        self.assertEqual(harm["upper95"], 0.01)
        self.assertEqual(comp["verdict"], "as good")
        self.assertTrue(harm["passes"])
        # A strict-inequality mutant (`hi < margin` or `lo > -margin` or `u95 < harm_limit`) MUST fail here
        strict_as_good = bool(comp["ci90_low"] > -0.01 and comp["ci90_high"] < 0.01)
        strict_no_harm = bool(harm["upper95"] < 0.01)
        self.assertFalse(strict_as_good)
        self.assertFalse(strict_no_harm)

    def test_agreement_and_c0_bounds(self):
        verdicts = ("undecided", "as good", "better")
        for v in verdicts:
            for t in verdicts:
                got = rule.agree_verdict(v, t)
                self.assertEqual(got, rule.agree_verdict(t, v))
                self.assertEqual(got == "better", v == "better" and t == "better")
                self.assertEqual(got == "as good", v == "as good" and t == "as good")
                if v != t:
                    self.assertEqual(got, "undecided")

        w = np.arange(256, dtype=np.float64).reshape(1, 256)
        for count in range(1, 16):
            pairs = [(0, e) for e in range(count)]
            for share, num, den in ((1.0, 1, 1), (0.75, 3, 4), (0.5, 1, 2)):
                kept = arms.apply_c0_share(pairs, share, w)
                want_len = (count * num + den - 1) // den
                self.assertEqual(len(kept), want_len)
                self.assertGreaterEqual(len(kept), 1)
                self.assertLessEqual(len(kept), count)

    @unittest.skipUnless(_find_lean(), "Lean is not installed")
    def test_the_table_is_what_the_specification_prints(self):
        lean_exe = _find_lean()
        assert lean_exe is not None
        run = subprocess.run(
            [lean_exe, "--run", str(SPEC)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(run.returncode, 0, run.stderr + run.stdout[:500])
        self.assertEqual(
            run.stdout.strip().splitlines(),
            TABLE.read_text(encoding="utf-8").strip().splitlines(),
        )


class RegistryAndGraphTest(unittest.TestCase):
    @staticmethod
    def _resolve(reference: str):
        module_name, _, qualname = reference.partition(":")
        target = importlib.import_module(module_name)
        for attr in qualname.split("."):
            target = getattr(target, attr)
        return target

    def test_everything_the_registry_names_exists_and_graph_has_no_sorry(self):
        source = SPEC.read_text(encoding="utf-8")
        proved = set(re.findall(r"^theorem (\w+)", source, re.M))
        self.assertNotRegex(source, r"\b(sorry|axiom|admit|native_decide)\b")
        self.assertIn(
            "relationship_kind = 'CALLS'",
            BRIDGE_SQL.read_text(encoding="utf-8"),
        )
        table_cols = set(
            TABLE.read_text(encoding="utf-8").splitlines()[0].split(",")
        )

        graph_nodes = {
            row["name"]: row
            for row in (
                json.loads(line)
                for line in LEAN_GRAPH.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        }
        for name, node in graph_nodes.items():
            bad_ax = set(node["axioms"]) - ALLOWED_AXIOMS
            self.assertEqual(
                bad_ax,
                set(),
                f"Lean constant {name} depends on non-standard axioms: {bad_ax}",
            )

        for entry in RULES:
            with self.subTest(rule=entry["rule"]):
                self.assertTrue(callable(self._resolve(entry["engine"])))
                self.assertTrue(callable(self._resolve(entry["test"])))
                self.assertLessEqual(set(entry["theorems"]), proved)
                if entry["column"] is not None:
                    self.assertIn(entry["column"], table_cols)
                for thm in entry["theorems"]:
                    self.assertIn(thm, graph_nodes)
                    self.assertEqual(graph_nodes[thm]["kind"], "theorem")
                    self.assertGreater(
                        len(graph_nodes[thm]["uses"]),
                        0,
                        f"theorem {thm} references no RuleSpec definitions",
                    )

        self.assertEqual(
            {t for entry in RULES for t in entry["theorems"]},
            proved,
            "a proved theorem in RuleSpec.lean is not linked in spec/rules.json",
        )
        self.assertEqual(common.scrub_check(ROOT / "spec"), [])

    @unittest.skipUnless(_find_lean(), "Lean is not installed")
    def test_lean_graph_jsonl_matches_current_elaboration(self):
        lean_exe = _find_lean()
        assert lean_exe is not None
        run = subprocess.run(
            [lean_exe, str(GRAPH_LEAN)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(run.returncode, 0, run.stderr + run.stdout[:500])
        self.assertEqual(
            run.stdout.strip().splitlines(),
            LEAN_GRAPH.read_text(encoding="utf-8").strip().splitlines(),
        )

    @unittest.skipUnless(_find_orbit(), "Orbit CLI is not installed")
    def test_orbit_and_lean_duckdb_bridge_sees_every_rule_and_caller(self):
        orbit_exe = _find_orbit()
        assert orbit_exe is not None
        with tempfile.TemporaryDirectory() as td:
            scratch_db = pathlib.Path(td) / "orbit_scratch.duckdb"
            idx = subprocess.run(
                [orbit_exe, "workspace", "index", "--db", str(scratch_db), str(ROOT)],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(idx.returncode, 0, idx.stderr + idx.stdout[:500])
            q = subprocess.run(
                [
                    orbit_exe,
                    "workspace",
                    "sql",
                    "--db",
                    str(scratch_db),
                    "-F",
                    "json",
                    "-f",
                    str(BRIDGE_SQL),
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(q.returncode, 0, q.stderr + q.stdout[:500])
            rows = json.loads(q.stdout)
            self.assertEqual(len(rows), len(RULES))
            for r in rows:
                self.assertGreaterEqual(
                    int(r["orbit_callers"]),
                    1,
                    f"guarded Python function lost all CALLS edges in Orbit: {r}",
                )
                self.assertEqual(
                    int(r["verified_theorems"]),
                    int(r["expected_theorems"]),
                    f"Lean theorem mismatch in DuckDB bridge: {r}",
                )
            # Confirm CALLS filter genuinely discriminates: module entrypoints like `main`
            # are DEFINED in files (`DEFINES` edge > 0) while uncalled definitions have 0 CALLS
            q_zero = subprocess.run(
                [
                    orbit_exe,
                    "workspace",
                    "sql",
                    "--db",
                    str(scratch_db),
                    "-F",
                    "json",
                    "SELECT COUNT(*) AS uncalled_defs FROM gl_definition d "
                    "WHERE d.file_path LIKE 'train/%' AND NOT EXISTS ("
                    "SELECT 1 FROM gl_edge e WHERE e.target_id = d.id AND e.relationship_kind = 'CALLS')",
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(q_zero.returncode, 0, q_zero.stderr)
            self.assertGreater(int(json.loads(q_zero.stdout)[0]["uncalled_defs"]), 0)


if __name__ == "__main__":
    unittest.main()
