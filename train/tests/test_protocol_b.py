"""CPU unit tests for protocol B (`train/PREREG.md` Draft 5).

    python -m unittest discover -s train/tests

Covers:
  - ADR-003 privacy / machine-path scrub across all publishable files in `train/`
  - `texts.py`: rebuilt unused texts (`unused_texts/<pid>.json` + `--from-rebuilt`)
  - `arms.py`: `MAP` + `C0` share reduction (`{1, 3/4, 1/2}`), `BUSY`, `RANDOM`
  - `c1.py`: carry-over pass, fallback re-selection pass, and fallback stop
  - `ablation.py`: two-stage discovery window selection, single-expert ban mask,
    `(rise_domain - rise_contrast) / removed_domain_weight` ranking, and overlap
  - `lora_gguf.py`: F32 and nearest-even BF16 GGUF round-trip and Tundra check
  - `model.py` & `trainer.py`: `ToyModel` with gradient checkpointing, verifying
    that per-step per-expert routed token & weight counts are recorded once per
    step (not doubled by backward recomputation, and not counted in `served()`
    or `start()`), resume from `save.pt`, and `choose_hyperparameters` rules
  - `evaluate.py`: `Head` mixer scoring, single-read `--open-test` guard, MMLU
    BPE boundary check (passing and failing cases) + 1-pass `first.<k>` scoring,
    and 4-gram repetition share
  - `rule.py`: `t_ppf_pure` accuracy, exact `2^16` sign-flip, `better` /
    `as good` / `undecided` including Draft 5's `(se == 0, mean == 0.01)` tie
    won by `better`, validation-to-test locked temperature, validation AND test
    agreement, `no harm elsewhere`, exact McNemar test, repetition flag, and
    gain per routed token
  - "Two Worlds" split-blindness test: altering `validation` and `test` data
    cannot change any pre-measurement role, arm, C1, or ablation output.
"""
from __future__ import annotations

import json
import math
import pathlib
import struct
import sys
import tempfile
import unittest
import weakref

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
TRAIN_DIR = HERE.parent
MAP_DIR = TRAIN_DIR.parent / "map"
sys.path[:0] = [str(TRAIN_DIR), str(MAP_DIR)]

import ablation
import arms
import c1
import common
import evaluate
import iq
import lora_gguf
import model as model_mod
import record as map_record
import rule
import trainer

common.limit_cpu(max_threads=4, reserve_cores=6)

DOMAINS = ["physics", "astronomy", "molecular_biology", "clinical_medicine"]
DOMAIN = "clinical_medicine"
CONTRAST = ["physics", "astronomy"]


def _pack_dump_bytes(ids: np.ndarray, weights: np.ndarray) -> bytes:
    """Serialize `[layers, routed, 8]` routing arrays into Strata's dump format."""
    layers, routed, k = ids.shape
    assert k == 8 and weights.shape == ids.shape
    chunks = []
    bf16_w = lora_gguf.bf16_bits(weights.astype(np.float32))
    for l in range(layers):
        hdr = struct.pack("<4i", l, 0, routed, 0)
        chunks.append(hdr)
        chunks.append(np.ascontiguousarray(ids[l], dtype="<u2").tobytes())
        chunks.append(np.ascontiguousarray(bf16_w[l], dtype="<u2").tobytes())
    return b"".join(chunks)


def _synthetic_discovery_pack(
    *,
    layers: int = 4,
    experts: int = 32,
    routed: int = 300,
    signal_experts: tuple[int, ...] = (3, 7),
    strong_signal: bool = True,
) -> tuple[list[dict], dict[str, np.ndarray], bytes]:
    """Create 96 synthetic discovery windows (12 groups x 2 windows x 4 domains)
    plus schema-4 `records` arrays and raw `dump.bin` bytes."""
    rng = np.random.default_rng(12345)
    windows = []
    for d in DOMAINS:
        for gi in range(12):
            grp = f"{d}-{gi:02d}"
            pid = 1000 * DOMAINS.index(d) + gi
            for wi in range(2):
                toks = [10 + ((pid + wi + p) % 40) for p in range(routed + 1)]
                windows.append(
                    {
                        "page_id": pid,
                        "window": wi,
                        "group": grp,
                        "domain": d,
                        "split": "discovery",
                        "title": f"Title {grp}",
                        "offset": wi * (routed + 1),
                        "ids_sha256": common.sha_bytes(
                            json.dumps(toks).encode("utf-8")
                        ),
                        "ids": toks,
                    }
                )

    total_pos = len(windows) * routed
    ids = np.zeros((layers, total_pos, 8), dtype=np.uint16)
    w = np.full((layers, total_pos, 8), 1.0 / 8.0, dtype=np.float32)

    for wi_idx, win in enumerate(windows):
        is_dom = win["domain"] == DOMAIN
        p0, p1 = wi_idx * routed, (wi_idx + 1) * routed
        for l in range(layers):
            for p in range(p0, p1):
                if strong_signal and is_dom and (p % 2 == 0):
                    base = list(signal_experts[:2]) + [
                        int(x)
                        for x in rng.choice(
                            [e for e in range(8, experts)], size=6, replace=False
                        )
                    ]
                else:
                    pool = (
                        [e for e in range(8, experts)]
                        if strong_signal
                        else list(range(experts))
                    )
                    base = [int(x) for x in rng.choice(pool, size=8, replace=False)]
                ids[l, p] = np.array(base[:8], dtype=np.uint16)

    flags = (
        np.ones(256, dtype=bool),  # no_digit
        np.ones(256, dtype=bool),  # letter
        np.zeros(256, dtype=bool),  # special
    )
    rec_n, rec_h, rec_w = [], [], []
    for k, win in enumerate(windows):
        sl = slice(k * routed, (k + 1) * routed)
        n, h, wt = map_record.window_record(
            win["ids"], ids[:, sl], w[:, sl], flags, None
        )
        rec_n.append(n)
        rec_h.append(h)
        rec_w.append(wt)

    records = {
        "schema": np.array(4),
        "masks": np.array(map_record.MASKS),
        "ids_sha256": np.array([x["ids_sha256"] for x in windows]),
        "n": np.array(rec_n),
        "hits": np.array(rec_h),
        "weight": np.array(rec_w),
    }
    raw_dump = _pack_dump_bytes(ids, w)
    return windows, records, raw_dump


def _minimal_gpt2_tokenizer_json(path: pathlib.Path) -> None:
    """Write a minimal Hugging Face `tokenizers` JSON file for unit tests."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    vocab = {"<unk>": 0, "Answer:": 1, "Question": 2, "A.": 3, "B.": 4, "C.": 5, "D.": 6}
    for i in range(7, 80):
        vocab[f"tok{i}"] = i
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(path))


class ScrubAndSettingsTest(unittest.TestCase):
    def test_no_private_identifiers_or_machine_paths_in_train_files(self):
        violations = common.scrub_check(TRAIN_DIR)
        self.assertEqual(violations, [])

    def test_local_example_has_all_documented_keys_and_no_real_paths(self):
        ex = json.loads((TRAIN_DIR / "local.example.json").read_text(encoding="utf-8"))
        keys = {k for k in ex if not k.startswith("_")}
        self.assertIn("dataset_dir", keys)
        self.assertIn("runs_dir", keys)
        self.assertIn("tundra_exe", keys)
        self.assertIn("mmlu_dir", keys)
        for k in keys:
            self.assertTrue(ex[k].startswith("PATH/TO/"), f"{k}: {ex[k]}")

    def test_from_rebuilt_rejects_tampered_unused_text_with_recomputed_sha(self):
        import texts

        expected_unused = json.loads(
            (TRAIN_DIR / "unused_sha256.json").read_text(encoding="utf-8")
        )
        self.assertEqual(len(expected_unused), 54)
        sample_pid_str, exp = next(iter(expected_unused.items()))
        pid = int(sample_pid_str)
        cand_row = {
            "revision_id": exp["revision_id"],
            "text_sha256": exp["extract3_sha256"],
        }
        tampered_text = "Tampered article body that was never in Wikipedia."
        tampered_saved = {
            "page_id": pid,
            "revision_id": exp["revision_id"],
            "extract3_sha256": exp["extract3_sha256"],
            "text_sha256": common.sha_bytes(tampered_text.encode("utf-8")),
            "text": tampered_text,
        }
        with self.assertRaises(SystemExit):
            texts.verify_rebuilt_unused_record(
                pid, tampered_saved, cand_row, expected_unused
            )


class ArmsAndC0ShareTest(unittest.TestCase):
    def test_c0_share_rounds_up_per_layer_and_keeps_busiest(self):
        pairs = [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5)]
        w = np.zeros((2, 16), dtype=np.float64)
        w[0, 1], w[0, 2], w[0, 3] = 1.0, 9.0, 5.0
        w[1, 4], w[1, 5] = 2.0, 8.0
        self.assertEqual(arms.apply_c0_share(pairs, 1.0, w), pairs)
        # Layer 0: ceil(3 * 0.5) = 2 -> keeps 2 (9.0) and 3 (5.0)
        # Layer 1: ceil(2 * 0.5) = 1 -> keeps 5 (8.0)
        self.assertEqual(arms.apply_c0_share(pairs, 0.5, w), [(0, 2), (0, 3), (1, 5)])
        # Layer 0: ceil(3 * 0.75) = 3; Layer 1: ceil(2 * 0.75) = 2
        self.assertEqual(arms.apply_c0_share(pairs, 0.75, w), pairs)

    def test_busy_and_random_respect_union_ratio_log_scale_and_tie_break(self):
        map_pairs = [(0, 0), (0, 1), (1, 2)]
        union_set = {(0, 0), (0, 1), (0, 5), (1, 2), (1, 6)}
        dom_w = np.zeros((2, 12), dtype=np.float64)
        dom_s = np.full((2, 12), 0.10, dtype=np.float64)
        con_s = np.full((2, 12), 0.10, dtype=np.float64)

        dom_w[0, 0] = 10.0
        dom_w[0, 1] = 4.0
        # Expert 5 is inside union (excluded); expert 3 exceeds ratio > 2.0 (excluded);
        # experts 2 and 4 tie on distance to 10.0 (both 10.0 -> tie goes to smaller index 2!).
        # For expert 1 (target 4.0): candidate 6 has weight 2.2 (closer linearly: 1.8 < 2.8,
        # farther on log scale: log(4/2.2)=0.598 > log(6.8/4)=0.531) vs candidate 7 at 6.8
        # -> log-scale rule MUST pick 7!
        dom_w[0, 5] = 10.0
        dom_w[0, 3] = 10.0
        dom_s[0, 3], con_s[0, 3] = 0.25, 0.10  # ratio 2.5 > 2.0
        dom_w[0, 2] = 10.0
        dom_w[0, 4] = 10.0
        dom_w[0, 6] = 2.2
        dom_w[0, 7] = 6.8

        dom_w[1, 2] = 6.0
        dom_w[1, 8] = 5.9

        busy = arms.build_busy(
            map_pairs, union_set, dom_w, dom_s, con_s, num_experts=12, max_ratio=2.0
        )
        self.assertEqual(busy, [(0, 2), (0, 7), (1, 8)])
        self.assertTrue(set(busy).isdisjoint(union_set))

        r0 = arms.build_random(map_pairs, union_set, num_experts=12, seed=0)
        r1 = arms.build_random(map_pairs, union_set, num_experts=12, seed=1)
        self.assertEqual(arms.per_layer_counts(r0), arms.per_layer_counts(map_pairs))
        self.assertEqual(arms.per_layer_counts(r1), arms.per_layer_counts(map_pairs))
        self.assertTrue(set(r0).isdisjoint(union_set))
        self.assertTrue(set(r1).isdisjoint(union_set))
        self.assertNotEqual(r0, r1)

    def test_arms_refuses_sub1_share_without_c1_and_null_c0_share(self):
        # 1) chosen_share: null in c0.json must fail cleanly with SystemExit (not TypeError)
        with self.assertRaises(SystemExit):
            arms.resolve_share_and_pack_weight(
                share_override=None,
                c0_data={"ok": False, "chosen_share": None},
                c1_data=None,
                domain=DOMAIN,
                contrast_domains=CONTRAST,
            )
        # 2) share < 1.0 without C1 pack_records must fail (never rank MAP by Balanced v3)
        with self.assertRaises(SystemExit):
            arms.resolve_share_and_pack_weight(
                share_override=0.75,
                c0_data=None,
                c1_data=None,
                domain=DOMAIN,
                contrast_domains=CONTRAST,
            )
        # 3) share == 1.0 without C1 is allowed
        sh, pw = arms.resolve_share_and_pack_weight(
            share_override=None,
            c0_data={"ok": True, "chosen_share": 1.0},
            c1_data=None,
            domain=DOMAIN,
            contrast_domains=CONTRAST,
        )
        self.assertEqual(sh, 1.0)
        self.assertIsNone(pw)


class CheckC1AndAblationTest(unittest.TestCase):
    def test_c1_pass_fallback_pass_and_stop(self):
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            tok_p = tdir / "tok.json"
            _minimal_gpt2_tokenizer_json(tok_p)

            # 1) Strong signal on experts (3, 7) -> open map containing (0, 3) passes C1 directly
            wins, rec, raw_dump = _synthetic_discovery_pack(
                signal_experts=(3, 7), strong_signal=True
            )
            rec_p = tdir / "records_pack.npz"
            dump_p = tdir / "dump.bin"
            np.savez_compressed(rec_p, **rec)
            dump_p.write_bytes(raw_dump)

            open_sel_good = {
                "sets": {
                    d: {"selected": [{"layer": 0, "expert": 3 if d == DOMAIN else 1}]}
                    for d in DOMAINS
                }
            }
            res1 = c1.evaluate_c1(
                rec_p,
                wins,
                dump_p,
                tok_p,
                open_sel_good,
                domain=DOMAIN,
                domains=DOMAINS,
                permutations=500,
                alpha=0.0125,
                routed_per_window=300,
            )
            self.assertEqual(res1["status"], "c1_passed")
            self.assertFalse(res1["fallback"])

            # 2) Open map points to dead expert (0, 1), while pack has strong signal on (3, 7)
            #    -> primary C1 fails, fallback re-selection finds (3, 7) and passes!
            open_sel_shifted = {
                "sets": {
                    d: {"selected": [{"layer": 0, "expert": 1}]} for d in DOMAINS
                }
            }
            res2 = c1.evaluate_c1(
                rec_p,
                wins,
                dump_p,
                tok_p,
                open_sel_shifted,
                domain=DOMAIN,
                domains=DOMAINS,
                permutations=500,
                alpha=0.0125,
                routed_per_window=300,
            )
            self.assertEqual(res2["status"], "fallback_passed")
            self.assertTrue(res2["fallback"])
            fb_clin = res2["selection"]["sets"][DOMAIN]["selected"]
            self.assertTrue(len(fb_clin) > 0)

            # 3) Pure uniform noise -> neither open map nor fallback passes -> clean stop
            wins_n, rec_n, dump_n = _synthetic_discovery_pack(strong_signal=False)
            rec_np = tdir / "records_noise.npz"
            dump_np = tdir / "dump_noise.bin"
            np.savez_compressed(rec_np, **rec_n)
            dump_np.write_bytes(dump_n)
            res3 = c1.evaluate_c1(
                rec_np,
                wins_n,
                dump_np,
                tok_p,
                open_sel_shifted,
                domain=DOMAIN,
                domains=DOMAINS,
                permutations=500,
                alpha=0.0125,
                routed_per_window=300,
            )
            self.assertEqual(res3["status"], "stopped")
            self.assertEqual(res3["result"], c1.STOP_MESSAGE)

    def test_ablation_windows_mask_ranking_and_overlap(self):
        wins, _, _ = _synthetic_discovery_pack()
        draw_by_dom = {}
        for d in DOMAINS:
            # Reverse keys to confirm key sorting governs Stage 1 and Stage 2
            draw_by_dom[d] = sorted(
                [
                    {
                        "group": f"{d}-{gi:02d}",
                        "split": "discovery",
                        "representative": 1000 * DOMAINS.index(d) + gi,
                        "key": f"{99 - gi:03d}",
                    }
                    for gi in range(12)
                ],
                key=lambda r: r["key"],
            )
        s1 = ablation.select_stage_windows(
            wins,
            draw_by_dom,
            domain=DOMAIN,
            contrast_domains=CONTRAST,
            domain_groups=8,
            contrast_groups_each=4,
            windows_per_group=1,
        )
        s2 = ablation.select_stage_windows(
            wins,
            draw_by_dom,
            domain=DOMAIN,
            contrast_domains=CONTRAST,
            domain_groups=12,
            contrast_groups_each=6,
            windows_per_group=2,
        )
        self.assertEqual(len(s1), 16)
        self.assertEqual(sum(w["ablation_pile"] == "domain" for w in s1), 8)
        self.assertEqual(sum(w["ablation_pile"] == "contrast" for w in s1), 8)
        self.assertEqual(s1[0]["group"], f"{DOMAIN}-11")  # first in reversed key order
        self.assertEqual(len(s2), 48)
        self.assertEqual(sum(w["ablation_pile"] == "domain" for w in s2), 24)
        self.assertEqual(sum(w["ablation_pile"] == "contrast" for w in s2), 24)

        mask_b = ablation.single_ban_mask(4, 8, 2, 5)
        arr = np.frombuffer(mask_b, dtype=np.uint8).reshape(4, 8)
        self.assertEqual(int(arr.sum()), 1)
        self.assertEqual(int(arr[2, 5]), 1)

        # Ranking: expert 1 causes large domain rise and zero contrast rise;
        # expert 2 causes equal rise on domain and contrast (net 0);
        # expert 3 causes moderate domain-specific rise at small weight -> highest per-unit!
        base_dom = np.array([2.0, 2.0])
        base_con = np.array([2.0, 2.0])
        cand_losses = {
            1: (np.array([2.10, 2.10]), np.array([2.00, 2.00])),  # net +0.10 / 0.10 = 1.0
            2: (np.array([2.20, 2.20]), np.array([2.20, 2.20])),  # net  0.00 / 0.10 = 0.0
            3: (np.array([2.06, 2.06]), np.array([2.00, 2.00])),  # net +0.06 / 0.02 = 3.0
        }
        rem_w = {1: 0.10, 2: 0.10, 3: 0.02}
        ranked = ablation.rank_layer_candidates(base_dom, base_con, cand_losses, rem_w)
        self.assertEqual([r["expert"] for r in ranked], [3, 1, 2])

        sel = ablation.select_ablation_arm({0: ranked}, [(0, 1), (0, 9)])
        self.assertEqual(sel["ABLATION"], [[0, 1], [0, 3]])
        self.assertEqual(sel["overlap_with_MAP_count"], 1)
        self.assertAlmostEqual(sel["overlap_with_MAP_share"], 0.5)

        # Verify base and removal passes keep STRATA_DBG_FEAT on identically
        with tempfile.TemporaryDirectory() as td:
            bdir = pathlib.Path(td) / "base"
            rdir = pathlib.Path(td) / "rem"
            bdir.mkdir()
            rdir.mkdir()
            env_base = ablation.build_ablation_pass_env(bdir, None)
            env_rem = ablation.build_ablation_pass_env(rdir, mask_b)
            self.assertIn("STRATA_DBG_FEAT", env_base)
            self.assertIn("STRATA_DBG_FEAT", env_rem)
            self.assertEqual(env_base["STRATA_DBG_FEAT_LAYERS"], "-1")
            self.assertEqual(env_rem["STRATA_DBG_FEAT_LAYERS"], "-1")
            self.assertIn("STRATA_DBG_EXPERT_MASK", env_rem)


class LoraGGUFAndTrainerTest(unittest.TestCase):
    def test_lora_gguf_f32_and_bf16_roundtrip_and_tundra_fingerprint(self):
        rng = np.random.default_rng(7)
        experts, hidden, ffn, rank = 8, 16, 12, 4
        z = {}
        for r, (n_in, n_out) in lora_gguf.shapes(hidden, ffn).items():
            z[f"1_3_{r}_a"] = rng.standard_normal((rank, n_in)).astype(np.float32)
            z[f"1_3_{r}_b"] = rng.standard_normal((n_out, rank)).astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            for dtype in ("f32", "bf16"):
                p = pathlib.Path(td) / f"test_{dtype}.gguf"
                rk = lora_gguf.write(z, p, "qwen4moe", experts, hidden, ffn, dtype=dtype)
                self.assertEqual(rk, rank)
                self.assertEqual(
                    lora_gguf.read_back(z, p, "qwen4moe", experts, hidden, ffn, dtype=dtype),
                    [],
                )
                # Build synthetic tundra_lora_check JSON report and verify against_tundra
                want, _ = lora_gguf.tensors(z, experts, hidden, ffn)
                pairs_rep = []
                for base in sorted({n[:-7] for n in want}):
                    a_s = lora_gguf.stored(want[base + ".lora_a"], dtype)
                    b_s = lora_gguf.stored(want[base + ".lora_b"], dtype)
                    pairs_rep.append(
                        {
                            "base": base,
                            "scale": 1.0,
                            "a_type": lora_gguf.TYPES[dtype],
                            "b_type": lora_gguf.TYPES[dtype],
                            "active": [3],
                            "slices": [
                                list(
                                    lora_gguf.fingerprint(a_s[3])
                                    + lora_gguf.fingerprint(b_s[3])
                                )
                            ],
                        }
                    )
                fake_tundra = {
                    "ok": True,
                    "alpha": float(rank),
                    "max_rank": rank,
                    "pairs": pairs_rep,
                }
                self.assertEqual(
                    lora_gguf.against_tundra(
                        z, fake_tundra, experts, hidden, ffn, dtype=dtype
                    ),
                    [],
                )

    def test_bf16_nearest_even_tie_breaking(self):
        # Exact halfway values between adjacent BF16 numbers must round to even LSB
        base_even = np.uint32(0x3F800000)  # 1.0 (LSB = 0, even)
        base_odd = np.uint32(0x3F810000)   # 1.0 + 2^-7 (LSB = 1, odd)
        half = np.uint32(0x00008000)
        x = np.array([base_even | half, base_odd | half], dtype=np.uint32).view(np.float32)
        bits = lora_gguf.bf16_bits(x)
        self.assertEqual(int(bits[0]), 0x3F80)  # kept even
        self.assertEqual(int(bits[1]), 0x3F82)  # rounded up to even

    def test_iq_decode_matches_gguf_quants_for_all_six_types(self):
        from gguf import quants as gq

        rng = np.random.default_rng(17)
        for typ, nbytes in iq.BYTES.items():
            # Build 2 blocks of non-zero bytes with valid finite FP16 super-block scale
            raw_np = rng.integers(0, 64, size=(2, nbytes), dtype=np.uint8)
            fp16_half = np.frombuffer(np.float16(0.25).tobytes(), dtype=np.uint8)
            if typ != 29:
                raw_np[:, :2] = fp16_half
            got = iq.decode(typ, torch.from_numpy(raw_np.reshape(-1))).numpy()
            want = gq.dequantize(raw_np.reshape(-1), typ).reshape(-1)
            self.assertEqual(got.shape, (512,))
            np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6, err_msg=f"IQ type {typ}")

    def test_toymodel_checkpoint_routing_log_and_resume(self):
        pairs = [(0, 1), (1, 2)]
        m = model_mod.ToyModel(
            vocab_size=32,
            hidden=16,
            ffn=24,
            layers=2,
            num_experts=6,
            top_k=2,
            train=pairs,
            rank=4,
            seed=0,
        )
        # Verify single-count per-step logging even with gradient checkpointing active
        rng = np.random.default_rng(0)

        def make_win(dom: str, grp: str, idx: int):
            return {
                "domain": dom,
                "group": grp,
                "page_id": idx + 1,
                "index": 0,
                "ids": rng.integers(0, 32, size=20).tolist(),
            }

        windows = {
            "train_domain": [make_win(DOMAIN, "cm-0", i) for i in range(4)],
            "held_out_domain": [make_win(DOMAIN, f"cm-h{i}", 10 + i) for i in range(4)],
            "train_kl": [make_win("physics", "ph-0", 20 + i) for i in range(4)],
            "held_out_other": [
                make_win("physics", "ph-h0", 30),
                make_win("astronomy", "as-h0", 31),
                make_win("molecular_biology", "mb-h0", 32),
            ],
        }
        roles_meta = {
            "roles": {
                "held_out_domain": {
                    "groups": [{"group": f"cm-h{i}", "split": "unused"} for i in range(4)]
                }
            }
        }
        train_cfg = {
            "windows_domain": 1,
            "windows_kl": 1,
            "warmup": 2,
            "clip": 1.0,
            "weight_decay": 0.0,
            "log_every": 2,
            "eval_every": 2,
            "eval_batch": 2,
            "save_every": 1,
        }
        rep_cfg = {
            "ngram": 4,
            "prompt_tokens": 8,
            "new_tokens": 8,
            "sample_temperature": 0.7,
            "sample_seed": 0,
            "eval_prompts": 2,
        }

        with tempfile.TemporaryDirectory() as td:
            rdir = pathlib.Path(td) / "run0"
            setup = {
                "arm": "MAP",
                "seed": 0,
                "rate": 0.01,
                "steps": 4,
                "stop": 4,
                "kl": 0.1,
                "rank": 4,
                "n_experts": len(pairs),
            }
            done = trainer.execute_training_run(
                m,
                pairs=pairs,
                roles_meta=roles_meta,
                windows=windows,
                run_dir=rdir,
                setup=setup,
                counted_from=4,
                train_cfg=train_cfg,
                rep_cfg=rep_cfg,
                arch="qwen4moe",
                model_dims=(6, 16, 24),
            )
            tok_lines = [
                json.loads(x)
                for x in (rdir / "expert_tokens.jsonl").read_text(encoding="utf-8").splitlines()
                if x.strip()
            ]
            self.assertEqual(len(tok_lines), 4)
            # In each step, seq_len = 20 - 2 = 18 positions per window.
            # A single expert can be routed at most 18 times on the 1 domain window
            # (if backward recomputation double-counted, it could exceed 18!).
            for row in tok_lines:
                for ek, ev in row["experts"].items():
                    self.assertLessEqual(ev["domain_tokens"], 18)
                    self.assertLessEqual(ev["kl_tokens"], 18)
                    self.assertGreaterEqual(ev["domain_tokens"], ev["domain_counted_tokens"])

            # Sum over steps in expert_tokens.jsonl must equal done.json's cumulative total
            sum_from_steps = sum(r["domain_routed_tokens"] for r in tok_lines)
            self.assertEqual(
                done["routing_summary"]["total_domain_routed_tokens"], sum_from_steps
            )
            self.assertTrue((rdir / "lora.gguf").is_file())
            self.assertEqual(
                lora_gguf.read_back(
                    dict(np.load(rdir / "delta.npz")),
                    rdir / "lora.gguf",
                    "qwen4moe",
                    6,
                    16,
                    24,
                ),
                [],
            )
            # Stale done.json with different rate/pairs must be refused
            with self.assertRaises(SystemExit):
                trainer.check_done_matches_setup(
                    rdir / "done.json", {**setup, "rate": 0.99}
                )

            # Simulate interrupted run after save.pt at step 2 with an extra trailing
            # step 3 line in expert_tokens.jsonl -> resume MUST truncate to step 2 and
            # finish cleanly at step 4 with no duplicate steps!
            rdir2 = pathlib.Path(td) / "run_resume"
            train_cfg_s2 = {**train_cfg, "save_every": 2}
            m_part = model_mod.ToyModel(
                vocab_size=32, hidden=16, ffn=24, layers=2, num_experts=6, top_k=2, train=pairs, rank=4, seed=0
            )
            setup_part = {**setup, "stop": 2}
            trainer.execute_training_run(
                m_part,
                pairs=pairs,
                roles_meta=roles_meta,
                windows=windows,
                run_dir=rdir2,
                setup=setup_part,
                counted_from=4,
                train_cfg=train_cfg_s2,
                rep_cfg=None,
                arch="qwen4moe",
                model_dims=(6, 16, 24),
            )
            # Reconstruct a live save.pt at step 2 for a stop=4 run, plus a duplicate step-3 line
            (rdir2 / "done.json").unlink()
            full_setup = {**setup, "stop": 4, "pairs_sha256": trainer.pairs_sha256(pairs)}
            opt_tmp = torch.optim.AdamW([p for p in m_part.parameters() if p.requires_grad], lr=0.01)
            tok_2 = [
                json.loads(x)
                for x in (rdir2 / "expert_tokens.jsonl").read_text(encoding="utf-8").splitlines()
                if x.strip()
            ]
            rt_2 = {f"{l}_{e}": {k: 0 for k in tok_2[0]["experts"][f"{l}_{e}"]} for l, e in pairs}
            for row in tok_2:
                for ek, ev in row["experts"].items():
                    for fk, fv in ev.items():
                        rt_2[ek][fk] += fv
            torch.save(
                {
                    "setup": json.dumps(full_setup, sort_keys=True),
                    "step": 2,
                    "adapter": m_part.adapter(),
                    "optimizer": opt_tmp.state_dict(),
                    "routing_totals": rt_2,
                },
                rdir2 / "save.pt",
            )
            # Append an orphaned step-3 line (simulating crash between step 3 token log and step 4 save.pt)
            with open(rdir2 / "expert_tokens.jsonl", "a", encoding="utf-8") as tf:
                tf.write(json.dumps({**tok_2[-1], "step": 3, "domain_routed_tokens": 999}) + "\n")
            m_res = model_mod.ToyModel(
                vocab_size=32, hidden=16, ffn=24, layers=2, num_experts=6, top_k=2, train=pairs, rank=4, seed=0
            )
            done_res = trainer.execute_training_run(
                m_res,
                pairs=pairs,
                roles_meta=roles_meta,
                windows=windows,
                run_dir=rdir2,
                setup=setup,
                counted_from=4,
                train_cfg=train_cfg_s2,
                rep_cfg=None,
                arch="qwen4moe",
                model_dims=(6, 16, 24),
            )
            res_lines = [
                json.loads(x)
                for x in (rdir2 / "expert_tokens.jsonl").read_text(encoding="utf-8").splitlines()
                if x.strip()
            ]
            self.assertEqual([int(r["step"]) for r in res_lines], [1, 2, 3, 4])
            self.assertEqual(
                sum(r["domain_routed_tokens"] for r in res_lines),
                done_res["routing_summary"]["total_domain_routed_tokens"],
            )

    def test_c0_frees_model_on_oom_before_next_share_and_checks_expert_gap(self):
        class FakeOOM(RuntimeError):
            pass

        class DummyObj:
            pass

        refs: list[weakref.ReferenceType] = []
        w = np.ones((1, 8), dtype=np.float64)

        def measure(sub_pairs):
            if len(sub_pairs) == 4:
                # Assert nothing exists yet, allocate model + optimizer, then simulate OOM
                m_obj = DummyObj()
                opt_obj = DummyObj()
                refs.extend([weakref.ref(m_obj), weakref.ref(opt_obj)])
                raise FakeOOM("simulated CUDA OOM on 1.0 share")
            # Before constructing the 0.75 model, the failed 1.0 objects MUST already be freed!
            self.assertIsNone(refs[0]())
            self.assertIsNone(refs[1]())
            return DummyObj(), DummyObj(), 1.5, 24.0, True

        chosen, attempts = trainer.run_c0_shares(
            [1.0, 0.75, 0.5],
            [(0, 0), (0, 1), (0, 2), (0, 3)],
            w,
            measure,
            limit_gb=30.0,
            oom_exc_type=FakeOOM,
        )
        self.assertEqual(chosen, 0.75)
        self.assertEqual(len(attempts), 2)
        self.assertTrue(attempts[0]["oom"])
        self.assertTrue(attempts[1]["fits"])

        # Also test model_mod.check_original_expert_gap (`original.max_gap = 0.6`)
        orig = {r: np.ones((4, 4), dtype=np.float32) for r in ("gate", "up", "down")}
        close_srv = {r: np.full((4, 4), 0.85, dtype=np.float32) for r in ("gate", "up", "down")}
        far_srv = {r: np.full((4, 4), -1.0, dtype=np.float32) for r in ("gate", "up", "down")}
        gaps = model_mod.check_original_expert_gap(
            orig, close_srv, layer=0, expert=1, max_gap=0.6
        )
        self.assertLess(gaps["gate"], 0.6)
        with self.assertRaises(RuntimeError):
            model_mod.check_original_expert_gap(
                orig, far_srv, layer=0, expert=1, max_gap=0.6
            )

    def test_hyperparameter_search_rule(self):
        # 0.001 improves by -0.05 at step 100; 0.0003 improves only by -0.02
        # -> 0.0001 must NOT be run (since 0.0003 was not the best!).
        # Then KL=0 has harm +0.03 (> 0.01), KL=0.1 has harm +0.008 (<= 0.01) -> picks KL=0.1!
        calls = []

        def fake_run(rate: float, stop: int, kl: float):
            calls.append((rate, stop, kl))
            if kl == 0.0 and rate == 0.001:
                return "OK", {
                    0: {"domain": [3.0, 3.0], "physics": [2.5, 2.5]},
                    50: {"domain": [2.98, 2.98], "physics": [2.51, 2.51]},
                    100: {"domain": [2.95, 2.95], "physics": [2.53, 2.53]},
                    150: {"domain": [2.96, 2.96], "physics": [2.54, 2.54]},
                }
            if kl == 0.0 and rate == 0.0003:
                return "OK", {
                    0: {"domain": [3.0, 3.0], "physics": [2.5, 2.5]},
                    100: {"domain": [2.98, 2.98], "physics": [2.50, 2.50]},
                }
            if kl == 0.1 and rate == 0.001 and stop == 100:
                return "OK", {
                    0: {"domain": [3.0, 3.0], "physics": [2.5, 2.5]},
                    100: {"domain": [2.955, 2.955], "physics": [2.508, 2.508]},
                }
            raise AssertionError(f"unexpected search call {(rate, stop, kl)}")

        res = trainer.choose_hyperparameters(
            fake_run,
            rates=[0.001, 0.0003, 0.0001],
            steps=150,
            kl_weights=[0.0, 0.1, 0.3, 1.0, 3.0],
            harm_limit=0.01,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["rate"], 0.001)
        self.assertEqual(res["stop"], 100)
        self.assertEqual(res["kl"], 0.1)
        self.assertTrue(res["kl_enough"])
        self.assertEqual(calls, [(0.001, 150, 0.0), (0.0003, 150, 0.0), (0.001, 100, 0.1)])

        # 2) When neither 0.001 nor 0.0003 improves on step 0, 0.0001 MUST NOT run and ok=False
        no_imp_calls = []

        def no_improve_run(rate: float, stop: int, kl: float):
            no_imp_calls.append(rate)
            return "OK", {
                0: {"domain": [3.0, 3.0], "physics": [2.5, 2.5]},
                100: {"domain": [3.02, 3.02], "physics": [2.50, 2.50]},
            }

        res_no = trainer.choose_hyperparameters(
            no_improve_run,
            rates=[0.001, 0.0003, 0.0001],
            steps=150,
            kl_weights=[0.0, 0.1, 0.3, 1.0, 3.0],
            harm_limit=0.01,
        )
        self.assertFalse(res_no["ok"])
        self.assertEqual(no_imp_calls, [0.001, 0.0003])

        # 3) All 3 rates run when 0.0003 beats 0.001, and if no KL weight keeps harm <= 0.01,
        #    at most 7 runs execute in total (3 rate runs + 4 nonzero KL runs) and ok=False
        max_calls = []

        def worst_case_run(rate: float, stop: int, kl: float):
            max_calls.append((rate, stop, kl))
            dom_100 = {0.001: 2.97, 0.0003: 2.94, 0.0001: 2.96}[rate]
            return "OK", {
                0: {"domain": [3.0, 3.0], "physics": [2.5, 2.5]},
                100: {"domain": [dom_100, dom_100], "physics": [2.55, 2.55]},  # +0.05 > 0.01
            }

        res_wc = trainer.choose_hyperparameters(
            worst_case_run,
            rates=[0.001, 0.0003, 0.0001],
            steps=150,
            kl_weights=[0.0, 0.1, 0.3, 1.0, 3.0],
            harm_limit=0.01,
        )
        self.assertFalse(res_wc["ok"])
        self.assertFalse(res_wc["kl_enough"])
        self.assertIsNone(res_wc["kl"])
        self.assertEqual(len(max_calls), 7)

        # 4) C0 step-0 parity gate (pass / fail mean / fail single window / block search) & time helper
        par_ok = trainer.compare_step0_losses(
            [2.41, 2.52, 2.63], [2.40, 2.53, 2.62], [2.415, 2.525, 2.635]
        )
        self.assertTrue(par_ok["ok"])
        self.assertEqual(par_ok["n_windows"], 3)
        self.assertAlmostEqual(par_ok["max_abs_diff"], 0.01, places=6)
        # Every window within 0.033 (+0.02), but |mean_diff| = 0.02 > 0.01 -> MUST fail
        par_bad_mean = trainer.compare_step0_losses([2.42, 2.52, 2.62], [2.40, 2.50, 2.60])
        self.assertFalse(par_bad_mean["ok"])
        # Mean diff = 0.0 <= 0.01, but single-window |diff| = 0.04 > 0.033 -> MUST fail
        par_bad_win = trainer.compare_step0_losses([2.44, 2.46, 2.60], [2.40, 2.50, 2.60])
        self.assertFalse(par_bad_win["ok"])
        with tempfile.TemporaryDirectory() as td_c0:
            c0_p = pathlib.Path(td_c0) / "c0.json"
            c0_p.write_text(
                json.dumps({"ok": False, "chosen_share": 1.0, "step0_parity": par_bad_mean}),
                encoding="utf-8",
            )
            with self.assertRaises(SystemExit):
                trainer.require_passing_c0(c0_p)
            c0_p.write_text(
                json.dumps({"ok": True, "chosen_share": 1.0, "step0_parity": par_ok}),
                encoding="utf-8",
            )
            self.assertEqual(trainer.require_passing_c0(c0_p)["chosen_share"], 1.0)
        est = trainer.c0_time_estimates(36.0, steps=300)
        self.assertAlmostEqual(est["one_run_hours"], 3.0)
        self.assertAlmostEqual(est["search_max_7_runs_hours"], 21.0)
        self.assertAlmostEqual(est["suite_12_main_runs_hours"], 36.0)


class EvaluateAndRuleTest(unittest.TestCase):
    def test_mmlu_bpe_boundary_check_and_logit_scoring(self):
        letters = {"A": 357, "B": 417, "C": 351, "D": 414}
        questions = [
            {
                "subset": "clinical_knowledge",
                "question": "Which organ pumps blood?",
                "choices": ["Liver", "Heart", "Lung", "Kidney"],
                "answer": 1,
            },
            {
                "subset": "college_medicine",
                "question": "Normal human body temperature is near?",
                "choices": ["37 C", "20 C", "50 C", "10 C"],
                "answer": 0,
            },
        ]

        # Clean whitespace-like encoder where ' A'..' D' append cleanly
        def good_encode(s: str) -> list[int]:
            for L, lid in letters.items():
                if s == " " + L:
                    return [lid]
                if s.endswith("\nAnswer: " + L):
                    return good_encode(s[: -len(" " + L)]) + [lid]
            return [10 + (ord(c) % 50) for c in s[:16]]

        pids = evaluate.verify_mmlu_bpe_boundary(good_encode, questions, letters)
        self.assertEqual(len(pids), 2)

        # Broken encoder that merges 'Answer: A' into a single token -> MUST fail!
        def merging_encode(s: str) -> list[int]:
            if s in (" A", " B", " C", " D"):
                return [letters[s[1]]]
            if s.endswith("Answer: A"):
                return [999]
            return [1, 2, 3]

        with self.assertRaises(ValueError):
            evaluate.verify_mmlu_bpe_boundary(merging_encode, questions, letters)

        # Test 1-pass F32 first-logits scoring
        with tempfile.TemporaryDirectory() as td:
            pref = pathlib.Path(td) / "first"
            v0 = np.zeros(512, dtype=np.float32)
            v0[417] = 5.0  # B (correct for Q0)
            v0.tofile(f"{pref}.0")
            v1 = np.zeros(512, dtype=np.float32)
            v1[351] = 4.0  # C (wrong for Q1, gold is A)
            v1.tofile(f"{pref}.1")
            res = evaluate.score_mmlu_logits_dir(pref, questions, letters)
            self.assertEqual(res["n_questions"], 2)
            self.assertEqual(res["n_correct"], 1)
            self.assertAlmostEqual(res["accuracy"], 0.5)
            self.assertEqual(res["items"][0]["predicted"], "B")
            self.assertEqual(res["items"][1]["predicted"], "C")
            # Extra stale first.2 file or mismatched request_token_counts MUST be rejected
            with self.assertRaises(ValueError):
                evaluate.score_mmlu_logits_dir(
                    pref,
                    questions,
                    letters,
                    request_token_counts=[10, 12],
                    expected_token_counts=[10, 99],
                )
            v1.tofile(f"{pref}.2")
            with self.assertRaises(ValueError):
                evaluate.score_mmlu_logits_dir(pref, questions, letters)

    def test_single_read_test_gate_blocks_unopened_or_incomplete_validation(self):
        with tempfile.TemporaryDirectory() as td:
            eroot = pathlib.Path(td)
            with self.assertRaises(SystemExit):
                evaluate.require_test_gate(eroot, [0, 1, 2], open_test=False)
            with self.assertRaises(SystemExit):
                evaluate.require_test_gate(eroot, [0, 1, 2], open_test=True)
            for m in ["served"] + [f"{a}_s{s}" for a in evaluate.MAIN_ARMS for s in (0, 1, 2)]:
                p = eroot / "validation" / m / "score.npz"
                p.parent.mkdir(parents=True, exist_ok=True)
                np.savez(p, lp=np.zeros((2, 4)))
            # Now passes without raising
            evaluate.require_test_gate(eroot, [0, 1, 2], open_test=True)

    def test_repeated_4gram_share_and_head_scoring(self):
        # Top-k sampler check: with top_k=2, sampled tokens can only come from the top-2 logits
        class FixedLogitModel:
            def served(self):
                return torch.no_grad()

            def states(self, seq):
                return seq.float().unsqueeze(-1)

            def logits(self, h):
                z = torch.full((h.shape[0], 1, 10), -100.0)
                z[:, 0, 3] = 5.0
                z[:, 0, 7] = 4.5
                z[:, 0, 1] = 4.0  # 3rd best: excluded when top_k=2!
                return z

        sampled_topk = trainer.generate_continuations(
            FixedLogitModel(),
            [[1, 2], [2, 3]],
            new_tokens=20,
            temperature=0.7,
            top_k=2,
            seed=0,
        )
        self.assertTrue(all(tok in (3, 7) for row in sampled_topk for tok in row))
        self.assertEqual(trainer.repeated_ngram_share([1, 2, 3, 4, 5, 6, 7, 8], 4), 0.0)
        # [1, 2, 3, 4, 1, 2, 3, 4]: 5 4-grams, the 5th (1,2,3,4) was seen at 0 -> 1/5 = 0.2
        self.assertAlmostEqual(
            trainer.repeated_ngram_share([1, 2, 3, 4, 1, 2, 3, 4], 4), 0.2
        )

        # Synthetic Head test (streams=2, hidden=4, vocab=10)
        rng = np.random.default_rng(9)
        tensors = {
            "norm": np.ones(8, dtype=np.float32),
            "down": rng.standard_normal((4, 8)).astype(np.float32) * 0.1,
            "up": rng.standard_normal((8, 4)).astype(np.float32) * 0.1,
            "out": rng.standard_normal((10, 4)).astype(np.float32) * 0.1,
        }
        head = evaluate.Head(None, dev="cpu", tensors=tensors, streams=2, hidden=4)
        wins = [
            {
                "domain": DOMAIN,
                "group": "g0",
                "page_id": 1,
                "window": 0,
                "ids_sha256": "abc",
                "ids": [1, 2, 3, 4, 5, 6, 7, 8],  # T = 6, counted_from = 2 -> 4 scored positions
            }
        ]
        with tempfile.TemporaryDirectory() as td:
            sp = pathlib.Path(td) / "states.bin"
            raw_f32 = rng.standard_normal((1, 6, 8)).astype(np.float32)
            lora_gguf.bf16_bits(raw_f32).tofile(sp)
            sc = evaluate.score_states_file(head, sp, wins, [1.0, 1.1], counted_from=2)
            self.assertEqual(sc["lp"].shape, (1, 4))
            self.assertEqual(sc["lpt"].shape, (2, 1, 4))
            np.testing.assert_allclose(sc["lp"], sc["lpt"][0], atol=1e-6)

    def test_student_t_ppf_pure_matches_known_values_and_scipy(self):
        # Analytical df=1 Cauchy quantile: tan(pi * (0.90 - 0.5))
        self.assertAlmostEqual(
            rule.t_ppf_pure(0.90, 1), math.tan(0.4 * math.pi), places=13
        )
        # Known df=15 quantiles
        self.assertAlmostEqual(rule.t_ppf_pure(0.95, 15), 1.7530503556925547, places=11)
        self.assertAlmostEqual(rule.t_ppf_pure(0.975, 15), 2.131449545559323, places=11)
        try:
            from scipy import stats

            for df in (1, 3, 7, 15, 31):
                for q in (0.90, 0.95, 0.975, 0.99):
                    self.assertAlmostEqual(
                        rule.t_ppf_pure(q, df), float(stats.t.ppf(q, df)), places=9
                    )
        except ImportError:
            pass

    def test_rule_verdicts_tie_priority_agreement_mcnemar_and_tokens(self):
        # 1) Draft 5 boundary tie: zero spread and mean(d) == 0.01 satisfies BOTH
        #    `better` (mean >= 0.01, p = 2^-16 <= 0.05/3) and `as good` (CI = [0.01, 0.01]);
        #    `better` MUST win!
        tie_res = rule.compare_against_opponent(np.full(16, 0.01))
        self.assertEqual(tie_res["verdict"], "better")

        # 2) Tight zero difference -> `as good`
        eq_res = rule.compare_against_opponent(np.full(16, 0.002))
        self.assertEqual(eq_res["verdict"], "as good")

        # 3) Noisy wide difference -> `undecided`
        noisy = np.array([0.05, -0.04] * 8, dtype=np.float64)
        self.assertEqual(rule.compare_against_opponent(noisy)["verdict"], "undecided")

        # 4) Full end-to-end table test where validation and test agree vs disagree:
        #    - MAP gains 0.04 on domain (both splits -> training_works = True)
        #    - BUSY gains 0.01 -> d = +0.03 on both splits -> `better`
        #    - RANDOM gains 0.039 -> d = +0.001 on both splits -> `as good`
        #    - ABLATION gains 0.01 on validation (`better`), 0.039 on test (`as good`)
        #      -> disagreement -> agreed_verdict MUST be `undecided`!
        seeds = [0, 1, 2]
        base = np.full(16, 2.50, dtype=np.float64)
        tables = {"validation": {"temp": {}, "raw": {}}, "test": {"temp": {}, "raw": {}}}
        for sp in ("validation", "test"):
            for how in ("temp", "raw"):
                t = {"served": {d: base.copy() for d in DOMAINS}}
                for s in seeds:
                    t[f"MAP_s{s}"] = {
                        d: (base - 0.04 if d == DOMAIN else base + 0.002) for d in DOMAINS
                    }
                    t[f"BUSY_s{s}"] = {
                        d: (base - 0.01 if d == DOMAIN else base + 0.001) for d in DOMAINS
                    }
                    t[f"RANDOM_s{s}"] = {
                        d: (base - 0.039 if d == DOMAIN else base + 0.001) for d in DOMAINS
                    }
                    abl_gain = 0.01 if sp == "validation" else 0.039
                    t[f"ABLATION_s{s}"] = {
                        d: (base - abl_gain if d == DOMAIN else base + 0.02)
                        for d in DOMAINS
                    }
                tables[sp][how] = t

        routed = {
            f"{a}_s{s}": {
                "total_domain_routed_tokens": 10_000,
                "total_domain_counted_routed_tokens": 7_500,
                "total_domain_routed_weight": 1250.0,
            }
            for a in rule.MAIN_ARMS
            for s in seeds
        }
        rep = rule.evaluate_loss_tables(
            tables,
            domain=DOMAIN,
            domains=DOMAINS,
            seeds=seeds,
            rule_cfg=common.S["rule"],
            routed_tokens_by_model=routed,
        )
        v = rep["verdicts"]
        self.assertTrue(v["1_training_works"])
        self.assertEqual(v["2_comparisons"]["BUSY"]["agreed_verdict"], "better")
        self.assertEqual(v["2_comparisons"]["RANDOM"]["agreed_verdict"], "as good")
        self.assertEqual(v["2_comparisons"]["ABLATION"]["validation"], "better")
        self.assertEqual(v["2_comparisons"]["ABLATION"]["test"], "as good")
        self.assertEqual(v["2_comparisons"]["ABLATION"]["agreed_verdict"], "undecided")
        self.assertTrue(v["3_MAP_no_harm_elsewhere"])
        self.assertFalse(v["3_no_harm_elsewhere"]["ABLATION"]["passes"])
        # 0.04 nats over 10,000 routed tokens = 0.004 nats per 1k routed tokens
        self.assertAlmostEqual(
            rep["5_routed_tokens_and_gain"]["MAP"]["test_gain_per_1k_routed_tokens"],
            0.004,
        )

        # 5) Exact McNemar & repetition summary checks
        mc = rule.mcnemar_exact_p([1] * 10 + [0] * 2, [0] * 10 + [0] * 2)
        # 10 discordant pairs (10 vs 0): p = 2 * (1/2)^10 = 1/512 = 0.001953125
        self.assertAlmostEqual(mc["p"], 1.0 / 512.0)

        rep_beside = rule.summarize_repetition_beside(
            {
                "served": {
                    "greedy_mean": 0.10,
                    "sampled_mean": 0.04,
                    "domain_greedy_mean": 0.11,
                    "other_greedy_mean": 0.09,
                },
                **{
                    f"MAP_s{s}": {
                        "greedy_mean": 0.13,
                        "sampled_mean": 0.05,
                        "domain_greedy_mean": 0.14,
                        "other_greedy_mean": 0.12,
                    }
                    for s in seeds
                },
                **{
                    f"BUSY_s{s}": {
                        "greedy_mean": 0.17,
                        "sampled_mean": 0.06,
                        "domain_greedy_mean": 0.19,
                        "other_greedy_mean": 0.14,
                    }
                    for s in seeds
                },
                **{f"RANDOM_s{s}": {"greedy_mean": 0.10, "sampled_mean": 0.04} for s in seeds},
                **{f"ABLATION_s{s}": {"greedy_mean": 0.11, "sampled_mean": 0.04} for s in seeds},
            },
            seeds,
            excess_limit=0.05,
        )
        self.assertFalse(rep_beside["arms"]["MAP"]["repetitive"])
        self.assertTrue(rep_beside["arms"]["BUSY"]["repetitive"])
        self.assertAlmostEqual(rep_beside["arms"]["MAP"]["domain_greedy_mean"], 0.14)
        self.assertAlmostEqual(rep_beside["arms"]["MAP"]["other_greedy_mean"], 0.12)


class TwoWorldsSplitBlindnessTest(unittest.TestCase):
    """Port of Game Dev Studio's 'two worlds' non-interference test:
    mutating validation and test records/articles in World B while keeping
    discovery and unused identical to World A must yield bit-for-bit identical
    training roles, arm selections, and ablation window plans."""

    def test_pre_measurement_choices_are_blind_to_validation_and_test(self):
        import texts

        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            tok_p = tdir / "tok.json"
            _minimal_gpt2_tokenizer_json(tok_p)
            # Base 96-window discovery pack dump for C1 fallback re-selection
            c1_wins_base, c1_rec_base, c1_raw_dump = _synthetic_discovery_pack(
                layers=2, experts=16, routed=280, signal_experts=(3, 7), strong_signal=True
            )
            dump_p = tdir / "dump.bin"
            dump_p.write_bytes(c1_raw_dump)

            def make_world(poison_val_test: bool):
                draw = {}
                w_doms, w_splits = [], []
                disc_wins = []
                rng = np.random.default_rng(42)
                n_list, h_list, w_list = [], [], []
                for d in DOMAINS:
                    rows = []
                    for gi, sp in enumerate(
                        ["discovery"] * 12
                        + ["validation"] * 16
                        + ["test"] * 16
                        + ["unused"] * 6
                    ):
                        pid = 1000 * DOMAINS.index(d) + gi
                        grp = f"{d}-{gi:02d}"
                        is_closed = sp in ("validation", "test")
                        title = f"POISON_{pid}" if (poison_val_test and is_closed) else f"Clean_{pid}"
                        # Mutate closed splits' sort keys as well (shifted before '000' if unguarded!)
                        key = f"000_POISON_{99 - gi:02d}" if (poison_val_test and is_closed) else f"K_{gi:03d}"
                        rows.append(
                            {
                                "split": sp,
                                "group": grp,
                                "representative": pid,
                                "title": title,
                                "key": key,
                            }
                        )
                        if sp != "unused":
                            for wi in range(2):
                                w_doms.append(d)
                                w_splits.append(sp)
                                base_h = rng.integers(15, 25, size=(4, 2, 16), dtype=np.uint32)
                                base_w = rng.integers(4000, 9000, size=(4, 2, 16), dtype=np.uint64)
                                if poison_val_test and is_closed:
                                    n_list.append([50000, 50000, 50000, -1])
                                    # Skewed contrast hits: 0 on experts 0..13, huge on 14..15
                                    # -> if contrast closed rows leak, experts 5..13 drop contrast_share
                                    # near 0 and FAIL `domain_share <= 2.0 * contrast_share`!
                                    skew_h = np.zeros((4, 2, 16), dtype=np.uint32)
                                    skew_h[:, :, 14:] = 50000
                                    skew_w = np.zeros((4, 2, 16), dtype=np.uint64)
                                    for e_i in range(16):
                                        skew_w[:, :, e_i] = (e_i + 1) * 10_000_000
                                    h_list.append(skew_h)
                                    w_list.append(skew_w)
                                else:
                                    n_list.append([500, 500, 500, -1])
                                    h_list.append(base_h)
                                    w_list.append(base_w)
                                if sp == "discovery":
                                    disc_wins.append(
                                        {
                                            "page_id": pid,
                                            "window": wi,
                                            "group": grp,
                                            "domain": d,
                                            "split": "discovery",
                                        }
                                    )
                    if poison_val_test:
                        # Reverse raw row list order on World B to catch order dependence
                        rows = list(reversed(rows))
                    draw[d] = rows

                rec = {
                    "masks": np.array(map_record.MASKS),
                    "n": np.array(n_list, dtype=np.int64),
                    "hits": np.array(h_list, dtype=np.uint32),
                    "weight": np.array(w_list, dtype=np.uint64),
                }
                rs = texts.roles(draw, DOMAIN, DOMAINS, 5, 3)
                stats = arms.discovery_routing_stats(
                    rec, w_doms, w_splits, domain=DOMAIN, contrast_domains=CONTRAST
                )
                map_p = [(0, 1), (0, 2), (1, 3)]
                union_s = {(0, 1), (0, 2), (1, 3), (1, 4)}
                busy = arms.build_busy(
                    map_p,
                    union_s,
                    stats["domain_weight"],
                    stats["domain_share"],
                    stats["contrast_share"],
                    num_experts=16,
                )
                rand0 = arms.build_random(map_p, union_s, num_experts=16, seed=0)
                ab_cands = ablation.candidates_from_pack_routing(
                    stats["domain_weight"], [0, 1], per_layer=6
                )
                s1_plan = ablation.select_stage_windows(
                    disc_wins,
                    draw,
                    domain=DOMAIN,
                    contrast_domains=CONTRAST,
                    domain_groups=8,
                    contrast_groups_each=4,
                    windows_per_group=1,
                )
                s2_plan = ablation.select_stage_windows(
                    disc_wins,
                    draw,
                    domain=DOMAIN,
                    contrast_domains=CONTRAST,
                    domain_groups=12,
                    contrast_groups_each=6,
                    windows_per_group=2,
                )
                # C1 fallback re-selection on pack discovery windows
                rec_p = tdir / f"c1_rec_{int(poison_val_test)}.npz"
                np.savez_compressed(rec_p, **c1_rec_base)
                shifted_open = {
                    "sets": {d: {"selected": [{"layer": 0, "expert": 1}]} for d in DOMAINS}
                }
                c1_res = c1.evaluate_c1(
                    rec_p,
                    c1_wins_base,
                    dump_p,
                    tok_p,
                    shifted_open,
                    domain=DOMAIN,
                    domains=DOMAINS,
                    permutations=200,
                    alpha=0.0125,
                    routed_per_window=280,
                )
                self.assertEqual(c1_res["status"], "fallback_passed")

                # Held-out prompt selection & hyperparameter search driven by `rs`
                ho_wins = [
                    {"group": r["group"], "index": 0, "ids": [1, 2, 3, 4]}
                    for r in rs["held_out_domain"]
                ]
                ho_meta = {"roles": {"held_out_domain": {"groups": rs["held_out_domain"]}}}
                ho_prompts = trainer.held_out_eval_prompts(
                    ho_wins, ho_meta, n_prompts=4, prompt_tokens=4
                )
                ho_other_doms = sorted({r["group"].split("-")[0] for r in rs["held_out_other"]})
                search_res = trainer.choose_hyperparameters(
                    lambda rate, stop, kl: (
                        "OK",
                        {
                            0: {"domain": [3.0], **{od: [2.5] for od in ho_other_doms}},
                            50: {
                                "domain": [2.90 if rate == 0.001 else 2.95],
                                **{od: [2.505] for od in ho_other_doms},
                            },
                        },
                    ),
                    rates=[0.001, 0.0003, 0.0001],
                    steps=50,
                    kl_weights=[0.0, 0.1],
                    harm_limit=0.01,
                )

                # Regression foils:
                # 1) Domain-side leak (dropping `sp == "discovery"` on domain weights)
                m_all = list(rec["masks"]).index("all")
                dom_all_idx = [i for i, d in enumerate(w_doms) if d == DOMAIN]
                leaky_dom_w = rec["weight"][dom_all_idx, m_all].astype(np.float64).sum(0) * map_record.UNIT
                leaky_dom_busy = arms.build_busy(
                    map_p, union_s, leaky_dom_w, stats["domain_share"], stats["contrast_share"], num_experts=16
                )
                # 2) Contrast-side-ONLY leak (keeping domain discovery-only, but dropping `sp == "discovery"` on contrast!)
                con_all_idx = [i for i, d in enumerate(w_doms) if d in set(CONTRAST)]
                leaky_con_n = int(rec["n"][con_all_idx, m_all].sum())
                leaky_con_share = rec["hits"][con_all_idx, m_all].astype(np.float64).sum(0) / leaky_con_n
                leaky_con_busy = arms.build_busy(
                    map_p, union_s, stats["domain_weight"], stats["domain_share"], leaky_con_share, num_experts=16
                )
                return (
                    (
                        rs,
                        busy,
                        rand0,
                        ab_cands,
                        s1_plan,
                        s2_plan,
                        c1_res["selection"],
                        ho_prompts,
                        search_res,
                    ),
                    (leaky_dom_busy, leaky_con_busy),
                )

            (world_a, foils_a) = make_world(poison_val_test=False)
            (world_b, foils_b) = make_world(poison_val_test=True)
            # Production pre-measurement pipeline is completely blind to validation and test
            self.assertEqual(world_a, world_b)
            # Both domain-side and contrast-side-only leaky mutants diverge on the same worlds
            self.assertNotEqual(foils_a[0], foils_b[0])
            self.assertNotEqual(foils_a[1], foils_b[1])


@unittest.skipUnless(
    (TRAIN_DIR / "local.json").is_file(),
    "local.json not present: skipping read-only check on local dataset snapshot",
)
class LocalDatasetReadOnlySmokeTest(unittest.TestCase):
    """Fast CPU-only read check against the local open-map snapshot if present."""

    def test_real_open_map_arms_build_cleanly(self):
        L = common.local(("dataset_dir", "tokenizer"))
        ds = L["dataset_dir"]
        if not (ds / "selection.json").is_file() or not (ds / "records.npz").is_file():
            self.skipTest("dataset snapshot files not found")
        manifest, _, arts = common.load_dataset_index(ds)
        sel = json.loads((ds / "selection.json").read_text(encoding="utf-8"))
        sets_by_dom, union_set = arms.load_selection_sets(sel, DOMAINS)
        self.assertEqual(len(sets_by_dom[DOMAIN]), 154)

        order = [int(pid) for pid, _ in manifest["window_order"]]
        stats = arms.discovery_routing_stats(
            ds / "records.npz",
            [arts[pid]["domain"] for pid in order],
            [arts[pid]["split"] for pid in order],
            domain=DOMAIN,
            contrast_domains=CONTRAST,
        )
        busy = arms.build_busy(
            sets_by_dom[DOMAIN],
            union_set,
            stats["domain_weight"],
            stats["domain_share"],
            stats["contrast_share"],
            num_experts=256,
            max_ratio=2.0,
        )
        self.assertEqual(len(busy), 154)
        self.assertEqual(
            arms.per_layer_counts(busy), arms.per_layer_counts(sets_by_dom[DOMAIN])
        )
        self.assertTrue(set(busy).isdisjoint(union_set))

        for s in (0, 1, 2):
            rnd = arms.build_random(
                sets_by_dom[DOMAIN], union_set, num_experts=256, seed=s
            )
            self.assertEqual(len(rnd), 154)
            self.assertTrue(set(rnd).isdisjoint(union_set))


if __name__ == "__main__":
    unittest.main()
