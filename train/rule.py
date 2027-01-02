"""Pre-registered reading rule for protocol B (train/PREREG.md, "The reading"):

  - Units: the 16 validation and 16 test groups per domain, each group's loss
    averaged over its two windows and over the arm's three seeds (per-seed
    numbers reported beside).
  - Temperature: chosen on validation for each model from `settings.json`'s
    grid and applied fixed to test; raw (`T = 1.0`) reported beside.
  - Validation AND test agreement: every statement holds only where both
    validation and test give that statement.
  1. Training works on open text:
       L(MAP) - L(served) <= -0.02 on the domain with exact sign-flip p <= 0.05.
  2. MAP vs X (for X in BUSY, RANDOM, ABLATION):
       g(A) = L(served) - L(A), d = g(MAP) - g(X).
       - `better` if mean(d) >= 0.01 with exact sign-flip p <= 0.05 / 3;
       - `as good` if the two-sided 90 % t-interval of d lies within [-0.01, +0.01];
       - otherwise `undecided`.
       Where both hold (zero spread and mean(d) == 0.01), `better` takes priority.
  3. No harm elsewhere:
       one-sided 95 % upper t-bound of L(A) - L(served) <= 0.01 on each of
       the other three domains (reported per arm, in the rule for MAP).
  4. Beside the rule:
       - 4-gram repetition share (> +0.05 greedy rise over served -> `repetitive`);
       - MMLU accuracy against served with paired exact two-sided McNemar p;
       - routed tokens received by each arm and gain per routed token.

    python rule.py [--runs DIR] [--out FILE]
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

MAIN_ARMS = ("MAP", "BUSY", "RANDOM", "ABLATION")
OPPONENTS = ("BUSY", "RANDOM", "ABLATION")


# ---------- exact / standalone statistical primitives ----------


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for regularized incomplete beta (Lentz's method)."""
    max_it = 200
    eps = 3.0e-15
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_it + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc_reg(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    bt = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_cdf_pure(t_val: float, df: int) -> float:
    if t_val == 0.0:
        return 0.5
    v = float(df)
    x = v / (v + t_val * t_val)
    ib = 0.5 * _betainc_reg(0.5 * v, 0.5, x)
    return 1.0 - ib if t_val > 0.0 else ib


def t_ppf_pure(q: float, df: int) -> float:
    """Inverse Student-t CDF accurate to ~1e-14 without requiring scipy."""
    if not (0.0 < q < 1.0):
        raise ValueError(f"quantile q must be in (0, 1), got {q}")
    if df < 1:
        raise ValueError(f"df must be >= 1, got {df}")
    if q == 0.5:
        return 0.0
    if q < 0.5:
        return -t_ppf_pure(1.0 - q, df)
    lo, hi = 0.0, 1.0
    while _student_t_cdf_pure(hi, df) < q:
        hi *= 2.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if _student_t_cdf_pure(mid, df) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def t_ppf(q: float, df: int) -> float:
    try:
        from scipy import stats

        return float(stats.t.ppf(q, df))
    except ImportError:
        return t_ppf_pure(q, df)


def sign_flip_p(x) -> float:
    """Exact one-sided sign-flip p-value of H1: mean(x) > 0."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    if n == 0 or not np.isfinite(arr).all():
        raise ValueError("sign_flip_p expects a non-empty finite vector")
    if n > 24:
        raise ValueError(f"exact sign-flip restricted to n <= 24, got {n}")
    obs = float(arr.mean())
    bits = (
        (np.arange(1 << n, dtype=np.uint32)[:, None] >> np.arange(n, dtype=np.uint32))
        & 1
    ).astype(np.float64)
    signs = 1.0 - 2.0 * bits
    null_means = (signs @ np.abs(arr)) / n
    tol = 1e-12 * max(1.0, abs(obs))
    return float((null_means >= obs - tol).mean())


def one_sided_upper(x, conf_level: float = 0.95) -> float:
    arr = np.asarray(x, dtype=np.float64)
    if len(arr) < 2:
        raise ValueError("one_sided_upper requires at least 2 groups")
    mean = float(arr.mean())
    if (arr == arr[0]).all():
        return mean
    se = float(arr.std(ddof=1) / math.sqrt(len(arr)))
    return mean + t_ppf(conf_level, len(arr) - 1) * se


def two_sided_ci(x, conf_level: float = 0.90) -> tuple[float, float]:
    arr = np.asarray(x, dtype=np.float64)
    if len(arr) < 2:
        raise ValueError("two_sided_ci requires at least 2 groups")
    mean = float(arr.mean())
    if (arr == arr[0]).all():
        return mean, mean
    se = float(arr.std(ddof=1) / math.sqrt(len(arr)))
    q = 0.5 + 0.5 * float(conf_level)
    half = t_ppf(q, len(arr) - 1) * se
    return mean - half, mean + half


def mcnemar_exact_p(arm_correct: list[int], served_correct: list[int]) -> dict:
    """Paired exact two-sided binomial McNemar test on discordant questions."""
    a = np.asarray(arm_correct, dtype=np.int64)
    b_srv = np.asarray(served_correct, dtype=np.int64)
    if a.shape != b_srv.shape or a.ndim != 1:
        raise ValueError("McNemar inputs must be 1D arrays of equal length")
    arm_only = int(((a == 1) & (b_srv == 0)).sum())
    served_only = int(((a == 0) & (b_srv == 1)).sum())
    n_disc = arm_only + served_only
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(arm_only, served_only)
        tail = sum(math.comb(n_disc, i) for i in range(k + 1))
        p_val = min(1.0, 2.0 * math.ldexp(float(tail), -n_disc))
    return {
        "arm_only_correct": arm_only,
        "served_only_correct": served_only,
        "discordant": n_disc,
        "p": float(p_val),
    }


# ---------- core decision rules ----------


def compare_against_opponent(
    d_groups: np.ndarray,
    *,
    margin: float = 0.01,
    better_p: float = 0.05 / 3.0,
    ci_two_sided: float = 0.90,
) -> dict:
    """Evaluate `d = g(MAP) - g(X)` on one split.
    `better` is tested before `as good` so `(se == 0, mean == margin)` yields
    `better` (train/PREREG.md Draft 5, "The reading" #2)."""
    d = np.asarray(d_groups, dtype=np.float64)
    mean_d = float(d.mean())
    p_val = sign_flip_p(d)
    lo, hi = two_sided_ci(d, ci_two_sided)
    is_better = bool(mean_d >= margin and p_val <= better_p)
    is_as_good = bool(lo >= -margin and hi <= margin)
    if is_better:
        verdict = "better"
    elif is_as_good:
        verdict = "as good"
    else:
        verdict = "undecided"
    return {
        "mean": mean_d,
        "p": p_val,
        "ci90_low": lo,
        "ci90_high": hi,
        "verdict": verdict,
        "groups": d.tolist(),
    }


def agree_verdict(val_verdict: str, test_verdict: str) -> str:
    """A statement holds only where both validation and test agree."""
    return val_verdict if val_verdict == test_verdict else "undecided"


def evaluate_training_works(
    diff_groups: np.ndarray,
    *,
    work_gain: float = 0.02,
    work_p: float = 0.05,
) -> dict:
    """Evaluate `diff = L(MAP) - L(served)` on the domain (`<= -0.02, p <= 0.05`)."""
    diff = np.asarray(diff_groups, dtype=np.float64)
    gain = -diff
    mean_diff = float(diff.mean())
    p_val = sign_flip_p(gain)
    passes = bool(mean_diff <= -work_gain and p_val <= work_p)
    return {
        "mean_loss_diff": mean_diff,
        "mean_gain": float(gain.mean()),
        "p": p_val,
        "passes": passes,
        "groups_loss_diff": diff.tolist(),
    }


def evaluate_harm_domain(
    harm_groups: np.ndarray,
    *,
    harm_limit: float = 0.01,
    harm_one_sided: float = 0.95,
) -> dict:
    """Evaluate `L(A) - L(served)` on one non-target domain (`upper95 <= 0.01`)."""
    h = np.asarray(harm_groups, dtype=np.float64)
    u95 = one_sided_upper(h, harm_one_sided)
    return {
        "mean": float(h.mean()),
        "upper95": u95,
        "passes": bool(u95 <= harm_limit),
        "groups": h.tolist(),
    }


def evaluate_loss_tables(
    split_group_losses: dict[str, dict[str, dict[str, dict[str, np.ndarray]]]],
    *,
    domain: str,
    domains: list[str] | tuple[str, ...],
    seeds: list[int],
    rule_cfg: dict,
    routed_tokens_by_model: dict[str, dict] | None = None,
) -> dict:
    """Run statements 1, 2, 3 and gain-per-routed-token on structured
    group-level loss tables:
      `split_group_losses[split][how][model][dom]` -> 1D float64 array of 16 group losses,
      where `split in ('validation', 'test')` and `how in ('temp', 'raw')`.
    The protocol verdicts are read from `'temp'` (temperature chosen on
    validation and fixed on test), with `'raw'` reported beside."""
    other_domains = [d for d in domains if d != domain]
    out: dict = {"by_mode": {}}

    for how in ("temp", "raw"):
        mode_res: dict = {"splits": {}}
        for split in ("validation", "test"):
            tbl = split_group_losses[split][how]
            srv = tbl["served"]

            arm_mean: dict[str, dict[str, np.ndarray]] = {}
            arm_seeds: dict[str, dict[str, list[np.ndarray]]] = {}
            for arm in MAIN_ARMS:
                arm_mean[arm] = {}
                arm_seeds[arm] = {}
                for d in domains:
                    per_s = [
                        np.asarray(tbl[f"{arm}_s{s}"][d], dtype=np.float64)
                        for s in seeds
                    ]
                    arm_seeds[arm][d] = per_s
                    arm_mean[arm][d] = np.mean(per_s, axis=0)

            # 1. Training works on open text
            diff_map = arm_mean["MAP"][domain] - np.asarray(
                srv[domain], dtype=np.float64
            )
            st1 = evaluate_training_works(
                diff_map,
                work_gain=float(rule_cfg["work_gain"]),
                work_p=float(rule_cfg["work_p"]),
            )
            st1["each_seed_loss_diff"] = [
                float((s_vec - srv[domain]).mean())
                for s_vec in arm_seeds["MAP"][domain]
            ]

            # 2. MAP vs BUSY, RANDOM, ABLATION
            g_map = np.asarray(srv[domain], dtype=np.float64) - arm_mean["MAP"][domain]
            st2: dict[str, dict] = {}
            for opp in OPPONENTS:
                g_opp = np.asarray(srv[domain], dtype=np.float64) - arm_mean[opp][domain]
                d_vec = g_map - g_opp
                comp = compare_against_opponent(
                    d_vec,
                    margin=float(rule_cfg["margin"]),
                    better_p=float(rule_cfg["better_p"]),
                    ci_two_sided=float(rule_cfg["ci_two_sided"]),
                )
                comp["gain_MAP"] = float(g_map.mean())
                comp["gain_opponent"] = float(g_opp.mean())
                comp["each_seed_d"] = [
                    float(
                        (
                            (srv[domain] - arm_seeds["MAP"][domain][si])
                            - (srv[domain] - arm_seeds[opp][domain][si])
                        ).mean()
                    )
                    for si in range(len(seeds))
                ]
                st2[opp] = comp

            # 3. No harm elsewhere (per arm, across each other domain)
            st3: dict[str, dict] = {}
            for arm in MAIN_ARMS:
                per_dom = {}
                for od in other_domains:
                    h_vec = arm_mean[arm][od] - np.asarray(srv[od], dtype=np.float64)
                    hd = evaluate_harm_domain(
                        h_vec,
                        harm_limit=float(rule_cfg["harm_limit"]),
                        harm_one_sided=float(rule_cfg["harm_one_sided"]),
                    )
                    hd["each_seed_mean"] = [
                        float((s_vec - srv[od]).mean())
                        for s_vec in arm_seeds[arm][od]
                    ]
                    per_dom[od] = hd
                st3[arm] = {
                    "passes_all_other_domains": all(
                        per_dom[od]["passes"] for od in other_domains
                    ),
                    "domains": per_dom,
                }

            # Optional beside arm: MAP without KL (seed 0)
            beside_nokl = None
            if "MAP_nokl_s0" in tbl:
                nk = tbl["MAP_nokl_s0"]
                beside_nokl = {
                    "domain_gain_over_served": float(
                        (np.asarray(srv[domain]) - np.asarray(nk[domain])).mean()
                    ),
                    "other_domains_harm": {
                        od: evaluate_harm_domain(
                            np.asarray(nk[od]) - np.asarray(srv[od]),
                            harm_limit=float(rule_cfg["harm_limit"]),
                            harm_one_sided=float(rule_cfg["harm_one_sided"]),
                        )
                        for od in other_domains
                    },
                }

            mode_res["splits"][split] = {
                "1_training_works": st1,
                "2_comparisons": st2,
                "3_no_harm_elsewhere": st3,
                "arm_domain_gains": {
                    arm: {
                        "mean": float(
                            (np.asarray(srv[domain]) - arm_mean[arm][domain]).mean()
                        ),
                        "each_seed": [
                            float((np.asarray(srv[domain]) - sv).mean())
                            for sv in arm_seeds[arm][domain]
                        ],
                    }
                    for arm in MAIN_ARMS
                },
                **(
                    {"beside_MAP_without_kl": beside_nokl}
                    if beside_nokl is not None
                    else {}
                ),
            }

        # Combine validation and test (holds ONLY where both agree)
        v_sp = mode_res["splits"]["validation"]
        t_sp = mode_res["splits"]["test"]
        combined_comparisons = {
            opp: {
                "validation": v_sp["2_comparisons"][opp]["verdict"],
                "test": t_sp["2_comparisons"][opp]["verdict"],
                "agreed_verdict": agree_verdict(
                    v_sp["2_comparisons"][opp]["verdict"],
                    t_sp["2_comparisons"][opp]["verdict"],
                ),
            }
            for opp in OPPONENTS
        }
        combined_harm = {}
        for arm in MAIN_ARMS:
            per_od = {
                od: bool(
                    v_sp["3_no_harm_elsewhere"][arm]["domains"][od]["passes"]
                    and t_sp["3_no_harm_elsewhere"][arm]["domains"][od]["passes"]
                )
                for od in other_domains
            }
            combined_harm[arm] = {
                "passes": all(per_od.values()),
                "by_domain": per_od,
            }
        mode_res["agreed"] = {
            "1_training_works": bool(
                v_sp["1_training_works"]["passes"]
                and t_sp["1_training_works"]["passes"]
            ),
            "2_comparisons": combined_comparisons,
            "3_no_harm_elsewhere": combined_harm,
            "3_MAP_no_harm_elsewhere": combined_harm["MAP"]["passes"],
        }
        out["by_mode"][how] = mode_res

    out["verdicts"] = out["by_mode"]["temp"]["agreed"]

    if routed_tokens_by_model:
        tok_report = {}
        for arm in MAIN_ARMS:
            models_a = [f"{arm}_s{s}" for s in seeds]
            if all(m in routed_tokens_by_model for m in models_a):
                dom_toks = [
                    float(
                        routed_tokens_by_model[m]["total_domain_routed_tokens"]
                    )
                    for m in models_a
                ]
                cnt_toks = [
                    float(
                        routed_tokens_by_model[m][
                            "total_domain_counted_routed_tokens"
                        ]
                    )
                    for m in models_a
                ]
                dom_ws = [
                    float(
                        routed_tokens_by_model[m]["total_domain_routed_weight"]
                    )
                    for m in models_a
                ]
                mean_tok = float(np.mean(dom_toks))
                mean_cnt = float(np.mean(cnt_toks))
                v_gain = out["by_mode"]["temp"]["splits"]["validation"][
                    "arm_domain_gains"
                ][arm]["mean"]
                t_gain = out["by_mode"]["temp"]["splits"]["test"][
                    "arm_domain_gains"
                ][arm]["mean"]
                tok_report[arm] = {
                    "mean_domain_routed_tokens": mean_tok,
                    "mean_domain_counted_routed_tokens": mean_cnt,
                    "mean_domain_routed_weight": float(np.mean(dom_ws)),
                    "each_seed_domain_routed_tokens": dom_toks,
                    "validation_gain_per_1k_routed_tokens": (
                        1000.0 * v_gain / mean_tok if mean_tok > 0 else None
                    ),
                    "test_gain_per_1k_routed_tokens": (
                        1000.0 * t_gain / mean_tok if mean_tok > 0 else None
                    ),
                }
        out["5_routed_tokens_and_gain"] = tok_report

    return out


# ---------- loading score.npz, MMLU & repetition from disk ----------


def group_losses_from_score_npz(
    val_npz: pathlib.Path,
    test_npz: pathlib.Path,
    domains: list[str] | tuple[str, ...],
) -> tuple[float, dict[str, dict[str, dict[str, np.ndarray]]]]:
    """Choose best temperature on validation (`val_npz`) and compute 16-group
    losses on both validation and test (`test_npz`) at that fixed temperature
    and raw (`T = 1.0`)."""
    vz = np.load(val_npz)
    tz = np.load(test_npz)
    temps = vz["temps"].astype(np.float64).tolist()
    if temps != tz["temps"].astype(np.float64).tolist() or temps[0] != 1.0:
        raise ValueError(f"temperature grid mismatch between {val_npz} and {test_npz}")

    # Pick temperature maximizing mean log-prob on validation across all windows
    val_lpt = vz["lpt"].astype(np.float64)  # [T_grid, W, P]
    best_idx = int(np.argmax([x.mean() for x in val_lpt]))
    chosen_temp = float(temps[best_idx])

    res: dict[str, dict[str, dict[str, np.ndarray]]] = {
        "validation": {"raw": {}, "temp": {}},
        "test": {"raw": {}, "temp": {}},
    }
    for split, z in (("validation", vz), ("test", tz)):
        raw_win = -z["lp"].astype(np.float64).mean(axis=1)
        tmp_win = -z["lpt"][best_idx].astype(np.float64).mean(axis=1)
        w_doms = [str(x) for x in z["domains"]]
        w_grps = [str(x) for x in z["groups"]]
        for d in domains:
            seen_g: list[str] = []
            for wd, wg in zip(w_doms, w_grps):
                if wd == d and wg not in seen_g:
                    seen_g.append(wg)
            if len(seen_g) != 16:
                raise ValueError(
                    f"{split} domain {d}: found {len(seen_g)} groups, expected 16"
                )
            for how, win_arr in (("raw", raw_win), ("temp", tmp_win)):
                g_vals = []
                for g in seen_g:
                    idxs = [
                        i
                        for i, (wd, wg) in enumerate(zip(w_doms, w_grps))
                        if wd == d and wg == g
                    ]
                    if len(idxs) != 2:
                        raise ValueError(f"{split} group {g}: {len(idxs)} windows != 2")
                    g_vals.append(float(win_arr[idxs].mean()))
                res[split][how][d] = np.asarray(g_vals, dtype=np.float64)
    return chosen_temp, res


def summarize_repetition_beside(
    rep_by_model: dict[str, dict],
    seeds: list[int],
    *,
    excess_limit: float = 0.05,
) -> dict:
    if "served" not in rep_by_model:
        return {}
    srv = rep_by_model["served"]
    srv_g = float(srv["greedy_mean"])
    srv_s = float(srv["sampled_mean"])
    srv_out: dict[str, float] = {"greedy_mean": srv_g, "sampled_mean": srv_s}
    for extra_k in (
        "domain_greedy_mean",
        "domain_sampled_mean",
        "other_greedy_mean",
        "other_sampled_mean",
    ):
        if extra_k in srv:
            srv_out[extra_k] = float(srv[extra_k])
    arms_out = {}
    for arm in MAIN_ARMS:
        ms = [f"{arm}_s{s}" for s in seeds]
        if not all(m in rep_by_model for m in ms):
            continue
        gs = [float(rep_by_model[m]["greedy_mean"]) for m in ms]
        ss = [float(rep_by_model[m]["sampled_mean"]) for m in ms]
        g_mean = float(np.mean(gs))
        rise = g_mean - srv_g
        entry: dict = {
            "greedy_mean": g_mean,
            "sampled_mean": float(np.mean(ss)),
            "greedy_rise_over_served": rise,
            "repetitive": bool(rise > excess_limit),
            "each_seed_greedy": gs,
            "each_seed_sampled": ss,
        }
        for extra_k in (
            "domain_greedy_mean",
            "domain_sampled_mean",
            "other_greedy_mean",
            "other_sampled_mean",
        ):
            if all(extra_k in rep_by_model[m] for m in ms):
                entry[extra_k] = float(
                    np.mean([float(rep_by_model[m][extra_k]) for m in ms])
                )
        arms_out[arm] = entry
    return {
        "served": srv_out,
        "excess_limit": excess_limit,
        "arms": arms_out,
    }


def summarize_mmlu_beside(
    mmlu_by_model: dict[str, dict],
    seeds: list[int],
) -> dict:
    if "served" not in mmlu_by_model:
        return {}
    srv = mmlu_by_model["served"]
    srv_corr = [int(it["correct"]) for it in srv["items"]]
    n_q = len(srv_corr)
    letters = ("A", "B", "C", "D")
    golds = [str(it["gold"]) for it in srv["items"]]
    arms_out = {}

    for arm in MAIN_ARMS:
        ms = [f"{arm}_s{s}" for s in seeds]
        if not all(m in mmlu_by_model for m in ms):
            continue
        per_seed = []
        seed_corrs = []
        for m in ms:
            c_vec = [int(it["correct"]) for it in mmlu_by_model[m]["items"]]
            seed_corrs.append(c_vec)
            per_seed.append(
                {
                    "model": m,
                    "accuracy": float(mmlu_by_model[m]["accuracy"]),
                    "n_correct": sum(c_vec),
                    "mcnemar_vs_served": mcnemar_exact_p(c_vec, srv_corr),
                }
            )
        # Majority correctness across the 3 seeds (binary per question -> exact McNemar)
        maj_corr = [
            int(sum(seed_corrs[si][qi] for si in range(len(ms))) > len(ms) / 2)
            for qi in range(n_q)
        ]
        # Mean log-probability choice across the 3 seeds (binary per question -> exact McNemar)
        ens_corr = []
        for qi in range(n_q):
            mean_lp = {
                L: sum(
                    float(mmlu_by_model[m]["items"][qi]["log_probs"][L]) for m in ms
                )
                / len(ms)
                for L in letters
            }
            pred = max(letters, key=lambda L: mean_lp[L])
            ens_corr.append(int(pred == golds[qi]))
        maj_mcnemar = mcnemar_exact_p(maj_corr, srv_corr)
        arms_out[arm] = {
            "primary_test": "majority_vote",
            "primary_mcnemar_vs_served": maj_mcnemar,
            "mean_seed_accuracy": float(np.mean([x["accuracy"] for x in per_seed])),
            "majority_vote_accuracy": sum(maj_corr) / max(1, n_q),
            "majority_vote_mcnemar_vs_served": maj_mcnemar,
            "mean_logprob_accuracy": sum(ens_corr) / max(1, n_q),
            "mean_logprob_mcnemar_vs_served": mcnemar_exact_p(ens_corr, srv_corr),
            "each_seed": per_seed,
        }
    return {
        "n_questions": n_q,
        "primary_test": "majority_vote",
        "served_accuracy": float(srv["accuracy"]),
        "served_n_correct": sum(srv_corr),
        "served_by_subset": srv.get("by_subset", {}),
        "arms": arms_out,
    }


def cmd_read(runs_dir: pathlib.Path, out_path: pathlib.Path | None) -> int:
    S = common.S
    seeds = [int(s) for s in S["seeds"]]
    eval_dir = runs_dir / "eval"
    models = ["served"] + [f"{a}_s{s}" for a in MAIN_ARMS for s in seeds]
    if (eval_dir / "validation" / "MAP_nokl_s0" / "score.npz").is_file() and (
        eval_dir / "test" / "MAP_nokl_s0" / "score.npz"
    ).is_file():
        models.append("MAP_nokl_s0")

    split_tables: dict[str, dict[str, dict[str, dict[str, np.ndarray]]]] = {
        "validation": {"temp": {}, "raw": {}},
        "test": {"temp": {}, "raw": {}},
    }
    chosen_temps: dict[str, float] = {}
    for m in models:
        ct, tbl = group_losses_from_score_npz(
            eval_dir / "validation" / m / "score.npz",
            eval_dir / "test" / m / "score.npz",
            S["domains"],
        )
        chosen_temps[m] = ct
        for sp in ("validation", "test"):
            for how in ("temp", "raw"):
                split_tables[sp][how][m] = tbl[sp][how]

    routed_by_model = {}
    for m in models:
        if m == "served":
            continue
        done_f = runs_dir / "train" / m / "done.json"
        if done_f.is_file():
            d = json.loads(done_f.read_text(encoding="utf-8"))
            if "routing_summary" in d:
                routed_by_model[m] = d["routing_summary"]

    report = evaluate_loss_tables(
        split_tables,
        domain=S["domain"],
        domains=S["domains"],
        seeds=seeds,
        rule_cfg=S["rule"],
        routed_tokens_by_model=routed_by_model,
    )
    report["chosen_validation_temperatures"] = chosen_temps

    rep_dir = eval_dir / "repetition"
    if rep_dir.is_dir():
        rep_models = {
            f.stem: json.loads(f.read_text(encoding="utf-8"))
            for f in sorted(rep_dir.glob("*.json"))
        }
        report["4_repetition"] = summarize_repetition_beside(
            rep_models,
            seeds,
            excess_limit=float(S["repetition"]["excess_limit"]),
        )

    mmlu_dir = eval_dir / "mmlu"
    if mmlu_dir.is_dir():
        mmlu_models = {
            f.stem: json.loads(f.read_text(encoding="utf-8"))
            for f in sorted(mmlu_dir.glob("*.json"))
        }
        report["4_mmlu"] = summarize_mmlu_beside(mmlu_models, seeds)

    dest = out_path or (runs_dir / "result.json")
    common.atomic_write_text(dest, json.dumps(report, indent=1))
    print(f"protocol B reading -> {dest}")
    print("agreed verdicts:", json.dumps(report["verdicts"], indent=1))
    return 0


def main(argv: list[str]) -> int:
    common.limit_cpu()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=pathlib.Path, default=None)
    ap.add_argument("--out", type=pathlib.Path, default=None)
    a = ap.parse_args(argv)
    runs_dir = a.runs or common.local(("runs_dir",))["runs_dir"]
    return cmd_read(runs_dir, a.out)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
