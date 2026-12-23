"""The analysis of the open expert map (map/PREREG.md, "Statistics per group", "Selection, on discovery only", "The test").

    python analysis.py discover RECORDS.npz MANIFEST.json WINDOWS.jsonl DUMP.bin TOKENIZER.json [--out selection.json]
        the selected sets S_d from the discovery groups only, with the markup guard (which needs the local token ids and
        the raw dump of the discovery windows); writes them with their checksum.

    python analysis.py test RECORDS.npz MANIFEST.json SELECTION.json SPLIT [--validation RESULT.json] [--out result.json]
        A_d and its permutation p on SPLIT (validation, or test: test needs --validation, the committed validation result,
        whose checksum is recorded), with the secondary contrasts and the mask coverage.

Rules, in PREREG's words where it has them:
- f_M = hits_M / n_M and m_M = weights_M / n_M per window; a zero denominator is NA. A group's value is the mean of its two
  windows (NA if either is NA).
- Selection for domain d: its 12 discovery groups against the 36 of the other domains. An expert passes if Welch t >= 4
  (ddof = 1) for each of f_all, m_all, f_no_digit and f_letter, all defined for every discovery group; when both sample
  variances are zero, t = +inf if d's mean is higher, else it fails; and the mean f_all over d's discovery groups >= 0.02.
  Then at most 8 per layer, ordered by (-t of f_all, layer, expert), +inf first. Then the markup guard on those; an expert
  the guard removes is not replaced ("does not come back to fill the quota").
- Markup guard: the expert's distinct token ids at the counted positions of d's discovery windows where it is selected,
  ranked by count, ties by token id, up to ten; out if at least half of them, rounded up, contain one of | _ * # = {.
- Y_g,d = mean over S_d of the group's f_all; A_d = mean of Y over d's groups - mean over the other domains' groups of
  the split. p = (1 + #{A_perm >= A_obs}) / (B + 1), B = 10,000 permutations of the 64 groups' labels (16 target), NumPy
  PCG64 seeded per domain, endpoint and split by sha256("map-v1:<domain>:<endpoint>:<split>"). Empty S_d: A NA, p = 1.
  Replicated (decided after test): A_d > 0 and p <= 0.0125 on validation and on test.
- Secondary, exploratory: the neighbour contrast (16 against 16, its own permutation p); the common-token contrast on the
  groups G_c where n_common > 0 in both windows: A_all^c and A_common, with PREREG's three verdicts.
"""
import argparse
import hashlib
import json
import math
import pathlib
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dump     # noqa: E402
import record   # noqa: E402

VERSION = "analysis-1"
NEIGHBOUR = {"physics": "astronomy", "astronomy": "physics",
             "molecular_biology": "clinical_medicine", "clinical_medicine": "molecular_biology"}
MASK = {name: k for k, name in enumerate(record.MASKS)}
T_MIN, F_MIN, PER_LAYER = 4.0, 0.02, 8
GUARD_CHARS, GUARD_TOP = set("|_*#={"), 10
B, ALPHA = 10_000, 0.0125
GUARD_BEFORE_QUOTA = False  # the maintainer's reading of PREREG (team chat 619, after 617): True = the guard is one of the screens and
                            # the quota takes the first 8 that pass it; False = the quota first, then the guard, no refill
ROUTED = 1023


def num(x):
    """a float for strict JSON: +inf as the string "+inf", NaN as null"""
    x = float(x)
    return "+inf" if x == math.inf else None if math.isnan(x) else x


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


# ---------- per window and per group ----------

def window_metrics(n, hits, weight):
    """n [W, 4], hits and weight [W, 4, L, E] -> f, m [W, 4, L, E], NaN where n <= 0"""
    den = np.where(n > 0, n, np.nan).astype(np.float64)[:, :, None, None]
    return hits / den, weight.astype(np.float64) * record.UNIT / den


def group_values(per_window, windows_of):
    """per_window [W, ...], windows_of {group: [w1, w2]} -> ({group: index}, [G, ...]) mean of the two windows"""
    names = list(windows_of)
    return {g: i for i, g in enumerate(names)}, np.stack([per_window[windows_of[g]].mean(0) for g in names])


# ---------- selection ----------

def welch_t(x, y):
    """x [n1, ...], y [n2, ...] -> t [...]: Welch t (ddof = 1); +inf when both variances are zero and mean(x) > mean(y);
    NaN (fails) when any value is NA, when both variances are zero otherwise, or when the standard error is not positive"""
    with np.errstate(invalid="ignore", divide="ignore"):
        mx, my = x.mean(0), y.mean(0)
        vx, vy = x.var(0, ddof=1), y.var(0, ddof=1)
        se = np.sqrt(vx / len(x) + vy / len(y))
        t = np.where(se > 0, (mx - my) / se, np.nan)
        both_zero = (x == x[0]).all(0) & (y == y[0]).all(0)      # exactly constant, not a rounding remainder
        t = np.where(both_zero, np.where(mx > my, np.inf, np.nan), t)
    na = np.isnan(x).any(0) | np.isnan(y).any(0)
    return np.where(na, np.nan, t)


def screen(F, M, target, others):
    """F, M [G, 4, L, E] group values; target, others: index lists -> (t_f [L, E], passes [L, E] before the quota, mean f_all)"""
    ts = [welch_t(F[target, MASK["all"]], F[others, MASK["all"]]),
          welch_t(M[target, MASK["all"]], M[others, MASK["all"]]),
          welch_t(F[target, MASK["no_digit"]], F[others, MASK["no_digit"]]),
          welch_t(F[target, MASK["letter"]], F[others, MASK["letter"]])]
    with np.errstate(invalid="ignore"):
        ok = np.all([t >= T_MIN for t in ts], axis=0)          # NaN >= 4 is False
    fmean = F[target, MASK["all"]].mean(0)
    return ts[0], ok & (fmean >= F_MIN), fmean


def quota(t_f, passes):
    """at most PER_LAYER per layer, ordered by (-t_f, layer, expert) -> [(layer, expert)]"""
    chosen = []
    for l in range(t_f.shape[0]):
        es = [int(e) for e in np.flatnonzero(passes[l])]
        es.sort(key=lambda e: (-t_f[l, e], l, e))
        chosen += [(l, e) for e in es[:PER_LAYER]]
    return chosen


def guard_fails(top_pieces):
    """top_pieces: decoded strings of up to ten token ids -> True if at least half (rounded up) contain a markup char"""
    if not top_pieces:
        return False
    flagged = sum(1 for s in top_pieces if GUARD_CHARS & set(s))
    return flagged >= math.ceil(len(top_pieces) / 2)


def top_tokens(token_ids, routed_ids, layer, expert, counted):
    """token_ids [P], routed_ids [L, P, 8], counted [P] bool -> up to ten token ids ranked by count, ties by id"""
    at = counted & (routed_ids[layer] == expert).any(1)
    c = Counter(token_ids[at].tolist())
    return [t for t, _ in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:GUARD_TOP]]


def decoder(tok_path):
    from tokenizers import Tokenizer
    tok, dec = Tokenizer.from_file(tok_path), record.byte_decoder()

    def piece(i):
        p = tok.id_to_token(i) or ""
        return bytes(dec[c] for c in p).decode("utf-8", errors="ignore") if all(c in dec for c in p) else p
    return piece


# ---------- the test ----------

def seed(domain, endpoint, split):
    return int(hashlib.sha256(f"map-v1:{domain}:{endpoint}:{split}".encode()).hexdigest()[:16], 16)


def contrast(Y, is_target):
    return float(Y[is_target].mean() - Y[~is_target].mean())


def permutation_p(Y, is_target, rng, b=B):
    """p = (1 + #{A_perm >= A_obs}) / (b + 1), labels permuted over the groups given"""
    a_obs = contrast(Y, is_target)
    if math.isnan(a_obs):
        return a_obs, 1.0
    tol = 1e-12 * max(1.0, abs(a_obs))
    count = 0
    for _ in range(b):
        perm = is_target[rng.permutation(len(Y))]
        count += contrast(Y, perm) >= a_obs - tol
    return a_obs, (1 + count) / (b + 1)


# ---------- the data ----------

def load(records, manifest):
    z = np.load(records)
    m = json.loads(pathlib.Path(manifest).read_text(encoding="utf-8"))
    order = [tuple(x) for x in m["window_order"]]
    if len(order) != len(z["n"]):
        raise SystemExit("records and manifest disagree on the number of windows")
    want = {(a["page_id"], w["window"]): w["ids_sha256"] for a in m["articles"] for w in a["windows"]}
    if [want[o] for o in order] != [str(s) for s in z["ids_sha256"]]:
        raise SystemExit("records are not the manifest's windows in its order")
    art = {a["page_id"]: a for a in m["articles"]}
    windows_of = {}
    for k, (pid, _) in enumerate(order):
        windows_of.setdefault(art[pid]["group"], []).append(k)
    meta = {art[pid]["group"]: {"domain": art[pid]["domain"], "split": art[pid]["split"], "page_id": pid,
                                "title": art[pid]["title"]} for pid, _ in order}
    domains = list(m["counts"])
    return z, m, order, windows_of, meta, domains


def discover(a):
    if GUARD_BEFORE_QUOTA is None:
        raise SystemExit("the order of the markup guard and the quota is not set (GUARD_BEFORE_QUOTA)")
    z, m, order, windows_of, meta, domains = load(a.records, a.manifest)
    f, mw = window_metrics(z["n"], z["hits"], z["weight"])
    gi, F = group_values(f, windows_of)
    _, M = group_values(mw, windows_of)
    disc = [g for g in windows_of if meta[g]["split"] == "discovery"]
    wins = [json.loads(x) for x in pathlib.Path(a.windows).read_text(encoding="utf-8").splitlines()]
    if [(w["page_id"], w["window"]) for w in wins] != order or [w["ids_sha256"] for w in wins] != [str(s) for s in z["ids_sha256"]] \
            or any(len(w["ids"]) < ROUTED for w in wins):
        raise SystemExit("windows.jsonl is not the manifest's windows in its order")
    layers = z["hits"].shape[2]
    ids, _ = dump.parse(a.dump, layers, ROUTED * len(wins))
    no_digit, letter, special = record.token_flags(a.tokenizer)
    piece = decoder(a.tokenizer)
    out = {"version": VERSION, "files": {"records": sha(a.records), "manifest": sha(a.manifest), "windows": sha(a.windows),
                                         "dump": sha(a.dump), "tokenizer": sha(a.tokenizer)},
           "numpy": np.__version__, "guard_before_quota": GUARD_BEFORE_QUOTA, "sets": {}}
    for d in domains:
        target = [gi[g] for g in disc if meta[g]["domain"] == d]
        others = [gi[g] for g in disc if meta[g]["domain"] != d]
        if len(target) != 12 or len(others) != 36:
            raise SystemExit(f"{d}: {len(target)} against {len(others)} discovery groups, expected 12 against 36")
        t_f, passes, fmean = screen(F, M, target, others)
        # the markup guard reads the counted positions of d's discovery windows
        ks = [k for g in disc if meta[g]["domain"] == d for k in windows_of[g]]
        pos = np.concatenate([np.arange(k * ROUTED, (k + 1) * ROUTED) for k in ks])
        toks = np.concatenate([np.asarray(wins[k]["ids"][:ROUTED]) for k in ks])
        counted = np.tile(np.arange(ROUTED) >= record.FIRST_COUNTED, len(ks)) & ~special[toks]
        sub = ids[:, pos]
        def guard(l, e):
            """-> (fails, verdict row); token ids stay local, only the verdict is written"""
            pieces = [piece(t) for t in top_tokens(toks, sub, l, e, counted)]
            return guard_fails(pieces), {"layer": l, "expert": e, "t_f": num(t_f[l, e]), "mean_f_all": num(fmean[l, e]),
                                         "guard_top_n": len(pieces), "guard_flagged": sum(1 for x in pieces if GUARD_CHARS & set(x))}
        if GUARD_BEFORE_QUOTA:
            verdicts = {(int(l), int(e)): guard(int(l), int(e)) for l, e in zip(*np.nonzero(passes))}
            removed = [v for f_, v in verdicts.values() if f_]
            screened = passes.copy()
            for (l, e), (f_, _) in verdicts.items():
                screened[l, e] &= not f_
            chosen = quota(t_f, screened)
            kept = [verdicts[le][1] for le in chosen]
        else:
            chosen = quota(t_f, passes)
            kept, removed = [], []
            for l, e in chosen:
                f_, v = guard(l, e)
                (removed if f_ else kept).append(v)
        kept = [{k: v for k, v in r.items() if not k.startswith("guard_")} for r in kept]
        kept.sort(key=lambda r: (r["layer"], r["expert"]))
        removed.sort(key=lambda r: (r["layer"], r["expert"]))
        out["sets"][d] = {"selected": kept, "removed_by_guard": removed, "passed_before_quota": int(passes.sum()),
                          "after_quota": len(chosen)}
        print(f"{d}: {int(passes.sum())} pass, {len(chosen)} after the quota, {len(removed)} removed by the guard, "
              f"|S_d| = {len(kept)}")
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1, allow_nan=False), encoding="utf-8")
    print(f"-> {a.out} sha256 {sha(a.out)}")


def test(a):
    if a.split not in ("validation", "test"):
        raise SystemExit("split is validation or test")
    if a.split == "test" and not a.validation:
        raise SystemExit("test is opened only after the validation result is committed: give --validation")
    z, m, order, windows_of, meta, domains = load(a.records, a.manifest)
    sel = json.loads(pathlib.Path(a.selection).read_text(encoding="utf-8"))
    if (sel["files"]["records"], sel["files"]["manifest"]) != (sha(a.records), sha(a.manifest)):
        raise SystemExit("the selection was made from other records or another manifest")
    val = None
    if a.split == "test":
        val = json.loads(pathlib.Path(a.validation).read_text(encoding="utf-8"))
        if val["split"] != "validation" or [val["files"][k] for k in ("records", "manifest", "selection")] != \
                [sha(a.records), sha(a.manifest), sha(a.selection)]:
            raise SystemExit("the validation result is not of these records, manifest and selection")
    f, _ = window_metrics(z["n"], z["hits"], z["weight"])
    gi, F = group_values(f, windows_of)
    groups = [g for g in windows_of if meta[g]["split"] == a.split]
    out = {"version": VERSION, "split": a.split, "numpy": np.__version__, "B": B, "alpha": ALPHA,
           "files": {"records": sha(a.records), "manifest": sha(a.manifest), "selection": sha(a.selection),
                     **({"validation": sha(a.validation)} if a.validation else {})},
           "domains": {}}
    common_ok = {g: bool((z["n"][windows_of[g], MASK["common"]] > 0).all()) for g in groups}
    for d in domains:
        S = [(r["layer"], r["expert"]) for r in sel["sets"][d]["selected"]]
        res = {"size_S": len(S)}
        if not S:
            res.update({"A": None, "p": 1.0, "note": "empty S_d: A not applicable, p = 1"})
            out["domains"][d] = res
            continue
        L, E = np.array(S).T

        def Y(mask, gs):
            return np.array([F[gi[g], MASK[mask], L, E].mean() for g in gs])
        y = Y("all", groups)
        tgt = np.array([meta[g]["domain"] == d for g in groups])
        if (int(tgt.sum()), int((~tgt).sum())) != (16, 48):
            raise SystemExit(f"{d}: {int(tgt.sum())} against {int((~tgt).sum())} groups, expected 16 against 48")
        res["A"], res["p"] = permutation_p(y, tgt, np.random.default_rng(seed(d, "primary", a.split)))
        nb = [g for g in groups if meta[g]["domain"] in (d, NEIGHBOUR[d])]
        ynb = Y("all", nb)
        tnb = np.array([meta[g]["domain"] == d for g in nb])
        if (int(tnb.sum()), int((~tnb).sum())) != (16, 16):
            raise SystemExit(f"{d}: neighbour contrast {int(tnb.sum())} against {int((~tnb).sum())}, expected 16 against 16")
        res["neighbour"] = dict(zip(("A", "p"), permutation_p(ynb, tnb, np.random.default_rng(seed(d, "neighbour", a.split)))))
        gc = [g for g in groups if common_ok[g]]
        tc = np.array([meta[g]["domain"] == d for g in gc])
        res["common"] = {"groups": len(gc), "excluded": [g for g in groups if not common_ok[g]]}
        if tc.any() and (~tc).any():
            a_all_c, a_common = contrast(Y("all", gc), tc), contrast(Y("common", gc), tc)
            verdict = ("not applicable" if not (a_all_c > 0) or math.isnan(a_common) else
                       "the association weakens under the common-token restriction" if a_common < 0.5 * a_all_c else
                       "the association holds on this mask")
            res["common"].update({"A_all_c": a_all_c, "A_common": a_common, "verdict": verdict})
        else:
            res["common"]["verdict"] = "not applicable"
        res["passes_stage"] = bool(res["A"] > 0 and res["p"] <= ALPHA)
        out["domains"][d] = res
    for d, res in out["domains"].items():
        res.setdefault("passes_stage", False)
        if val is not None:
            res["replicated"] = bool(val["domains"][d]["passes_stage"] and res["passes_stage"])
    out["coverage"] = {"masks": list(record.MASKS),
                       "groups": {g: {"domain": meta[g]["domain"], "n": z["n"][windows_of[g]].tolist()} for g in groups},
                       "by_domain": {d: {mk: {"min": float(v.min()), "median": float(np.median(v)), "max": float(v.max())}
                                         for mk, v in ((mk, np.array([z["n"][windows_of[g], MASK[mk]].mean() for g in groups
                                                                       if meta[g]["domain"] == d])) for mk in record.MASKS)}
                                     for d in domains}}

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(v) for v in o]
        return num(o) if isinstance(o, float) else o
    pathlib.Path(a.out).write_text(json.dumps(clean(out), indent=1, allow_nan=False), encoding="utf-8")
    for d, r in out["domains"].items():
        print(d, {k: r[k] for k in ("size_S", "A", "p") if k in r})
    print(f"-> {a.out} sha256 {sha(a.out)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("discover")
    for x in ("records", "manifest", "windows", "dump", "tokenizer"):
        d.add_argument(x)
    d.add_argument("--out", default="selection.json")
    t = sp.add_parser("test")
    for x in ("records", "manifest", "selection", "split"):
        t.add_argument(x)
    t.add_argument("--validation")
    t.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "discover":
        discover(a)
    else:
        a.out = a.out or f"result_{a.split}.json"
        test(a)


if __name__ == "__main__":
    main()
