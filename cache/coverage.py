"""Coverage of a frozen expert cache under ranked profiles: cache/PREREG.md (frozen 2026-12-28, sha256 1471e5b9...).

    python coverage.py validation RECORDS.npz MANIFEST.json DRAW.json SELECTION.json NATIVE_EXPERTS.txt NATIVE.bin HF_UNIFORM.bin
           --embedded EMBEDDED.bin --embedded-per-byte EMBEDDED_PB.bin [--out result_validation.json]
    python coverage.py test       (the same arguments) --validation result_validation.json [--out result_test.json]

Rules, in PREREG's words where it has them:
- f_all[w, l, e] = hits / n of window w, mask all; a group's value is the mean of its two windows. Both come from the map's
  own frozen code (map/analysis.py: load, window_metrics, group_values), so the definitions are the map's, in float64,
  and the groups are in the order of the manifest's window order.
- cov_g(C) = sum over (l, e) in C of f_all[g, l, e] / 320 (40 layers x 8 routed experts per token).
- A profile is an order over the 10,240 pairs. For a budget B (bytes = GiB x 2^30), C is the longest prefix whose summed
  slot bytes stay within B: blob = 256 (Q4S header) + body_bytes (the sixth number after "sk" in native_experts.txt),
  slot = ceil(blob / 256) x 256 (slot guard 0), and the walk stops at the first pair that does not fit
  (Tundra c7da096 engine/src/program/generate.cpp:12597-12611; without STRATA_KQP_SPILL the profile is used as read).
- Profiles from discovery groups only: dom(d, a) by f_d + a * f_all (ties: f_all, then layer, expert), gen48 by f_all,
  gen12 by the mean over the first 3 discovery groups of each domain in draw.json's order, neighbour(d) = dom(neighbour
  of d, a); fixed files native, hf-uniform and embedded (both sorts are required inputs; each is a profile only if
  its order differs from native); uniform = expert-major (0,0), (1,0), (2,0) ...;
  oracle(d) by the mean over d's 16 groups of the scored split (in-sample ceiling). Descending, ties by (layer, expert).
  Per-byte variants rank by score / slot bytes with the same ties.
- a in {0, 0.1, 0.25, 0.5, 1, 2, 4, 8}, chosen on validation: maximise the mean over domains of
  Delta_d(a) = mean over d's 16 validation groups of cov(dom(d, a)) - cov(gen48) at B* = 5.5 GiB; ties to the smaller a.
- Test, once: D_g = cov_g(dom(d, a)) - cov_g(gen48), D'_g = cov_g(dom(d, a)) - cov_g(native), on d's 16 test groups, at
  5.5 GiB (the gate) and 4 GiB (registered second point). Exact one-sided sign-flip test over all 2^16 sign vectors:
  p = #{s : mean(s * D) >= mean(D) - 1e-12 * max(1, |mean(D)|)} / 65,536. A contrast passes if mean > 0, p <= 0.0125 and
  mean >= 0.01 (one point of lookups). A domain passes if D and D' pass at 5.5; Gate 1: at least 3 of 4 domains.
- The result files carry every profile's 64 per-group values cov_g of the split at every grid budget, so everything
  above can be recomputed from the JSON alone. The test run also writes dom(d) at the chosen a, gen48 and gen12 as
  STRP v1 into profiles/ beside the result, with their checksums in it.
- validation refuses to run unless this file is committed and unchanged; test refuses without the committed validation
  result of the same inputs and the same code. Neither overwrites an existing output.
"""
import argparse
import hashlib
import json
import os
import pathlib
import struct
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "map"))
import analysis  # noqa: E402  (the map's frozen analysis-1: load, window_metrics, group_values, NEIGHBOUR)

VERSION = "cache-1"
N_LAYER, N_EXPERT, TOP_K = 40, 256, 8
N_PAIRS = N_LAYER * N_EXPERT
Q4S_HEADER = 256
GIB = 2 ** 30
B_STAR, B_SECOND = 5.5, 4.0
GRID = (2.0, 4.0, 5.5, 8.0, 12.0, 16.0)
ALPHAS = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
P_MAX, MIN_MEAN = 0.0125, 0.01
GATE_DOMAINS = 3
GEN12_PER_DOMAIN = 3
NEIGHBOUR = analysis.NEIGHBOUR
CODE = pathlib.Path(__file__).resolve()
PUBLISHED = ("gen48", "gen12")   # plus dom(d) at the chosen alpha: written by the test run as STRP v1
FROZEN = {  # cache/PREREG.md, "Data" and "Profiles"
    "records": "dc36f3333abb93a23ec2d04f14116ce8ff2f3eb8a72c17a070cab5f933312111",
    "manifest": "85cad4ff2217f9cc2879075fd518159948f3e5d6bc577a56891943e32c7550a2",
    "native_experts": "faea24f606a491e4469004641ac3cff74560530d0a4fe84572ffdacee40ec735",
    "native": "0e0001755c0483faeab341816dbc47e98e0cfc465b4e1d64530f6e43b8b5a628",
    "hf_uniform": "b4b6390adf9b89a3f81683632b1d36ad6cce1390d49ba7457a95f330b024ee36",
    "selection": "e595c5d13be2e32fe3f052d6abb8b371e75666ecb820793041d743c51d2e8914",   # map/PREREG.md item 17
}


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


# ---------- the pack's slot sizes ----------

def read_slots(path):
    """native_experts.txt (v6 Q4S pack) -> slot bytes [N_LAYER, N_EXPERT] int64; every pair exactly once"""
    body = np.zeros((N_LAYER, N_EXPERT), dtype=np.int64)
    seen = np.zeros((N_LAYER, N_EXPERT), dtype=bool)
    for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        f = line.split()
        if f[0] != "sk" or len(f) not in (7, 8):
            raise SystemExit(f"native_experts.txt: not a Q4S (sk) line: {line!r}")
        l, e, b = int(f[1]), int(f[2]), int(f[6])       # sk layer expert gu_code dn_code dn_off body_bytes [sxd_off]
        if not (0 <= l < N_LAYER and 0 <= e < N_EXPERT) or b <= 0 or seen[l, e]:
            raise SystemExit(f"native_experts.txt: bad or repeated pair: {line!r}")
        body[l, e], seen[l, e] = b, True
    if not seen.all():
        raise SystemExit(f"native_experts.txt: {int((~seen).sum())} pairs missing")
    return slot_stride(body + Q4S_HEADER)


def slot_stride(blob):
    """ExpertCache::slot_stride with guard 0: rounded up to a multiple of 256"""
    return (blob + 255) // 256 * 256


# ---------- profiles as orders ----------

def read_strp(path):
    """STRP v1 -> order [N_PAIRS, 2] (layer, expert), as read_expert_profile reads its ranked list; refused unless it
    ranks every pair exactly once"""
    raw = pathlib.Path(path).read_bytes()
    if len(raw) < 24 or raw[:4] != b"STRP":
        raise SystemExit(f"{path}: not an STRP file")
    version, nl, ne, _want, n_ranked = struct.unpack_from("<5I", raw, 4)
    if (version, nl, ne, n_ranked) != (1, N_LAYER, N_EXPERT, N_PAIRS) or len(raw) < 24 + 4 * n_ranked:
        raise SystemExit(f"{path}: not a full {N_LAYER}x{N_EXPERT} STRP v1 profile")
    order = np.frombuffer(raw, dtype="<u2", count=2 * n_ranked, offset=24).reshape(-1, 2).astype(np.int64)
    check_order(order, str(path))
    return order


def write_strp(order, path):
    """order -> STRP v1, 81,944 bytes, the layout of Tundra's extract_qwen4_strp.build_strp_v1"""
    pathlib.Path(path).write_bytes(strp_bytes(order))


def strp_bytes(order):
    """order -> the bytes of an STRP v1 file"""
    check_order(order, "order")
    table = np.full((N_LAYER, N_EXPERT), -1, dtype="<i4")
    table[order[:, 0], order[:, 1]] = np.arange(N_PAIRS, dtype="<i4")
    return b"STRP" + struct.pack("<5I", 1, N_LAYER, N_EXPERT, N_PAIRS, N_PAIRS) + \
        order.astype("<u2").tobytes() + table.tobytes()


def check_order(order, what):
    if order.shape != (N_PAIRS, 2) or order.min() < 0 or (order[:, 0] >= N_LAYER).any() or (order[:, 1] >= N_EXPERT).any():
        raise SystemExit(f"{what}: pairs out of range")
    flat = order[:, 0] * N_EXPERT + order[:, 1]
    if len(np.unique(flat)) != N_PAIRS:
        raise SystemExit(f"{what}: does not rank every pair exactly once")


def rank(*keys):
    """keys [N_LAYER, N_EXPERT], most important first, each sorted descending; then (layer, expert) ascending -> order"""
    l, e = np.meshgrid(np.arange(N_LAYER), np.arange(N_EXPERT), indexing="ij")
    cols = [e.ravel(), l.ravel()] + [-np.asarray(k, dtype=np.float64).ravel() for k in reversed(keys)]
    for c in cols[2:]:
        if np.isnan(c).any():
            raise SystemExit("a ranking score is NA")
    idx = np.lexsort(cols)                                  # the last key is the primary one
    return np.stack([l.ravel()[idx], e.ravel()[idx]], axis=1)


def uniform_order():
    """Tundra's write_uniform_profile on CUDA: every layer's expert 0, then expert 1, ..."""
    return np.array([(l, e) for e in range(N_EXPERT) for l in range(N_LAYER)], dtype=np.int64)


def resident(order, slots, budget_bytes):
    """the prefix of order whose slot bytes fit in budget_bytes, stopping at the first pair that does not fit -> mask"""
    sizes = slots[order[:, 0], order[:, 1]]
    k = int(np.searchsorted(np.cumsum(sizes), budget_bytes, side="right"))   # cumsum[k-1] <= budget < cumsum[k]
    mask = np.zeros((N_LAYER, N_EXPERT), dtype=bool)
    mask[order[:k, 0], order[:k, 1]] = True
    return mask


def coverage(F, mask):
    """F [G, N_LAYER, N_EXPERT] group values of f_all, mask [N_LAYER, N_EXPERT] -> cov_g [G]"""
    return (F * mask).sum(axis=(1, 2)) / (N_LAYER * TOP_K)


# ---------- the test ----------

def sign_flip_p(D):
    """exact one-sided sign-flip p over all 2^len(D) sign vectors"""
    D = np.asarray(D, dtype=np.float64)
    n = len(D)
    bits = (np.arange(2 ** n)[:, None] >> np.arange(n)[None, :]) & 1
    means = ((1 - 2 * bits) * D[None, :]).mean(axis=1)
    obs = D.mean()
    return int((means >= obs - 1e-12 * max(1.0, abs(obs))).sum()) / 2 ** n


def contrast(D):
    m, p = float(np.mean(D)), sign_flip_p(D)
    return {"mean": m, "p": p, "passes": bool(m > 0 and p <= P_MAX and m >= MIN_MEAN)}


def choose_alpha(delta):
    """delta {alpha: {domain: Delta_d}} -> the alpha with the largest mean over domains, ties to the smaller alpha"""
    best = None
    for a in sorted(delta):
        v = float(np.mean([delta[a][d] for d in sorted(delta[a])]))
        if best is None or v > best[1]:
            best = (a, v)
    return best[0]


# ---------- the run ----------

def profiles(F, groups, meta, domains, draw, split_groups, slots, fixed):
    """every profile's order, keyed by name"""
    gi = {g: i for i, g in enumerate(groups)}
    disc = [g for g in groups if meta[g]["split"] == "discovery"]
    mean_over = lambda gs: F[[gi[g] for g in groups if g in set(gs)]].mean(axis=0)   # noqa: E731  manifest order
    f_all = mean_over(disc)
    f_dom = {d: mean_over([g for g in disc if meta[g]["domain"] == d]) for d in domains}
    first = []
    for d in domains:
        drawn = [x["group"] for x in draw["draw"][d] if x["split"] == "discovery"]
        first += drawn[:GEN12_PER_DOMAIN]
    f_12 = mean_over(first)
    per_byte = lambda s: s / slots   # noqa: E731
    out = {"gen48": rank(f_all), "gen12": rank(f_12), "gen48_per_byte": rank(per_byte(f_all)),
           "uniform": uniform_order()}
    out.update(fixed)
    for d in domains:
        for a in ALPHAS:
            s = f_dom[d] + a * f_all
            out[f"dom:{d}:{a}"] = rank(s, f_all)
            out[f"dom_per_byte:{d}:{a}"] = rank(per_byte(s), per_byte(f_all))
        out[f"oracle:{d}"] = rank(mean_over([g for g in split_groups if meta[g]["domain"] == d]))
    return out, first


def run(a):
    split = a.cmd
    for name, path in (("records", a.records), ("manifest", a.manifest), ("native_experts", a.native_experts),
                       ("native", a.native), ("hf_uniform", a.hf_uniform), ("selection", a.selection)):
        if sha(path) != FROZEN[name]:
            raise SystemExit(f"{name}: {path} is not the frozen file")
    out_path = pathlib.Path(a.out or f"result_{split}.json")
    if out_path.exists():
        raise SystemExit(f"{out_path} exists: a result is written once")
    code_sha = sha(CODE)
    committed(CODE, "coverage.py")
    prof_dir = out_path.parent / "profiles"
    if split == "test" and prof_dir.exists():
        raise SystemExit(f"{prof_dir} exists: profiles are written once")
    z, m, order, windows_of, meta, domains = analysis.load(a.records, a.manifest)
    if m["files"]["draw.json"] != sha(a.draw):
        raise SystemExit("draw.json is not the manifest's draw")
    draw = json.loads(pathlib.Path(a.draw).read_text(encoding="utf-8"))
    sel = json.loads(pathlib.Path(a.selection).read_text(encoding="utf-8"))
    val = None
    if split == "test":
        if not a.validation:
            raise SystemExit("test is opened only after the validation result is committed: give --validation")
        committed(pathlib.Path(a.validation).resolve(), "the validation result")
        val = json.loads(pathlib.Path(a.validation).read_text(encoding="utf-8"))
        if val["split"] != "validation" or val["code"] != code_sha or \
                {k: v for k, v in val["files"].items() if k != "validation"} != files_of(a):
            raise SystemExit("the validation result is not of these inputs and this code")
    f, _ = analysis.window_metrics(z["n"], z["hits"], z["weight"])
    _, F_all_masks = analysis.group_values(f, windows_of)
    groups = list(windows_of)
    F = F_all_masks[:, analysis.MASK["all"]]                       # [G, L, E]
    if np.isnan(F).any():
        raise SystemExit("a group's f_all is NA")
    slots = read_slots(a.native_experts)
    fixed = {"native": read_strp(a.native), "hf_uniform": read_strp(a.hf_uniform)}
    embedded_note = {}
    for key, path in (("embedded", a.embedded), ("embedded_per_byte", a.embedded_per_byte)):
        o = read_strp(path)
        same = bool((o == fixed["native"]).all())
        embedded_note[key] = {"sha256": sha(path), "same_order_as_native": same}
        if not same:
            fixed[key] = o
    split_groups = [g for g in groups if meta[g]["split"] == split]
    profs, gen12_groups = profiles(F, groups, meta, domains, draw, split_groups, slots, fixed)
    Fs = F[[groups.index(g) for g in split_groups]]
    cov = {name: {str(B): coverage(Fs, resident(o, slots, int(B * GIB))) for B in GRID} for name, o in profs.items()}
    rows = {d: [i for i, g in enumerate(split_groups) if meta[g]["domain"] == d] for d in domains}

    res = {"version": VERSION, "split": split, "numpy": np.__version__, "code": code_sha, "files": files_of(a),
           "budgets_gib": list(GRID), "b_star": B_STAR, "b_second": B_SECOND, "alphas": list(ALPHAS),
           "slot_bytes_total": int(slots.sum()), "gen12_groups": gen12_groups, "embedded": embedded_note,
           "groups": [{"group": g, "domain": meta[g]["domain"]} for g in split_groups],
           "cov": {name: {B: v.tolist() for B, v in by_b.items()} for name, by_b in cov.items()},
           "resident_pairs": {name: {str(B): int(resident(o, slots, int(B * GIB)).sum()) for B in GRID}
                              for name, o in profs.items()}}
    bs = str(B_STAR)
    if split == "validation":
        delta = {al: {d: float(np.mean(cov[f"dom:{d}:{al}"][bs][rows[d]] - cov["gen48"][bs][rows[d]])) for d in domains}
                 for al in ALPHAS}
        res["delta"] = {str(al): v for al, v in delta.items()}
        res["alpha"] = choose_alpha(delta)
    else:
        res["files"]["validation"] = sha(a.validation)
        al = float(val["alpha"])
        res["alpha"] = al
        res["contrasts"] = test_contrasts(cov, rows, domains, al, sel, F, split_groups, groups, profs, slots)
        res["domains_passing"], res["gate1"] = gate(res["contrasts"], domains)
        blobs = {f"{name}.bin": strp_bytes(profs[key])
                 for name, key in [(f"dom_{d}", f"dom:{d}:{al}") for d in domains] + [(n, n) for n in PUBLISHED]}
        res["profiles_written"] = {name: hashlib.sha256(b).hexdigest() for name, b in blobs.items()}
    text = json.dumps(res, indent=1, allow_nan=False) + "\n"        # serialised before anything is written
    if split == "test":
        prof_dir.mkdir(parents=True)
        for name, b in blobs.items():
            (prof_dir / name).write_bytes(b)
    out_path.write_text(text, encoding="utf-8")
    print(f"{out_path}: alpha {res['alpha']}" + (f", gate 1 {res['gate1']} ({len(res['domains_passing'])} of 4)"
                                                   if split == "test" else ""))


def test_contrasts(cov, rows, domains, al, sel, F, split_groups, groups, profs, slots):
    out = {}
    Fs = F[[groups.index(g) for g in split_groups]]
    for d in domains:
        dom = f"dom:{d}:{al}"
        out[d] = {}
        for B in (B_STAR, B_SECOND):
            b = str(B)
            r = rows[d]
            D = cov[dom][b][r] - cov["gen48"][b][r]
            Dp = cov[dom][b][r] - cov["native"][b][r]
            c, cp = contrast(D), contrast(Dp)
            out[d][b] = {"D": c, "D_prime": cp, "domain_passes": c["passes"] and cp["passes"]}
        out[d]["reading"] = reading(out[d][str(B_STAR)]["domain_passes"], out[d][str(B_SECOND)]["domain_passes"])
        # secondary, exploratory
        sec = {}
        for B in (B_STAR, B_SECOND):
            b = str(B)
            r = rows[d]
            others = [i for dd in domains if dd != d for i in rows[dd]]
            sec[b] = {
                "vs_neighbour": float(np.mean(cov[dom][b][r] - cov[f"dom:{NEIGHBOUR[d]}:{al}"][b][r])),
                "vs_gen12": float(np.mean(cov[dom][b][r] - cov["gen12"][b][r])),
                "wrong_profile_vs_gen48": float(np.mean(cov[dom][b][others] - cov["gen48"][b][others])),
                "wrong_profile_vs_native": float(np.mean(cov[dom][b][others] - cov["native"][b][others])),
            }
        S = np.zeros((N_LAYER, N_EXPERT), dtype=bool)
        for x in sel["sets"][d]["selected"]:
            S[x["layer"], x["expert"]] = True
        Fd = Fs[rows[d]]
        for B in (B_STAR, B_SECOND):
            md = resident(profs[dom], slots, int(B * GIB)).astype(np.float64)
            mg = resident(profs["gen48"], slots, int(B * GIB)).astype(np.float64)
            sec[str(B)]["D_from_S_d"] = float(np.mean(coverage(Fd, (md - mg) * S)))
            sec[str(B)]["D_outside_S_d"] = float(np.mean(coverage(Fd, (md - mg) * ~S)))
        out[d]["secondary"] = sec
    return out


def gate(contrasts, domains):
    """Gate 1, decided at B* only: the domains whose D and D' both pass there, and whether at least 3 of 4 do"""
    passed = [d for d in domains if contrasts[d][str(B_STAR)]["domain_passes"]]
    return passed, len(passed) >= GATE_DOMAINS


def reading(at_star, at_second):
    """the registered reading of the second point (PREREG, "The budget"); the gate is decided at B*"""
    if at_star and at_second:
        return "holds at both"
    if at_star:
        return "holds at the decode cache size, not with the prompt path's borrow"
    if at_second:
        return "passes at 4 only; the gate is still decided at 5.5"
    return "does not pass"


def files_of(a):
    return {"records": sha(a.records), "manifest": sha(a.manifest), "draw": sha(a.draw), "selection": sha(a.selection),
            "native_experts": sha(a.native_experts), "native": sha(a.native), "hf_uniform": sha(a.hf_uniform),
            "embedded": sha(a.embedded), "embedded_per_byte": sha(a.embedded_per_byte)}


def committed(path, what):
    """refuse unless path is tracked by git and equal to its HEAD version"""
    root = git_root(path)
    rel = path.relative_to(root).as_posix()
    ok = subprocess.run(["git", "ls-files", "--error-unmatch", rel], capture_output=True, cwd=root, env=git_env()).returncode == 0 \
        and subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=root, env=git_env()).returncode == 0
    if not ok:
        raise SystemExit(f"{what} ({path}) is not committed, or differs from the commit")


def git_env():
    """the environment without GIT_* (a hook's GIT_DIR would point git at another repository)"""
    return {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}


def git_root(path):
    r = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=path.parent, capture_output=True, text=True, env=git_env())
    if r.returncode != 0:
        raise SystemExit(f"{path} is not in a git repository")
    return pathlib.Path(r.stdout.strip()).resolve()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for split in ("validation", "test"):
        p = sp.add_parser(split)
        for x in ("records", "manifest", "draw", "selection", "native_experts", "native", "hf_uniform"):
            p.add_argument(x)
        p.add_argument("--embedded", required=True, help="extract_qwen4_strp.py --sort p_hit, extracted before any coverage")
        p.add_argument("--embedded-per-byte", required=True, help="extract_qwen4_strp.py --sort per_byte")
        p.add_argument("--out")
        if split == "test":
            p.add_argument("--validation", required=True)
    a = ap.parse_args()
    if a.cmd == "validation":
        a.validation = None
    run(a)


if __name__ == "__main__":
    main()
