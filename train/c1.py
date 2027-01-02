"""Check C1 of protocol B (train/PREREG.md, "Set-up" -> "Check C1"):
does the open map's clinical set carry over to the discovery windows routed
by the served GSQ-RCO IQ3_XXS pack?

  - Computes A_d and its 10,000-permutation p-value (p <= 0.0125) on the
    96 discovery windows (12 groups x 2 windows x 4 domains) routed by
    this pack, using map/analysis.py's exact formulas and seed rule.
  - If C1 passes: MAP is the open map's clinical set.
  - If C1 fails: re-runs map/analysis.py's screen, quota and markup guard
    on this pack's discovery routing, then tests A_d and p <= 0.0125 on
    the re-selected set. If that set also fails, stops with:
    "the map does not carry over to this pack".

    python c1.py route [--out DIR]        GPU (on Mike's word): route the 96 discovery windows and run check
    python c1.py check DIR [--out FILE]   CPU: evaluate C1 on an existing routing folder DIR
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "map")]
import analysis as map_analysis  # noqa: E402
import arms  # noqa: E402
import common  # noqa: E402
import dump as map_dump  # noqa: E402
import record as map_record  # noqa: E402

STOP_MESSAGE = "the map does not carry over to this pack"


def discovery_groups_from_windows(
    windows_rows: list[dict],
) -> tuple[list[str], dict[str, list[int]], dict[str, str]]:
    """Build ordered discovery group list, {group: [w0, w1]}, and {group: domain}."""
    windows_of: dict[str, list[int]] = {}
    dom_of: dict[str, str] = {}
    for idx, w in enumerate(windows_rows):
        if w["split"] != "discovery":
            raise ValueError(f"C1 reads discovery windows only, got {w['split']!r}")
        g = w["group"]
        windows_of.setdefault(g, []).append(idx)
        dom_of[g] = w["domain"]
    for g, idxs in windows_of.items():
        if len(idxs) != 2:
            raise ValueError(f"discovery group {g} has {len(idxs)} windows, expected 2")
    return list(windows_of), windows_of, dom_of


def test_carry_over(
    records_npz: pathlib.Path | str | dict,
    windows_rows: list[dict],
    selected_pairs: list[tuple[int, int]],
    *,
    domain: str,
    permutations: int = 10_000,
    alpha: float = 0.0125,
) -> dict:
    """Compute A_d and 10,000-permutation p on the 48 discovery groups."""
    z = np.load(records_npz) if not isinstance(records_npz, dict) else records_npz
    groups, windows_of, dom_of = discovery_groups_from_windows(windows_rows)
    if len(windows_rows) != len(z["n"]):
        raise ValueError("records window count does not match discovery windows")
    is_target = np.array([dom_of[g] == domain for g in groups], dtype=bool)
    n_tgt, n_oth = int(is_target.sum()), int((~is_target).sum())
    if (n_tgt, n_oth) != (12, 36):
        raise ValueError(
            f"{domain}: {n_tgt} against {n_oth} discovery groups, expected 12 against 36"
        )
    if not selected_pairs:
        return {
            "size_S": 0,
            "A_d": None,
            "p": 1.0,
            "passes": False,
        }
    f_win, _ = map_analysis.window_metrics(z["n"], z["hits"], z["weight"])
    gi, F = map_analysis.group_values(f_win, windows_of)
    L_idx, E_idx = np.array(selected_pairs, dtype=np.int64).T
    m_all = map_analysis.MASK["all"]
    y = np.array([F[gi[g], m_all, L_idx, E_idx].mean() for g in groups], dtype=np.float64)
    rng = np.random.default_rng(map_analysis.seed(domain, "primary", "discovery"))
    a_obs, p_val = map_analysis.permutation_p(y, is_target, rng, b=permutations)
    passes = bool(a_obs is not None and a_obs > 0.0 and p_val <= alpha)
    return {
        "size_S": len(selected_pairs),
        "A_d": map_analysis.num(a_obs),
        "p": float(p_val),
        "passes": passes,
    }


def reselect_on_pack(
    records_npz: pathlib.Path | str | dict,
    windows_rows: list[dict],
    dump_path: pathlib.Path | str,
    tok_path: pathlib.Path | str,
    *,
    domains: list[str] | tuple[str, ...],
    routed_per_window: int = 1023,
) -> dict:
    """Re-run map/analysis.py's screen, quota and markup guard on this pack's
    96 discovery windows across all four domains."""
    z = np.load(records_npz) if not isinstance(records_npz, dict) else records_npz
    groups, windows_of, dom_of = discovery_groups_from_windows(windows_rows)
    f_win, m_win = map_analysis.window_metrics(z["n"], z["hits"], z["weight"])
    gi, F = map_analysis.group_values(f_win, windows_of)
    _, M = map_analysis.group_values(m_win, windows_of)
    layers = int(z["hits"].shape[2])
    ids_dump, _ = map_dump.parse(str(dump_path), layers, routed_per_window * len(windows_rows))
    _, _, special = map_record.token_flags(str(tok_path))
    piece = map_analysis.decoder(str(tok_path))

    sets_out: dict[str, dict] = {}
    for d in domains:
        target = [gi[g] for g in groups if dom_of[g] == d]
        others = [gi[g] for g in groups if dom_of[g] != d]
        if (len(target), len(others)) != (12, 36):
            raise ValueError(
                f"{d}: {len(target)} against {len(others)} discovery groups, expected 12 against 36"
            )
        t_f, passes, fmean = map_analysis.screen(F, M, target, others)
        ks = [k for g in groups if dom_of[g] == d for k in windows_of[g]]
        pos = np.concatenate(
            [np.arange(k * routed_per_window, (k + 1) * routed_per_window) for k in ks]
        )
        toks = np.concatenate(
            [np.asarray(windows_rows[k]["ids"][:routed_per_window]) for k in ks]
        )
        counted = (
            np.tile(np.arange(routed_per_window) >= map_record.FIRST_COUNTED, len(ks))
            & ~special[toks]
        )
        sub = ids_dump[:, pos]

        def guard(
            l: int,
            e: int,
            *,
            toks=toks,
            sub=sub,
            counted=counted,
            t_f=t_f,
            fmean=fmean,
        ):
            pieces = [
                piece(t)
                for t in map_analysis.top_tokens(toks, sub, l, e, counted)
            ]
            return map_analysis.guard_fails(pieces), {
                "layer": l,
                "expert": e,
                "t_f": map_analysis.num(t_f[l, e]),
                "mean_f_all": map_analysis.num(fmean[l, e]),
            }

        if map_analysis.GUARD_BEFORE_QUOTA:
            verdicts = {
                (int(l), int(e)): guard(int(l), int(e))
                for l, e in zip(*np.nonzero(passes))
            }
            removed = [v for f_, v in verdicts.values() if f_]
            screened = passes.copy()
            for (l, e), (f_, _) in verdicts.items():
                screened[l, e] &= not f_
            chosen = map_analysis.quota(t_f, screened)
            kept = [verdicts[le][1] for le in chosen]
        else:
            chosen = map_analysis.quota(t_f, passes)
            kept, removed = [], []
            for l, e in chosen:
                f_, v = guard(l, e)
                (removed if f_ else kept).append(v)
        kept.sort(key=lambda r: (r["layer"], r["expert"]))
        removed.sort(key=lambda r: (r["layer"], r["expert"]))
        sets_out[d] = {
            "selected": kept,
            "removed_by_guard": removed,
            "passed_before_quota": int(passes.sum()),
            "after_quota": len(chosen),
        }
    return {"guard_before_quota": map_analysis.GUARD_BEFORE_QUOTA, "sets": sets_out}


def evaluate_c1(
    pack_records_npz: pathlib.Path,
    windows_rows: list[dict],
    dump_path: pathlib.Path,
    tok_path: pathlib.Path,
    open_map_selection: dict,
    *,
    domain: str,
    domains: list[str] | tuple[str, ...],
    permutations: int = 10_000,
    alpha: float = 0.0125,
    routed_per_window: int = 1023,
) -> dict:
    """Evaluate C1 and, if needed, its fallback selection on this pack."""
    by_dom, _ = arms.load_selection_sets(open_map_selection, domains)
    primary = test_carry_over(
        pack_records_npz,
        windows_rows,
        by_dom[domain],
        domain=domain,
        permutations=permutations,
        alpha=alpha,
    )
    window_meta = [
        {
            "page_id": w["page_id"],
            "window": w["window"],
            "group": w["group"],
            "domain": w["domain"],
            "split": w["split"],
            "ids_sha256": w["ids_sha256"],
        }
        for w in windows_rows
    ]
    if primary["passes"]:
        return {
            "status": "c1_passed",
            "fallback": False,
            "domain": domain,
            "primary": primary,
            "pack_records": str(pack_records_npz),
            "window_meta": window_meta,
        }

    reselected = reselect_on_pack(
        pack_records_npz,
        windows_rows,
        dump_path,
        tok_path,
        domains=domains,
        routed_per_window=routed_per_window,
    )
    fb_by_dom, _ = arms.load_selection_sets(reselected, domains)
    fallback_test = test_carry_over(
        pack_records_npz,
        windows_rows,
        fb_by_dom[domain],
        domain=domain,
        permutations=permutations,
        alpha=alpha,
    )
    if fallback_test["passes"]:
        return {
            "status": "fallback_passed",
            "fallback": True,
            "domain": domain,
            "primary": primary,
            "fallback_test": fallback_test,
            "selection": reselected,
            "pack_records": str(pack_records_npz),
            "window_meta": window_meta,
        }
    return {
        "status": "stopped",
        "fallback": True,
        "result": STOP_MESSAGE,
        "domain": domain,
        "primary": primary,
        "fallback_test": fallback_test,
        "selection": reselected,
        "pack_records": str(pack_records_npz),
        "window_meta": window_meta,
    }


def route_discovery_on_pack(out_dir: pathlib.Path) -> pathlib.Path:
    """GPU step (run only on Mike's word): route the 96 discovery windows
    through Tundra with STRATA_DBG_FEAT on and record schema-4 records_pack.npz."""
    S = common.S
    L = common.local(
        (
            "dataset_dir",
            "tokenizer",
            "tundra_exe",
            "pack_dir",
            "trunk_gguf",
            "ple_gguf",
            "expert_profile",
        )
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    wins = common.published_windows(
        L["dataset_dir"], L["tokenizer"], split="discovery", domains=S["domains"]
    )
    if len(wins) != 96:
        raise SystemExit(f"expected 96 discovery windows, got {len(wins)}")
    w_jsonl = out_dir / "discovery_windows.jsonl"
    w_jsonl.write_text(
        "".join(json.dumps(w) + "\n" for w in wins), encoding="utf-8"
    )
    dump_path = out_dir / "dump.bin"
    cfg = common.base_engine_cfg(L)
    args = common.engine_args_scoring(cfg, max_tokens=S["window"])
    strata_env = {
        **common.SCORING_ENV,
        "STRATA_DBG_FEAT": str(dump_path),
        "STRATA_DBG_FEAT_LAYERS": "-1",
    }
    requests = [("GEN 1", w["ids"]) for w in wins]
    run_meta = common.run_serve_session(
        args,
        requests,
        cwd=cfg.get("cwd"),
        strata_env=strata_env,
        stderr_path=out_dir / "stderr.txt",
    )
    routed = S["window"] - 1
    ids_d, w_d = map_dump.parse(
        str(dump_path), S["model"]["layers"], routed * len(wins)
    )
    flags = map_record.token_flags(str(L["tokenizer"]))
    common_toks = None
    c_json = L["dataset_dir"] / "common.json"
    if c_json.is_file():
        common_toks = np.asarray(
            json.loads(c_json.read_text(encoding="utf-8"))["ids"]
        )
    rec = {"n": [], "hits": [], "weight": []}
    for k, win in enumerate(wins):
        sl = slice(k * routed, (k + 1) * routed)
        n, h, wt = map_record.window_record(
            win["ids"], ids_d[:, sl], w_d[:, sl], flags, common_toks
        )
        rec["n"].append(n)
        rec["hits"].append(h)
        rec["weight"].append(wt)
    rec_path = out_dir / "records_pack.npz"
    np.savez_compressed(
        rec_path,
        schema=4,
        masks=np.array(map_record.MASKS),
        ids_sha256=np.array([x["ids_sha256"] for x in wins]),
        n=np.array(rec["n"]),
        hits=np.array(rec["hits"]),
        weight=np.array(rec["weight"]),
    )
    (out_dir / "route_run.json").write_text(
        json.dumps({"hardware": common.hardware_info(), **run_meta}, indent=1),
        encoding="utf-8",
    )
    return rec_path


def main(argv: list[str]) -> int:
    common.limit_cpu()
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p_route = sp.add_parser("route")
    p_route.add_argument("--out", type=pathlib.Path, default=None)
    p_check = sp.add_parser("check")
    p_check.add_argument("dir", type=pathlib.Path)
    p_check.add_argument("--out", type=pathlib.Path, default=None)
    a = ap.parse_args(argv)

    S = common.S
    L = common.local(("dataset_dir", "tokenizer", "runs_dir"))
    c1_dir = (a.out or (L["runs_dir"] / "c1")) if a.cmd == "route" else a.dir
    if a.cmd == "route":
        route_discovery_on_pack(c1_dir)
    wins = [
        json.loads(line)
        for line in (c1_dir / "discovery_windows.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    open_sel = json.loads(
        (L["dataset_dir"] / "selection.json").read_text(encoding="utf-8")
    )
    res = evaluate_c1(
        c1_dir / "records_pack.npz",
        wins,
        c1_dir / "dump.bin",
        L["tokenizer"],
        open_sel,
        domain=S["domain"],
        domains=S["domains"],
        permutations=S["c1"]["permutations"],
        alpha=S["c1"]["alpha"],
        routed_per_window=S["window"] - 1,
    )
    out_file = (a.out if a.cmd == "check" and a.out else None) or (c1_dir / "c1.json")
    out_file.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"C1 status: {res['status']} -> {out_file}")
    return 2 if res["status"] == "stopped" else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
