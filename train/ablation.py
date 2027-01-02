"""Two-stage causal ablation arm for protocol B (train/PREREG.md, "Arms" #4):

  - Candidates: per layer, the 24 experts with the largest summed routing
    weight on the domain's discovery windows routed by this pack (from C1).
  - Removal: one expert at a time (`STRATA_DBG_EXPERT_MASK` in `ban` mode,
    one process per removal; the router picks replacements).
  - Ranking metric:
        (loss_rise_domain - loss_rise_contrast) / domain_routing_weight_removed
    where loss is in nats per scored token (positions 256..1021) and
    `domain_routing_weight_removed` is the expert's mean routing weight per
    scored domain token in the unmasked base pass of that stage.
  - Stage 1: 8 domain and 8 contrast discovery windows (first window of each
    of the first 8 domain groups in key order; first window of each of the
    first 4 physics and first 4 astronomy groups in key order) -> top 12 per
    layer advance.
  - Stage 2: those 12 per layer on all 24 domain discovery windows and 24
    contrast discovery windows (both windows of the first 6 physics and first
    6 astronomy groups in key order) -> take per layer as many top Stage-2
    experts as MAP has there. Overlap with MAP is allowed and reported.

    python ablation.py plan [--c1 C1.json] [--arms ARMS.json] [--out DIR]
    python ablation.py run --stage 1|2 [--dir DIR]        GPU (on Mike's word)
    python ablation.py select [--dir DIR] [--arms ARMS.json] [--out FILE]
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "map")]
import arms  # noqa: E402
import common  # noqa: E402
import dump as map_dump  # noqa: E402


def single_ban_mask(layers: int, experts: int, layer: int, expert: int) -> bytes:
    """40 x 256 uint8 table with 1 at (layer, expert) and 0 elsewhere."""
    if not (0 <= layer < layers and 0 <= expert < experts):
        raise ValueError(f"mask index ({layer}, {expert}) out of bounds")
    m = np.zeros((layers, experts), dtype=np.uint8)
    m[layer, expert] = 1
    return m.tobytes()


def select_stage_windows(
    discovery_windows: list[dict],
    draw_by_domain: dict[str, list[dict]],
    *,
    domain: str,
    contrast_domains: list[str] | tuple[str, ...],
    domain_groups: int,
    contrast_groups_each: int,
    windows_per_group: int,
) -> list[dict]:
    """Deterministically pick discovery windows in the draw's key order.
    Never touches validation or test splits."""
    if windows_per_group not in (1, 2):
        raise ValueError("windows_per_group must be 1 or 2")
    by_pg = {(int(w["page_id"]), int(w["window"])): w for w in discovery_windows}
    picked: list[dict] = []

    def take(dom: str, n_groups: int, role_tag: str):
        disc = [
            r
            for r in sorted(draw_by_domain[dom], key=lambda r: r["key"])
            if r["split"] == "discovery"
        ]
        if len(disc) < n_groups:
            raise ValueError(f"{dom}: {len(disc)} discovery groups < {n_groups}")
        for r in disc[:n_groups]:
            pid = int(r["representative"])
            for w_idx in range(windows_per_group):
                w = dict(by_pg[(pid, w_idx)])
                w["ablation_pile"] = role_tag
                picked.append(w)

    take(domain, domain_groups, "domain")
    for cdom in contrast_domains:
        take(cdom, contrast_groups_each, "contrast")
    return picked


def candidates_from_pack_routing(
    pack_domain_weight: np.ndarray,
    active_layers: list[int] | set[int],
    *,
    per_layer: int = 24,
) -> dict[int, list[int]]:
    """Per active layer, the top `per_layer` experts by summed domain
    discovery routing weight on this pack (ties to smaller expert id,
    excluding zero-weight experts)."""
    out: dict[int, list[int]] = {}
    num_experts = int(pack_domain_weight.shape[1])
    for l in sorted(active_layers):
        pos_es = [e for e in range(num_experts) if float(pack_domain_weight[l, e]) > 0.0]
        ranked = sorted(
            pos_es, key=lambda e: (-float(pack_domain_weight[l, e]), e)
        )
        out[int(l)] = ranked[:per_layer]
    return out


def rank_layer_candidates(
    base_domain_loss: np.ndarray,
    base_contrast_loss: np.ndarray,
    candidate_losses: dict[int, tuple[np.ndarray, np.ndarray]],
    removed_domain_weight: dict[int, float],
) -> list[dict]:
    """Rank one layer's candidate experts by
    (rise_domain - rise_contrast) / removed_domain_weight, ties to smaller
    expert index."""
    base_dom = float(np.mean(base_domain_loss, dtype=np.float64))
    base_con = float(np.mean(base_contrast_loss, dtype=np.float64))
    rows: list[dict] = []
    for e, (abl_dom, abl_con) in candidate_losses.items():
        rise_dom = float(np.mean(abl_dom, dtype=np.float64)) - base_dom
        rise_con = float(np.mean(abl_con, dtype=np.float64)) - base_con
        net_rise = rise_dom - rise_con
        w_rem = float(removed_domain_weight.get(e, 0.0))
        score = net_rise / w_rem if w_rem > 0.0 else -math.inf
        rows.append(
            {
                "expert": int(e),
                "rise_domain": rise_dom,
                "rise_contrast": rise_con,
                "net_rise": net_rise,
                "removed_domain_weight": w_rem,
                "score": score,
            }
        )
    rows.sort(
        key=lambda r: (
            -r["score"] if math.isfinite(r["score"]) else math.inf,
            r["expert"],
        )
    )
    return rows


def select_ablation_arm(
    stage2_rankings: dict[int, list[dict]],
    map_pairs: list[tuple[int, int]],
) -> dict:
    """Take per layer as many top Stage-2 experts as MAP has in that layer,
    and report the overlap with MAP."""
    counts = arms.per_layer_counts(map_pairs)
    chosen: list[tuple[int, int]] = []
    for l, need in counts.items():
        ranked = stage2_rankings.get(l, [])
        if len(ranked) < need:
            raise ValueError(
                f"layer {l}: Stage 2 has {len(ranked)} ranked candidates < {need}"
            )
        for r in ranked[:need]:
            chosen.append((l, int(r["expert"])))
    chosen.sort()
    map_set = set((int(l), int(e)) for l, e in map_pairs)
    overlap = sorted(map_set & set(chosen))
    return {
        "ABLATION": [[l, e] for l, e in chosen],
        "count": len(chosen),
        "overlap_with_MAP_count": len(overlap),
        "overlap_with_MAP_share": (len(overlap) / len(chosen)) if chosen else 0.0,
        "overlap_with_MAP": [[l, e] for l, e in overlap],
    }


def _score_states_dir(
    head,
    states_path: pathlib.Path,
    windows: list[dict],
    *,
    counted_from: int,
    streams: int,
    hidden: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Score states.bin (prefill length T = window - 2) -> (dom_losses, con_losses)."""
    import torch

    T = len(windows[0]["ids"]) - 2
    mm = np.memmap(
        states_path, dtype=np.uint16, mode="r", shape=(len(windows), T, streams * hidden)
    )
    losses = np.zeros(len(windows), dtype=np.float64)
    with torch.inference_mode():
        for i, w in enumerate(windows):
            targets = torch.tensor(
                w["ids"][counted_from + 1 : T + 1], device=head.dev, dtype=torch.long
            )[:, None]
            lp = head(mm[i, counted_from:]).gather(1, targets)[:, 0]
            losses[i] = -float(lp.double().mean().item())
    dom_mask = np.array([w["ablation_pile"] == "domain" for w in windows], dtype=bool)
    return losses[dom_mask], losses[~dom_mask]


def _domain_weights_on_stage(
    feat_path: pathlib.Path,
    windows: list[dict],
    *,
    layers: int,
    experts: int,
    counted_from: int,
) -> np.ndarray:
    """Mean routing weight per scored domain token [layers, experts] from a
    stage's unmasked base dump (positions counted_from .. T - 1)."""
    T = len(windows[0]["ids"]) - 2
    ids, w = map_dump.parse(str(feat_path), layers, T * len(windows))
    dom_indices = [i for i, row in enumerate(windows) if row["ablation_pile"] == "domain"]
    n_pos = len(dom_indices) * (T - counted_from)
    out = np.zeros((layers, experts), dtype=np.float64)
    for idx in dom_indices:
        sl = slice(idx * T + counted_from, (idx + 1) * T)
        for l in range(layers):
            e_flat = ids[l, sl].reshape(-1).astype(np.int64)
            w_flat = w[l, sl].reshape(-1).astype(np.float64)
            out[l] += np.bincount(e_flat, weights=w_flat, minlength=experts)
    return out / max(1, n_pos)


def build_ablation_pass_env(
    run_dir: pathlib.Path, mask_bytes: bytes | None = None
) -> dict[str, str]:
    """Build Tundra environment variables for an ablation pass.
    `STRATA_DBG_FEAT` stays on in *every* pass (both base and single-expert
    removals, matching README section 2's G2) so base and removal passes take
    the exact same chunked engine prefill path."""
    env = {
        **common.SCORING_ENV,
        "STRATA_PREFILL_DUMP_R_ALL": str(run_dir / "states.bin"),
        "STRATA_DBG_FEAT": str(run_dir / "feat.bin"),
        "STRATA_DBG_FEAT_LAYERS": "-1",
    }
    if mask_bytes is not None:
        mpath = run_dir / "ban.mask"
        mpath.write_bytes(mask_bytes)
        env["STRATA_DBG_EXPERT_MASK"] = str(mpath)
        env["STRATA_DBG_EXPERT_MASK_MODE"] = "ban"
    return env


def _run_ablation_pass(
    cfg: dict,
    windows: list[dict],
    run_dir: pathlib.Path,
    *,
    layers: int,
    streams: int,
    hidden: int,
    mask_bytes: bytes | None = None,
) -> None:
    if (run_dir / "states.bin").is_file() and (run_dir / "done.json").is_file():
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    T = len(windows[0]["ids"]) - 2
    args = common.engine_args_scoring(cfg, max_tokens=len(windows[0]["ids"]))
    env = build_ablation_pass_env(run_dir, mask_bytes)
    # Match G3b/G6-T prefill scoring: drop the last token so prefill covers T = window - 2
    reqs = [("GEN 1", w["ids"][:-1]) for w in windows]
    meta = common.run_serve_session(
        args,
        reqs,
        cwd=cfg.get("cwd"),
        strata_env=env,
        stderr_path=run_dir / "stderr.txt",
    )
    want_bytes = len(windows) * T * streams * hidden * 2
    got_bytes = (run_dir / "states.bin").stat().st_size
    if got_bytes != want_bytes:
        raise SystemExit(
            f"{run_dir}: states.bin has {got_bytes} bytes, expected {want_bytes}"
        )
    if mask_bytes is not None:
        err = (run_dir / "stderr.txt").read_text(encoding="utf-8", errors="replace")
        hits = len(re.findall(r"expert mask: layer \d+", err))
        if hits != layers * len(windows):
            raise SystemExit(
                f"{run_dir}: mask logged {hits} layer checks, expected {layers * len(windows)}"
            )
        if (run_dir / "feat.bin").is_file():
            (run_dir / "feat.bin").unlink()
    common.atomic_write_text(run_dir / "done.json", json.dumps(meta, indent=1))


def cmd_plan(a) -> int:
    S = common.S
    L = common.local(("dataset_dir", "tokenizer", "runs_dir"))
    out_dir = a.out or (L["runs_dir"] / "ablation")
    out_dir.mkdir(parents=True, exist_ok=True)
    c1_path = a.c1 or (L["runs_dir"] / "c1" / "c1.json")
    arms_path = a.arms or (L["runs_dir"] / "arms.json")
    c1_data = json.loads(c1_path.read_text(encoding="utf-8"))
    arms_data = json.loads(arms_path.read_text(encoding="utf-8"))
    if c1_data.get("status") == "stopped":
        raise SystemExit("C1 stopped the protocol")

    _, draw_by_dom, _ = common.load_dataset_index(L["dataset_dir"])
    disc_wins = common.published_windows(
        L["dataset_dir"], L["tokenizer"], split="discovery", domains=S["domains"]
    )
    ab = S["ablation"]
    s1_wins = select_stage_windows(
        disc_wins,
        draw_by_dom,
        domain=S["domain"],
        contrast_domains=S["contrast_domains"],
        domain_groups=ab["stage1_domain_groups"],
        contrast_groups_each=ab["stage1_contrast_groups_each"],
        windows_per_group=1,
    )
    s2_wins = select_stage_windows(
        disc_wins,
        draw_by_dom,
        domain=S["domain"],
        contrast_domains=S["contrast_domains"],
        domain_groups=ab["stage2_domain_groups"],
        contrast_groups_each=ab["stage2_contrast_groups_each"],
        windows_per_group=2,
    )
    w_meta = c1_data["window_meta"]
    p_stats = arms.discovery_routing_stats(
        pathlib.Path(c1_data["pack_records"]),
        [r["domain"] for r in w_meta],
        [r["split"] for r in w_meta],
        domain=S["domain"],
        contrast_domains=S["contrast_domains"],
    )
    map_pairs = [(int(l), int(e)) for l, e in arms_data["MAP"]]
    active_layers = sorted({l for l, _ in map_pairs})
    cands = candidates_from_pack_routing(
        p_stats["domain_weight"],
        active_layers,
        per_layer=ab["candidates_per_layer"],
    )
    plan = {
        "active_layers": active_layers,
        "stage1_candidates": {str(l): es for l, es in cands.items()},
        "stage1_window_count": len(s1_wins),
        "stage2_window_count": len(s2_wins),
    }
    (out_dir / "plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
    (out_dir / "stage1_windows.jsonl").write_text(
        "".join(json.dumps(w) + "\n" for w in s1_wins), encoding="utf-8"
    )
    (out_dir / "stage2_windows.jsonl").write_text(
        "".join(json.dumps(w) + "\n" for w in s2_wins), encoding="utf-8"
    )
    total_s1 = sum(len(es) for es in cands.values())
    print(
        f"ablation plan: {len(active_layers)} active layers, {total_s1} Stage-1 "
        f"removals ({len(s1_wins)} windows), Stage-2 ({len(s2_wins)} windows) -> {out_dir}"
    )
    return 0


def cmd_run_stage(a) -> int:
    from evaluate import Head

    S = common.S
    L = common.local(
        (
            "runs_dir",
            "tundra_exe",
            "pack_dir",
            "trunk_gguf",
            "ple_gguf",
            "expert_profile",
        )
    )
    ab_dir = a.dir or (L["runs_dir"] / "ablation")
    plan = json.loads((ab_dir / "plan.json").read_text(encoding="utf-8"))
    stage = int(a.stage)
    wins = [
        json.loads(x)
        for x in (ab_dir / f"stage{stage}_windows.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if x.strip()
    ]
    if stage == 1:
        cands = {int(l): es for l, es in plan["stage1_candidates"].items()}
    else:
        s1_res = json.loads((ab_dir / "stage1_ranking.json").read_text(encoding="utf-8"))
        keep = S["ablation"]["stage2_keep_per_layer"]
        cands = {
            int(l): [int(r["expert"]) for r in rows[:keep]]
            for l, rows in s1_res["rankings"].items()
        }

    cfg = common.base_engine_cfg(L)
    M = S["model"]
    sdir = ab_dir / f"stage{stage}"
    base_dir = sdir / "base"
    _run_ablation_pass(
        cfg,
        wins,
        base_dir,
        layers=M["layers"],
        streams=M["streams"],
        hidden=M["hidden"],
        mask_bytes=None,
    )
    w_dom = _domain_weights_on_stage(
        base_dir / "feat.bin",
        wins,
        layers=M["layers"],
        experts=M["experts"],
        counted_from=S["counted_from"],
    )
    head = Head(L["trunk_gguf"], dev="cuda")
    base_dom_l, base_con_l = _score_states_dir(
        head,
        base_dir / "states.bin",
        wins,
        counted_from=S["counted_from"],
        streams=M["streams"],
        hidden=M["hidden"],
    )

    rankings: dict[str, list[dict]] = {}
    for l in sorted(cands):
        cand_losses: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        rem_w: dict[int, float] = {}
        for e in cands[l]:
            rdir = sdir / f"L{l:02d}_E{e:03d}"
            losses_npz = rdir / "losses.npz"
            if losses_npz.is_file() and (rdir / "done.json").is_file():
                z = np.load(losses_npz)
                dl = z["domain_loss"].astype(np.float64)
                cl = z["contrast_loss"].astype(np.float64)
            else:
                _run_ablation_pass(
                    cfg,
                    wins,
                    rdir,
                    layers=M["layers"],
                    streams=M["streams"],
                    hidden=M["hidden"],
                    mask_bytes=single_ban_mask(M["layers"], M["experts"], l, e),
                )
                dl, cl = _score_states_dir(
                    head,
                    rdir / "states.bin",
                    wins,
                    counted_from=S["counted_from"],
                    streams=M["streams"],
                    hidden=M["hidden"],
                )
                common.atomic_savez(
                    losses_npz, domain_loss=dl, contrast_loss=cl
                )
                if (rdir / "states.bin").is_file():
                    (rdir / "states.bin").unlink()
            cand_losses[e] = (dl, cl)
            rem_w[e] = float(w_dom[l, e])
        rankings[str(l)] = rank_layer_candidates(
            base_dom_l, base_con_l, cand_losses, rem_w
        )
        print(f"stage {stage} layer {l:02d}: ranked {len(cands[l])} experts", flush=True)

    out_f = ab_dir / f"stage{stage}_ranking.json"
    out_f.write_text(
        json.dumps(
            {
                "stage": stage,
                "base_domain_loss": float(base_dom_l.mean()),
                "base_contrast_loss": float(base_con_l.mean()),
                "rankings": rankings,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    print(f"stage {stage} ranking -> {out_f}")
    return 0


def cmd_select(a) -> int:
    L = common.local(("runs_dir",))
    ab_dir = a.dir or (L["runs_dir"] / "ablation")
    arms_path = a.arms or (L["runs_dir"] / "arms.json")
    arms_data = json.loads(arms_path.read_text(encoding="utf-8"))
    s2 = json.loads((ab_dir / "stage2_ranking.json").read_text(encoding="utf-8"))
    rankings = {int(l): rows for l, rows in s2["rankings"].items()}
    map_pairs = [(int(l), int(e)) for l, e in arms_data["MAP"]]
    sel = select_ablation_arm(rankings, map_pairs)
    out_f = a.out or (ab_dir / "ablation_arm.json")
    out_f.write_text(json.dumps(sel, indent=1), encoding="utf-8")
    arms_data["ABLATION"] = sel["ABLATION"]
    arms_data["ABLATION_overlap_with_MAP"] = {
        "count": sel["overlap_with_MAP_count"],
        "share": sel["overlap_with_MAP_share"],
    }
    arms_path.write_text(json.dumps(arms_data, indent=1), encoding="utf-8")
    print(
        f"ABLATION selected: {sel['count']} experts, overlap with MAP = "
        f"{sel['overlap_with_MAP_count']} ({sel['overlap_with_MAP_share']:.1%}) -> {out_f}"
    )
    return 0


def main(argv: list[str]) -> int:
    common.limit_cpu()
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p_plan = sp.add_parser("plan")
    p_plan.add_argument("--c1", type=pathlib.Path, default=None)
    p_plan.add_argument("--arms", type=pathlib.Path, default=None)
    p_plan.add_argument("--out", type=pathlib.Path, default=None)
    p_run = sp.add_parser("run")
    p_run.add_argument("--stage", type=int, choices=(1, 2), required=True)
    p_run.add_argument("--dir", type=pathlib.Path, default=None)
    p_sel = sp.add_parser("select")
    p_sel.add_argument("--dir", type=pathlib.Path, default=None)
    p_sel.add_argument("--arms", type=pathlib.Path, default=None)
    p_sel.add_argument("--out", type=pathlib.Path, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        return cmd_plan(a)
    if a.cmd == "run":
        return cmd_run_stage(a)
    return cmd_select(a)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
