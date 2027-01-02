"""Arm builders for protocol B (train/PREREG.md, "Set-up" -> "Check C0",
"Check C1", "Arms"):

  - MAP: the open map's set for the domain (or C1's fallback selection on
    this pack), optionally reduced per layer by C0's share f in {1, 3/4, 1/2}
    (rounded up per layer, keeping the experts with the largest discovery
    routing weight on this pack).
  - BUSY: for each expert of MAP (busiest first per layer), the expert of
    its layer outside the union of all four domains' sets whose summed
    routing weight on the domain's discovery windows is nearest, among those
    whose share of domain discovery tokens is at most `busy_max_ratio` (2.0)
    times their share of contrast discovery tokens (physics and astronomy);
    ties to the smaller expert index; without replacement.
  - RANDOM: in every layer, as many experts outside the four-domain union
    as MAP has there; one draw per seed (draw seed `random_seed_base + seed`).

    python arms.py build [--c1 C1.json] [--c0 C0.json] [--out ARMS.json]
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "map")]
import common  # noqa: E402
import record as map_record  # noqa: E402


def load_selection_sets(
    selection_data: dict, domains: list[str] | tuple[str, ...]
) -> tuple[dict[str, list[tuple[int, int]]], set[tuple[int, int]]]:
    """Return ({domain: sorted [(layer, expert)]}, union_of_all_domains)."""
    sets_raw = selection_data["sets"]
    by_dom: dict[str, list[tuple[int, int]]] = {}
    union: set[tuple[int, int]] = set()
    for d in domains:
        entries = sets_raw[d]["selected"] if isinstance(sets_raw[d], dict) else sets_raw[d]
        pairs = sorted(
            (int(r["layer"]), int(r["expert"])) if isinstance(r, dict) else (int(r[0]), int(r[1]))
            for r in entries
        )
        by_dom[d] = pairs
        union.update(pairs)
    return by_dom, union


def discovery_routing_stats(
    records_npz: pathlib.Path | str | dict,
    window_domains: list[str],
    window_splits: list[str],
    *,
    domain: str,
    contrast_domains: list[str] | tuple[str, ...],
) -> dict[str, np.ndarray]:
    """From a schema-4 records.npz (full 352-window dataset or 96-window
    discovery pack dump), compute mask-'all' discovery routing arrays [L, E]:
      - domain_weight: summed routing weight on the domain's discovery windows
      - contrast_weight: summed routing weight on contrast discovery windows
      - domain_share: share of counted domain discovery tokens routed to (l, e)
      - contrast_share: share of counted contrast discovery tokens routed to (l, e)
    """
    z = np.load(records_npz) if not isinstance(records_npz, dict) else records_npz
    if len(window_domains) != len(z["n"]) or len(window_splits) != len(z["n"]):
        raise ValueError("records window count disagrees with metadata list")
    masks = [str(x) for x in z["masks"]]
    m_all = masks.index("all")

    dom_idx = [
        i
        for i, (d, sp) in enumerate(zip(window_domains, window_splits))
        if sp == "discovery" and d == domain
    ]
    con_set = set(contrast_domains)
    con_idx = [
        i
        for i, (d, sp) in enumerate(zip(window_domains, window_splits))
        if sp == "discovery" and d in con_set
    ]
    if not dom_idx or not con_idx:
        raise ValueError("missing discovery windows for domain or contrast")

    n_dom = int(z["n"][dom_idx, m_all].sum())
    n_con = int(z["n"][con_idx, m_all].sum())
    if n_dom <= 0 or n_con <= 0:
        raise ValueError("non-positive counted token totals in discovery records")

    dom_hits = z["hits"][dom_idx, m_all].astype(np.float64).sum(0)
    con_hits = z["hits"][con_idx, m_all].astype(np.float64).sum(0)
    dom_w = z["weight"][dom_idx, m_all].astype(np.float64).sum(0) * map_record.UNIT
    con_w = z["weight"][con_idx, m_all].astype(np.float64).sum(0) * map_record.UNIT
    return {
        "domain_weight": dom_w,
        "contrast_weight": con_w,
        "domain_share": dom_hits / n_dom,
        "contrast_share": con_hits / n_con,
        "n_domain_tokens": np.array(n_dom, dtype=np.int64),
        "n_contrast_tokens": np.array(n_con, dtype=np.int64),
    }


def apply_c0_share(
    map_pairs: list[tuple[int, int]],
    share: float,
    pack_domain_weight: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    """Keep per layer `ceil(count * share)` experts of `map_pairs` with the
    largest discovery routing weight on this pack (ties to smaller expert id)."""
    if not 0.0 < share <= 1.0:
        raise ValueError(f"share must be in (0, 1], got {share}")
    pairs = sorted({(int(l), int(e)) for l, e in map_pairs})
    if share == 1.0:
        return pairs
    if pack_domain_weight is None:
        raise ValueError("pack_domain_weight is required when C0 share < 1.0")
    by_layer: dict[int, list[int]] = collections.defaultdict(list)
    for l, e in pairs:
        by_layer[l].append(e)
    kept: list[tuple[int, int]] = []
    for l in sorted(by_layer):
        es = by_layer[l]
        k = math.ceil(len(es) * share)
        ranked = sorted(es, key=lambda e: (-float(pack_domain_weight[l, e]), e))
        kept.extend((l, e) for e in sorted(ranked[:k]))
    return kept


def build_busy(
    map_pairs: list[tuple[int, int]],
    union_set: set[tuple[int, int]],
    domain_weight: np.ndarray,
    domain_share: np.ndarray,
    contrast_share: np.ndarray,
    *,
    num_experts: int = 256,
    max_ratio: float = 2.0,
    weight_floor: float = 1e-12,
) -> list[tuple[int, int]]:
    """Build BUSY (section 5's control rule): outside `union_set`,
    `domain_share <= max_ratio * contrast_share`, nearest summed domain
    discovery routing weight on a log scale (`abs(log w_q - log w_e)` with
    `weight_floor = 1e-12`, busiest first within each layer, ties to smaller
    expert index), without replacement."""
    pairs = [(int(l), int(e)) for l, e in map_pairs]
    if len(set(pairs)) != len(pairs):
        raise ValueError("map_pairs contains duplicate (layer, expert) entries")
    flr = float(weight_floor)
    taken: dict[int, set[int]] = collections.defaultdict(set)
    chosen: list[tuple[int, int]] = []
    ordered = sorted(pairs, key=lambda le: (le[0], -float(domain_weight[le]), le[1]))
    for l, e in ordered:
        log_target = math.log(max(float(domain_weight[l, e]), flr))
        free = [
            q
            for q in range(num_experts)
            if (l, q) not in union_set
            and q not in taken[l]
            and float(domain_share[l, q]) <= max_ratio * float(contrast_share[l, q])
        ]
        if not free:
            raise ValueError(
                f"layer {l}: no eligible BUSY expert outside the four-domain union"
            )
        best_q = min(
            free,
            key=lambda q: (
                abs(math.log(max(float(domain_weight[l, q]), flr)) - log_target),
                q,
            ),
        )
        taken[l].add(best_q)
        chosen.append((l, best_q))
    return sorted(chosen)


def build_random(
    map_pairs: list[tuple[int, int]],
    union_set: set[tuple[int, int]],
    *,
    num_experts: int = 256,
    seed: int,
    seed_base: int = 20270102,
) -> list[tuple[int, int]]:
    """Build RANDOM for one seed: per layer, draw as many experts outside
    `union_set` as `map_pairs` has in that layer, using PCG64(seed_base + seed)."""
    by_layer: dict[int, int] = collections.Counter(int(l) for l, _ in map_pairs)
    rng = np.random.default_rng(int(seed_base) + int(seed))
    chosen: list[tuple[int, int]] = []
    for l in sorted(by_layer):
        need = by_layer[l]
        pool = [e for e in range(num_experts) if (l, e) not in union_set]
        if len(pool) < need:
            raise ValueError(
                f"layer {l}: pool outside union has {len(pool)} < {need} experts"
            )
        draw = sorted(int(x) for x in rng.choice(pool, size=need, replace=False))
        chosen.extend((l, e) for e in draw)
    return chosen


def per_layer_counts(pairs: list[tuple[int, int]]) -> dict[int, int]:
    c = collections.Counter(int(l) for l, _ in pairs)
    return {l: c[l] for l in sorted(c)}


def resolve_share_and_pack_weight(
    *,
    share_override: float | None,
    c0_data: dict | None,
    c1_data: dict | None,
    domain: str,
    contrast_domains: list[str] | tuple[str, ...],
) -> tuple[float, np.ndarray | None]:
    """Resolve C0 share and verify that any share < 1.0 uses *this pack's*
    discovery routing records from C1 (never falling back to Balanced v3)."""
    if share_override is not None:
        share = float(share_override)
    elif c0_data is not None:
        cs = c0_data.get("chosen_share")
        if not c0_data.get("ok") or cs is None:
            raise SystemExit(
                "C0 did not pass (ok is false or chosen_share is null); stopping"
            )
        share = float(cs)
    else:
        share = 1.0

    if not (0.0 < share <= 1.0):
        raise SystemExit(f"invalid C0 share {share}")
    if share == 1.0:
        return 1.0, None
    if not (c1_data and "pack_records" in c1_data and "window_meta" in c1_data):
        raise SystemExit(
            "C0 share < 1.0 requires --c1 with pack_records so MAP is subsetted "
            "by this pack's discovery routing (not Balanced v3)"
        )
    w_meta = c1_data["window_meta"]
    pack_stats = discovery_routing_stats(
        pathlib.Path(c1_data["pack_records"]),
        [r["domain"] for r in w_meta],
        [r["split"] for r in w_meta],
        domain=domain,
        contrast_domains=contrast_domains,
    )
    return share, pack_stats["domain_weight"]


def cmd_build(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--c1", type=pathlib.Path, help="optional c1.json result")
    ap.add_argument("--c0", type=pathlib.Path, help="optional c0.json result")
    ap.add_argument("--share", type=float, default=None, help="override C0 share")
    ap.add_argument("--out", type=pathlib.Path, default=None)
    a = ap.parse_args(argv)

    S = common.S
    L = common.local(("dataset_dir", "runs_dir"))
    ds = L["dataset_dir"]
    manifest, _, arts = common.load_dataset_index(ds)

    c1_data = json.loads(a.c1.read_text(encoding="utf-8")) if a.c1 else None
    if c1_data and c1_data.get("status") == "stopped":
        raise SystemExit(f"C1 stopped the protocol: {c1_data.get('result')}")
    c0_data = json.loads(a.c0.read_text(encoding="utf-8")) if a.c0 else None

    sel_file = ds / "selection.json"
    if c1_data and c1_data.get("fallback"):
        sel_data = c1_data["selection"]
        rec_path = pathlib.Path(c1_data["pack_records"])
        w_meta = c1_data["window_meta"]
        w_doms = [r["domain"] for r in w_meta]
        w_splits = [r["split"] for r in w_meta]
        routing_source = "pack_c1_fallback"
    else:
        sel_data = json.loads(sel_file.read_text(encoding="utf-8"))
        rec_path = ds / "records.npz"
        order = [int(pid) for pid, _ in manifest["window_order"]]
        w_doms = [arts[pid]["domain"] for pid in order]
        w_splits = [arts[pid]["split"] for pid in order]
        routing_source = "dataset_records_npz"

    sets_by_dom, union_set = load_selection_sets(sel_data, S["domains"])
    stats = discovery_routing_stats(
        rec_path,
        w_doms,
        w_splits,
        domain=S["domain"],
        contrast_domains=S["contrast_domains"],
    )

    share, pack_dom_w = resolve_share_and_pack_weight(
        share_override=a.share,
        c0_data=c0_data,
        c1_data=c1_data,
        domain=S["domain"],
        contrast_domains=S["contrast_domains"],
    )

    map_pairs = apply_c0_share(sets_by_dom[S["domain"]], share, pack_dom_w)
    busy_pairs = build_busy(
        map_pairs,
        union_set,
        stats["domain_weight"],
        stats["domain_share"],
        stats["contrast_share"],
        num_experts=S["model"]["experts"],
        max_ratio=S["arms"]["busy_max_ratio"],
        weight_floor=float(S["arms"].get("busy_weight_floor", 1e-12)),
    )
    random_by_seed = {
        str(seed): build_random(
            map_pairs,
            union_set,
            num_experts=S["model"]["experts"],
            seed=seed,
            seed_base=S["arms"]["random_seed_base"],
        )
        for seed in S["seeds"]
    }

    out_path = a.out or (L["runs_dir"] / "arms.json")
    payload = {
        "domain": S["domain"],
        "share": share,
        "busy_distance": "log",
        "routing_source": routing_source,
        "numpy_version": np.__version__,
        "inputs_sha256": {
            "settings_json": common.sha_file(HERE / "settings.json"),
            "selection_json": common.sha_file(sel_file),
            "records_npz": common.sha_file(rec_path),
            "c1_json": common.sha_file(a.c1) if a.c1 else None,
            "c0_json": common.sha_file(a.c0) if a.c0 else None,
        },
        "union_count": len(union_set),
        "count_per_arm": len(map_pairs),
        "layers_active": len(per_layer_counts(map_pairs)),
        "MAP": [[l, e] for l, e in map_pairs],
        "BUSY": [[l, e] for l, e in busy_pairs],
        "RANDOM": {
            k: [[l, e] for l, e in v] for k, v in random_by_seed.items()
        },
    }
    common.atomic_write_text(out_path, json.dumps(payload, indent=1))
    print(
        f"MAP={len(map_pairs)} BUSY={len(busy_pairs)} "
        f"RANDOM={[len(v) for v in random_by_seed.values()]} "
        f"(share={share:g}, union={len(union_set)}) -> {out_path}"
    )
    return 0


def main(argv: list[str]) -> int:
    common.limit_cpu()
    if not argv or argv[0] != "build":
        raise SystemExit(__doc__)
    return cmd_build(argv[1:])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
