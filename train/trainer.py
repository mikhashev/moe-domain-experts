"""Cleaned trainer for protocol B (train/PREREG.md, "Set-up"):

  - Reads expert lists from `arms.json` (MAP, BUSY, RANDOM per seed, ABLATION)
    and training / held-out windows from `texts.py`'s `roles.json` and
    `windows_<role>.jsonl` (zero validation or test text ever opened).
  - Logs per step, for every trained expert, the routed tokens and summed
    routing weight (`expert_tokens.jsonl` + cumulative summary in `done.json`).
  - Evaluates held-out loss (and 4-prompt 4-gram repetition on the first 4
    held-out domain groups in key order) every 50 steps.
  - Subcommands:
      python trainer.py c0 [--arms ARMS.json] [--c1 C1.json]
      python trainer.py run --arm ARM --seed S --rate R --steps N [--stop M] --kl K [--name NAME]
      python trainer.py search [--arms ARMS.json]
      python trainer.py suite [--arms ARMS.json] [--search SEARCH.json]

All GPU runs execute only when explicitly invoked after the protocol freeze.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import pathlib
import subprocess
import sys
import time

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import arms as arms_mod  # noqa: E402
import common  # noqa: E402
import lora_gguf  # noqa: E402
import model as model_mod  # noqa: E402

NOT_FINITE_EXIT = 3


def peak_gb(dev: str | torch.device) -> float:
    return (
        float(torch.cuda.max_memory_reserved() / (2**30))
        if str(dev).startswith("cuda")
        else 0.0
    )


def light(fn, *xs):
    return (
        checkpoint(fn, *xs, use_reentrant=False)
        if torch.is_grad_enabled()
        else fn(*xs)
    )


def repeated_ngram_share(tokens: list[int], n: int = 4) -> float:
    """Share of n-grams in `tokens` already seen earlier in `tokens`."""
    if len(tokens) < n:
        return 0.0
    total = len(tokens) - n + 1
    seen: set[tuple[int, ...]] = set()
    repeated = 0
    for i in range(total):
        ng = tuple(tokens[i : i + n])
        if ng in seen:
            repeated += 1
        else:
            seen.add(ng)
    return repeated / total


def loss_of(m, h: torch.Tensor, ids: torch.Tensor, counted_from: int) -> torch.Tensor:
    """Per-window token log-probabilities on positions `counted_from .. S - 1`."""

    def one(q: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.log_softmax(m.logits(q), dim=1).gather(1, y)[:, 0]

    return torch.stack(
        [
            light(
                one,
                q[counted_from:],
                y[counted_from + 1 : len(q) + 1, None].to(q.device),
            )
            for q, y in zip(h, ids)
        ]
    )


def kl_of(m, h: torch.Tensor, base: torch.Tensor, counted_from: int) -> torch.Tensor:
    """KL(start || trained), averaged over counted positions in chunks of 256."""

    def piece(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            p = torch.log_softmax(m.logits(a), dim=1)
        return (p.exp() * (p - torch.log_softmax(m.logits(b), dim=1))).sum(dim=1)

    chunks = [
        light(piece, a, b)
        for a, b in zip(base[counted_from:].split(256), h[counted_from:].split(256))
    ]
    return torch.cat(chunks).mean()


def generate_continuations(
    m,
    prompts: list[list[int]],
    *,
    new_tokens: int,
    temperature: float = 0.0,
    top_k: int = 20,
    seed: int = 0,
    served: bool = False,
) -> list[list[int]]:
    """Autoregressive greedy (`temperature == 0`) or top-k sampled continuation
    (`top_k = 20` matching Tundra's `--serve` sampler)."""
    if not prompts or new_tokens <= 0:
        return [[] for _ in prompts]
    seq = torch.tensor(prompts, dtype=torch.long)
    gen = torch.Generator().manual_seed(int(seed))
    ctx = m.served() if served else torch.no_grad()
    with ctx:
        for _ in range(int(new_tokens)):
            h = m.states(seq)
            last_logits = m.logits(h[:, -1:, :])[:, 0, :].float().cpu()
            if temperature <= 0.0:
                nxt = last_logits.argmax(dim=-1, keepdim=True)
            else:
                scaled = last_logits / float(temperature)
                if 0 < int(top_k) < scaled.shape[-1]:
                    k_vals, k_idx = torch.topk(scaled, k=int(top_k), dim=-1)
                    probs_k = torch.softmax(k_vals, dim=-1)
                    pick = torch.multinomial(probs_k, num_samples=1, generator=gen)
                    nxt = k_idx.gather(-1, pick)
                else:
                    probs = torch.softmax(scaled, dim=-1)
                    nxt = torch.multinomial(probs, num_samples=1, generator=gen)
            seq = torch.cat([seq, nxt.long()], dim=1)
    p_len = len(prompts[0])
    return [row[p_len:].tolist() for row in seq]


def eval_repetition_on_prompts(
    m,
    prompts: list[list[int]],
    *,
    new_tokens: int,
    sample_temp: float,
    sample_seed: int,
    sample_top_k: int = 20,
    ngram: int = 4,
    served: bool = False,
) -> dict[str, float]:
    greedy = generate_continuations(
        m, prompts, new_tokens=new_tokens, temperature=0.0, served=served
    )
    sampled = generate_continuations(
        m,
        prompts,
        new_tokens=new_tokens,
        temperature=sample_temp,
        top_k=sample_top_k,
        seed=sample_seed,
        served=served,
    )
    return {
        "greedy": round(
            float(np.mean([repeated_ngram_share(g, ngram) for g in greedy])), 6
        ),
        "sampled": round(
            float(np.mean([repeated_ngram_share(s, ngram) for s in sampled])), 6
        ),
    }


def load_training_roles(texts_dir: pathlib.Path) -> tuple[dict, dict[str, list[dict]]]:
    """Load `roles.json` and all four `windows_<role>.jsonl` files, verifying
    their sha256 and checking that no validation or test group is present."""
    texts_dir = pathlib.Path(texts_dir)
    roles_meta = json.loads((texts_dir / "roles.json").read_text(encoding="utf-8"))
    windows: dict[str, list[dict]] = {}
    for role in ("train_domain", "held_out_domain", "train_kl", "held_out_other"):
        info = roles_meta["roles"][role]
        for g in info["groups"]:
            if g["split"] not in ("discovery", "unused"):
                raise SystemExit(f"{role} contains forbidden split {g['split']!r}")
        p = texts_dir / f"windows_{role}.jsonl"
        if common.sha_file(p) != info["windows_sha256"]:
            raise SystemExit(f"{p}: sha256 disagrees with roles.json")
        windows[role] = [
            json.loads(line)
            for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    return roles_meta, windows


def held_out_eval_prompts(
    held_out_domain_windows: list[dict],
    roles_meta: dict,
    *,
    n_prompts: int = 4,
    prompt_tokens: int = 256,
) -> list[list[int]]:
    """First `prompt_tokens` tokens of the first `n_prompts` held-out domain
    groups in the draw's key order (`roles.json` preserves key order)."""
    first_win_by_group: dict[str, list[int]] = {}
    for w in held_out_domain_windows:
        if int(w["index"]) == 0 and w["group"] not in first_win_by_group:
            first_win_by_group[w["group"]] = w["ids"][:prompt_tokens]
    ordered_groups = [
        g["group"] for g in roles_meta["roles"]["held_out_domain"]["groups"]
    ]
    out = [
        first_win_by_group[g]
        for g in ordered_groups
        if g in first_win_by_group
    ][:n_prompts]
    return out


def arm_pairs_from_json(arms_data: dict, arm: str, seed: int) -> list[tuple[int, int]]:
    base_arm = "MAP" if arm == "MAP_nokl" else arm
    if base_arm not in arms_data:
        raise SystemExit(f"arm {base_arm!r} is missing from arms.json")
    entry = arms_data[base_arm]
    if base_arm == "RANDOM":
        raw = entry[str(seed)]
    else:
        raw = entry
    return [(int(l), int(e)) for l, e in raw]


def evaluate_held_out(
    m,
    held_domain: list[dict],
    held_other: list[dict],
    *,
    counted_from: int,
    batch_size: int,
    served: bool = False,
) -> dict[str, list[float]]:
    """Return `{pile: [per-window loss in nats]}` for `domain` and each other
    domain in `held_other`."""
    by_pile: dict[str, list[dict]] = {"domain": held_domain}
    for d in sorted({w["domain"] for w in held_other}):
        by_pile[d] = [w for w in held_other if w["domain"] == d]
    res: dict[str, list[float]] = {}
    ctx_fn = m.served if served else torch.no_grad
    for pile, rows in by_pile.items():
        vals: list[float] = []
        for i in range(0, len(rows), batch_size):
            ids = torch.tensor(
                [r["ids"][:-1] for r in rows[i : i + batch_size]], dtype=torch.long
            )
            with ctx_fn():
                lp = loss_of(m, m.states(ids[:, :-1]), ids, counted_from)
                vals.extend((-lp.mean(dim=1)).double().tolist())
        res[pile] = [round(float(v), 6) for v in vals]
    return res


def train_step(
    m,
    opt: torch.optim.Optimizer,
    dom_windows: list[dict],
    kl_windows: list[dict],
    *,
    kl_weight: float,
    clip: float,
    counted_from: int,
) -> tuple[float, float, float, dict[str, dict]]:
    """One optimizer update; returns (domain_loss, kl_val, grad_norm, per_expert_routing)."""
    batch_rows = dom_windows + (kl_windows if kl_weight > 0.0 else [])
    ids = torch.tensor([r["ids"][:-1] for r in batch_rows], dtype=torch.long)
    n_dom = len(dom_windows)
    seq_len = int(ids.shape[1] - 1)
    if kl_weight > 0.0 and kl_windows:
        with m.start():
            base = m.states(ids[n_dom:, :-1])
    else:
        base = None

    with model_mod.record_step_routing(
        m, n_domain_seqs=n_dom, seq_len=seq_len, counted_from=counted_from
    ) as step_routing:
        h = m.states(ids[:, :-1])
        loss = -loss_of(m, h[:n_dom], ids[:n_dom], counted_from).mean()
        if base is not None:
            far = torch.stack(
                [kl_of(m, a, b, counted_from) for a, b in zip(h[n_dom:], base)]
            ).mean()
        else:
            far = h.new_zeros(())
        (loss + float(kl_weight) * far).backward()

    trainable = [p for p in m.parameters() if p.requires_grad]
    norm = torch.nn.utils.clip_grad_norm_(trainable, float(clip))
    if not torch.isfinite(norm):
        print("gradient is not finite, stopping with code 3", flush=True)
        raise SystemExit(NOT_FINITE_EXIT)
    opt.step()
    opt.zero_grad()
    return float(loss.detach()), float(far.detach()), float(norm), dict(step_routing)


def summarize_routing_totals(
    totals: dict[str, dict[str, float | int]],
) -> dict:
    dom_tok = sum(int(v["domain_tokens"]) for v in totals.values())
    dom_cnt_tok = sum(int(v["domain_counted_tokens"]) for v in totals.values())
    dom_w = sum(float(v["domain_weight"]) for v in totals.values())
    dom_cnt_w = sum(float(v["domain_counted_weight"]) for v in totals.values())
    kl_tok = sum(int(v["kl_tokens"]) for v in totals.values())
    kl_w = sum(float(v["kl_weight"]) for v in totals.values())
    return {
        "total_domain_routed_tokens": dom_tok,
        "total_domain_counted_routed_tokens": dom_cnt_tok,
        "total_domain_routed_weight": round(dom_w, 6),
        "total_domain_counted_routed_weight": round(dom_cnt_w, 6),
        "total_kl_routed_tokens": kl_tok,
        "total_kl_routed_weight": round(kl_w, 6),
        "per_expert": totals,
    }


def pairs_sha256(pairs: list[tuple[int, int]]) -> str:
    norm = sorted([[int(l), int(e)] for l, e in pairs])
    return common.sha_bytes(json.dumps(norm).encode("utf-8"))


def check_done_matches_setup(done_path: pathlib.Path, expected_setup: dict) -> dict:
    """Verify a cached `done.json` matches every field of `expected_setup` so
    stale runs from different settings or expert lists are never reused."""
    done = json.loads(done_path.read_text(encoding="utf-8"))
    for k, want in expected_setup.items():
        if done.get(k) != want:
            raise SystemExit(
                f"{done_path}: stale run ({k}={done.get(k)!r}, expected {want!r})"
            )
    return done


def _truncate_jsonl_to_step(path: pathlib.Path, max_step: int) -> list[dict]:
    """Keep only JSONL lines with `int(row['step']) <= max_step` (atomic rewrite)
    so resuming after an interrupted step never duplicates `expert_tokens.jsonl`
    or `log.jsonl` lines."""
    if not path.is_file():
        return []
    kept_rows: list[dict] = []
    kept_lines: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        row = json.loads(raw)
        if int(row["step"]) <= int(max_step):
            kept_rows.append(row)
            kept_lines.append(json.dumps(row) + "\n")
    common.atomic_write_text(path, "".join(kept_lines))
    return kept_rows


def execute_training_run(
    m,
    *,
    pairs: list[tuple[int, int]],
    roles_meta: dict,
    windows: dict[str, list[dict]],
    run_dir: pathlib.Path,
    setup: dict,
    counted_from: int,
    train_cfg: dict,
    rep_cfg: dict | None = None,
    save_eval_deltas: bool = False,
    arch: str = "qwen4moe",
    model_dims: tuple[int, int, int] | None = None,
) -> dict:
    """Core training loop shared by production 35B runs and CPU ToyModel tests."""
    run_dir = pathlib.Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    setup = {**setup, "pairs_sha256": setup.get("pairs_sha256", pairs_sha256(pairs))}
    done_path = run_dir / "done.json"
    if done_path.is_file():
        return check_done_matches_setup(done_path, setup)

    save_path = run_dir / "save.pt"
    opt = torch.optim.AdamW(
        [p for p in m.parameters() if p.requires_grad],
        lr=float(setup["rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    rng = np.random.default_rng(int(setup["seed"]))
    n_steps = int(setup["steps"])
    stop_step = int(setup["stop"])
    n_dom_w = int(train_cfg["windows_domain"])
    n_kl_w = int(train_cfg["windows_kl"])

    dom_pool = windows["train_domain"]
    kl_pool = windows["train_kl"]
    dom_order = np.concatenate(
        [
            rng.permutation(len(dom_pool))
            for _ in range(1 + (n_steps * n_dom_w) // max(1, len(dom_pool)))
        ]
    ).tolist()
    kl_order = np.concatenate(
        [
            rng.permutation(len(kl_pool))
            for _ in range(1 + (n_steps * n_kl_w) // max(1, len(kl_pool)))
        ]
    ).tolist()

    routing_totals: dict[str, dict[str, float | int]] = {
        f"{l}_{e}": {
            "domain_tokens": 0,
            "domain_weight": 0.0,
            "domain_counted_tokens": 0,
            "domain_counted_weight": 0.0,
            "kl_tokens": 0,
            "kl_weight": 0.0,
            "kl_counted_tokens": 0,
            "kl_counted_weight": 0.0,
        }
        for l, e in sorted(pairs)
    }

    start_step = 0
    if save_path.is_file():
        ck = torch.load(save_path, map_location=m.dev, weights_only=True)
        if ck["setup"] != json.dumps(setup, sort_keys=True):
            raise SystemExit(f"{run_dir}: save.pt belongs to different run settings")
        want_keys = set(m.adapter().keys())
        got_keys = set(ck["adapter"].keys())
        if got_keys != want_keys:
            raise SystemExit(
                f"{run_dir}: save.pt adapter keys disagree with model ({len(got_keys)} vs {len(want_keys)})"
            )
        m.load_state_dict(ck["adapter"], strict=False)
        opt.load_state_dict(ck["optimizer"])
        routing_totals = ck["routing_totals"]
        start_step = int(ck["step"])
        _truncate_jsonl_to_step(run_dir / "log.jsonl", start_step)
        kept_tok = _truncate_jsonl_to_step(run_dir / "expert_tokens.jsonl", start_step)
        if [int(r["step"]) for r in kept_tok] != list(range(1, start_step + 1)):
            raise SystemExit(
                f"{run_dir}: expert_tokens.jsonl steps do not match 1..{start_step} on resume"
            )
    else:
        for stale_f in (run_dir / "log.jsonl", run_dir / "expert_tokens.jsonl"):
            if stale_f.is_file():
                stale_f.unlink()

    rep_prompts = (
        held_out_eval_prompts(
            windows["held_out_domain"],
            roles_meta,
            n_prompts=int(rep_cfg["eval_prompts"]),
            prompt_tokens=int(rep_cfg["prompt_tokens"]),
        )
        if rep_cfg
        else []
    )

    log_f = open(run_dir / "log.jsonl", "a", encoding="utf-8")
    tok_f = open(run_dir / "expert_tokens.jsonl", "a", encoding="utf-8")

    def write_log(entry: dict):
        log_f.write(json.dumps(entry) + "\n")
        log_f.flush()

    if start_step == 0:
        ev0 = {
            "step": 0,
            "held_out_served": evaluate_held_out(
                m,
                windows["held_out_domain"],
                windows["held_out_other"],
                counted_from=counted_from,
                batch_size=int(train_cfg["eval_batch"]),
                served=True,
            ),
            "held_out": evaluate_held_out(
                m,
                windows["held_out_domain"],
                windows["held_out_other"],
                counted_from=counted_from,
                batch_size=int(train_cfg["eval_batch"]),
                served=False,
            ),
        }
        if rep_prompts and rep_cfg:
            ev0["repetition_served"] = eval_repetition_on_prompts(
                m,
                rep_prompts,
                new_tokens=int(rep_cfg["new_tokens"]),
                sample_temp=float(rep_cfg["sample_temperature"]),
                sample_seed=int(rep_cfg["sample_seed"]),
                sample_top_k=int(rep_cfg.get("sample_top_k", 20)),
                ngram=int(rep_cfg["ngram"]),
                served=True,
            )
            ev0["repetition"] = eval_repetition_on_prompts(
                m,
                rep_prompts,
                new_tokens=int(rep_cfg["new_tokens"]),
                sample_temp=float(rep_cfg["sample_temperature"]),
                sample_seed=int(rep_cfg["sample_seed"]),
                sample_top_k=int(rep_cfg.get("sample_top_k", 20)),
                ngram=int(rep_cfg["ngram"]),
                served=False,
            )
        write_log(ev0)

    t0 = time.time()
    recent: list[tuple[float, float, float]] = []
    warmup = int(train_cfg["warmup"])
    kl_val = float(setup["kl"])
    for k in range(start_step, stop_step):
        sched = min(1.0, (k + 1) / max(1, warmup)) * 0.5 * (
            1.0
            + math.cos(
                math.pi * max(0, k - warmup) / max(1, n_steps - warmup)
            )
        )
        for pg in opt.param_groups:
            pg["lr"] = float(setup["rate"]) * sched

        dom_batch = [
            dom_pool[i] for i in dom_order[k * n_dom_w : (k + 1) * n_dom_w]
        ]
        kl_batch = (
            [kl_pool[i] for i in kl_order[k * n_kl_w : (k + 1) * n_kl_w]]
            if kl_val > 0.0
            else []
        )
        loss_v, kl_v, gnorm, step_rt = train_step(
            m,
            opt,
            dom_batch,
            kl_batch,
            kl_weight=kl_val,
            clip=float(train_cfg["clip"]),
            counted_from=counted_from,
        )
        recent.append((loss_v, kl_v, gnorm))
        for key, vals in step_rt.items():
            dst = routing_totals[key]
            for fk, fv in vals.items():
                dst[fk] = dst[fk] + fv
        tok_f.write(
            json.dumps(
                {
                    "step": k + 1,
                    "domain_routed_tokens": sum(
                        v["domain_tokens"] for v in step_rt.values()
                    ),
                    "domain_counted_routed_tokens": sum(
                        v["domain_counted_tokens"] for v in step_rt.values()
                    ),
                    "domain_routed_weight": round(
                        sum(v["domain_weight"] for v in step_rt.values()), 6
                    ),
                    "kl_routed_tokens": sum(v["kl_tokens"] for v in step_rt.values()),
                    "experts": step_rt,
                }
            )
            + "\n"
        )
        tok_f.flush()

        is_last = (k + 1) == stop_step
        if (k + 1) % int(train_cfg["log_every"]) == 0 or is_last or k == start_step:
            arr = np.mean(recent, axis=0)
            sz = np.array([x[3] for x in m.sizes()], dtype=np.float64)
            write_log(
                {
                    "step": k + 1,
                    "loss": float(arr[0]),
                    "kl": float(arr[1]),
                    "gradient": float(arr[2]),
                    "size_median": float(np.median(sz)) if len(sz) else 0.0,
                    "size_largest": float(sz.max()) if len(sz) else 0.0,
                    "seconds": round(time.time() - t0, 1),
                    "peak_gb": round(peak_gb(m.dev), 2),
                }
            )
            recent = []

        if (k + 1) % int(train_cfg["eval_every"]) == 0 or is_last:
            ev = {
                "step": k + 1,
                "held_out": evaluate_held_out(
                    m,
                    windows["held_out_domain"],
                    windows["held_out_other"],
                    counted_from=counted_from,
                    batch_size=int(train_cfg["eval_batch"]),
                    served=False,
                ),
            }
            if rep_prompts and rep_cfg:
                ev["repetition"] = eval_repetition_on_prompts(
                    m,
                    rep_prompts,
                    new_tokens=int(rep_cfg["new_tokens"]),
                    sample_temp=float(rep_cfg["sample_temperature"]),
                    sample_seed=int(rep_cfg["sample_seed"]),
                    sample_top_k=int(rep_cfg.get("sample_top_k", 20)),
                    ngram=int(rep_cfg["ngram"]),
                    served=False,
                )
            if save_eval_deltas:
                ed_dir = run_dir / "eval_deltas"
                ed_dir.mkdir(parents=True, exist_ok=True)
                common.atomic_savez(
                    ed_dir / f"step_{k + 1}.npz",
                    **lora_gguf.delta_from_adapter_state(m.adapter(), pairs),
                )
            write_log(ev)

        if (k + 1) % int(train_cfg["save_every"]) == 0 or is_last:
            tmp = save_path.with_suffix(".tmp")
            torch.save(
                {
                    "setup": json.dumps(setup, sort_keys=True),
                    "step": k + 1,
                    "adapter": m.adapter(),
                    "optimizer": opt.state_dict(),
                    "routing_totals": routing_totals,
                },
                tmp,
            )
            tmp.replace(save_path)

    log_f.close()
    tok_f.close()
    ad = m.adapter()
    torch.save(ad, run_dir / "adapter.pt")
    if save_path.is_file():
        save_path.unlink()
    delta_z = lora_gguf.delta_from_adapter_state(ad, pairs)
    common.atomic_savez(run_dir / "delta.npz", compressed=False, **delta_z)
    if model_dims is not None:
        lora_gguf.write(
            delta_z, run_dir / "lora.gguf", arch, *model_dims, dtype="f32"
        )
    summary = {
        **setup,
        "routing_summary": summarize_routing_totals(routing_totals),
        "sizes": m.sizes(),
        "torch": torch.__version__,
    }
    common.atomic_write_text(done_path, json.dumps(summary, indent=1))
    return summary


# ---------- search rules (MAP only, held-out groups only) ----------


def parse_held_out_curve(run_dir: pathlib.Path) -> dict[int, dict[str, list[float]]]:
    rows = [
        json.loads(line)
        for line in (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {int(r["step"]): r["held_out"] for r in rows if "held_out" in r}


def pile_delta(curve: dict[int, dict[str, list[float]]], step: int, pile: str) -> float:
    return float(np.mean(np.subtract(curve[step][pile], curve[0][pile])))


def max_other_harm(curve: dict[int, dict[str, list[float]]], step: int) -> float:
    other_piles = [p for p in curve[step] if p != "domain"]
    return max(pile_delta(curve, step, p) for p in other_piles)


def choose_hyperparameters(
    run_fn,
    *,
    rates: list[float],
    steps: int,
    kl_weights: list[float],
    harm_limit: float,
) -> dict:
    """Finite hyperparameter search on MAP seed 0 held-out groups (<= 7 runs)."""
    best: tuple[float, float, int] | None = None
    rate_curves: dict[float, dict[int, dict[str, list[float]]]] = {}

    for idx, rate in enumerate(rates):
        if idx >= 2 and (
            best is None or best[0] >= 0.0 or best[1] != rates[idx - 1]
        ):
            break
        status, curve = run_fn(rate, steps, 0.0)
        if status != "OK" or curve is None:
            continue
        rate_curves[rate] = curve
        for st in sorted(curve):
            if st > 0:
                d_dom = pile_delta(curve, st, "domain")
                if best is None or d_dom < best[0]:
                    best = (d_dom, rate, st)

    if best is None or best[0] >= 0.0:
        return {
            "ok": False,
            "stopped": "no rate improved held-out domain loss",
        }

    chosen_rate, chosen_stop, chosen_dom_delta = best[1], best[2], best[0]
    chosen_kl: float | None = None
    kl_enough = False
    kl_harms: dict[str, float] = {}

    for kw in kl_weights:
        if kw == 0.0 and chosen_rate in rate_curves and chosen_stop in rate_curves[chosen_rate]:
            curve = rate_curves[chosen_rate]
            status = "OK"
        else:
            status, curve = run_fn(chosen_rate, chosen_stop, kw)
        if status != "OK" or curve is None or chosen_stop not in curve:
            continue
        h_val = max_other_harm(curve, chosen_stop)
        kl_harms[f"{kw:g}"] = h_val
        if h_val <= harm_limit:
            chosen_kl = kw
            kl_enough = True
            break

    if not kl_enough:
        return {
            "ok": False,
            "stopped": "no KL weight kept held-out harm within limit",
            "arm": "MAP",
            "rate": chosen_rate,
            "steps": steps,
            "stop": chosen_stop,
            "domain_held_out_delta": chosen_dom_delta,
            "kl": None,
            "kl_enough": False,
            "kl_max_other_harm": kl_harms,
        }

    return {
        "ok": True,
        "arm": "MAP",
        "rate": chosen_rate,
        "steps": steps,
        "stop": chosen_stop,
        "domain_held_out_delta": chosen_dom_delta,
        "kl": chosen_kl,
        "kl_enough": True,
        "kl_max_other_harm": kl_harms,
    }


def compare_step0_losses(
    torch_served_losses: list[float],
    tundra_served_losses: list[float],
    torch_start_losses: list[float] | None = None,
    *,
    mean_limit: float = 0.01,
    window_limit: float = 0.033,
) -> dict:
    if not torch_served_losses or len(torch_served_losses) != len(tundra_served_losses):
        raise ValueError("torch and tundra window loss lists must be non-empty and equal length")
    diffs = [float(a) - float(b) for a, b in zip(torch_served_losses, tundra_served_losses)]
    abs_d = [abs(d) for d in diffs]
    mean_d = float(np.mean(diffs))
    max_abs = float(max(abs_d))
    ok = bool(abs(mean_d) <= float(mean_limit) and max_abs <= float(window_limit))
    out = {
        "ok": ok,
        "n_windows": len(diffs),
        "mean_limit": float(mean_limit),
        "window_limit": float(window_limit),
        "torch_served_losses": [round(float(x), 6) for x in torch_served_losses],
        "tundra_served_losses": [round(float(x), 6) for x in tundra_served_losses],
        "served_diffs": [round(d, 6) for d in diffs],
        "mean_diff": round(mean_d, 6),
        "max_abs_diff": round(max_abs, 6),
    }
    if torch_start_losses is not None:
        out["torch_start_losses"] = [round(float(x), 6) for x in torch_start_losses]
    return out


def require_passing_c0(c0_path: pathlib.Path) -> dict:
    if not c0_path.is_file():
        raise SystemExit(f"missing C0 report {c0_path}; run `trainer.py c0` first")
    c0_data = json.loads(c0_path.read_text(encoding="utf-8"))
    par = c0_data.get("step0_parity")
    if not c0_data.get("ok") or c0_data.get("chosen_share") is None or not (par and par.get("ok")):
        raise SystemExit(
            f"C0 did not pass (ok={c0_data.get('ok')}, step0_parity={par}); search will not start"
        )
    return c0_data


def c0_time_estimates(step_seconds: float, steps: int = 300) -> dict[str, float]:
    one_h = float(steps) * float(step_seconds) / 3600.0
    return {
        "step_seconds": round(float(step_seconds), 2),
        "one_run_hours": round(one_h, 2),
        "search_max_7_runs_hours": round(7.0 * one_h, 2),
        "suite_12_main_runs_hours": round(12.0 * one_h, 2),
        "map_nokl_1_run_hours": round(one_h, 2),
    }


# ---------- CLI commands ----------


def run_c0_shares(
    shares: list[float],
    full_map: list[tuple[int, int]],
    pack_domain_weight: np.ndarray | None,
    measure_share_fn,
    *,
    limit_gb: float,
    oom_exc_type: type[BaseException] = torch.cuda.OutOfMemoryError,
) -> tuple[float | None, list[dict]]:
    """Try `shares` in descending order, always freeing `(m, opt)` in `finally`
    before constructing the next share so a failed 35B trunk never leaks across
    attempts."""
    attempts: list[dict] = []
    chosen_share: float | None = None
    for s_raw in shares:
        share = float(s_raw)
        if share < 1.0 and pack_domain_weight is None:
            raise SystemExit(
                "C0 share < 1.0 requires --c1 with pack_records so MAP is subsetted "
                "by this pack's discovery routing (not Balanced v3)"
            )
        sub_pairs = arms_mod.apply_c0_share(full_map, share, pack_domain_weight)
        m = None
        opt = None
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            m, opt, dt, mem, finite = measure_share_fn(sub_pairs)
            fits = bool(mem <= limit_gb and finite)
            attempts.append(
                {
                    "share": share,
                    "experts": len(sub_pairs),
                    "seconds": round(float(dt), 2),
                    "peak_gb": round(float(mem), 2),
                    "fits": fits,
                }
            )
            if fits:
                chosen_share = share
                break
        except oom_exc_type:
            attempts.append(
                {
                    "share": share,
                    "experts": len(sub_pairs),
                    "oom": True,
                    "fits": False,
                }
            )
        finally:
            del m, opt
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return chosen_share, attempts


def cmd_c0(a) -> int:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    S = common.S
    L = common.local(
        (
            "dataset_dir",
            "out_dir",
            "runs_dir",
            "tundra_exe",
            "pack_dir",
            "trunk_gguf",
            "ple_gguf",
            "expert_profile",
            "original_experts_dir",
        )
    )
    _, windows = load_training_roles(L["out_dir"])
    ds = L["dataset_dir"]
    c1_path = a.c1 or (L["runs_dir"] / "c1" / "c1.json")
    c1_data = (
        json.loads(c1_path.read_text(encoding="utf-8"))
        if c1_path.is_file()
        else None
    )
    if a.c1 and c1_data is None:
        raise SystemExit(f"missing --c1 file: {a.c1}")

    if c1_data and "pack_records" in c1_data:
        w_meta = c1_data["window_meta"]
        p_stats = arms_mod.discovery_routing_stats(
            pathlib.Path(c1_data["pack_records"]),
            [r["domain"] for r in w_meta],
            [r["split"] for r in w_meta],
            domain=S["domain"],
            contrast_domains=S["contrast_domains"],
        )
        pack_dom_w: np.ndarray | None = p_stats["domain_weight"]
        sel_data = (
            c1_data["selection"]
            if c1_data.get("fallback")
            else json.loads((ds / "selection.json").read_text(encoding="utf-8"))
        )
    else:
        pack_dom_w = None
        sel_data = json.loads((ds / "selection.json").read_text(encoding="utf-8"))

    by_dom, _ = arms_mod.load_selection_sets(sel_data, S["domains"])
    full_map = by_dom[S["domain"]]
    limit_gb = float(S["c0"]["max_memory_gb"])

    n_parity = int(S["c0"].get("parity_windows", 3))
    check_wins = [
        {
            **w,
            "window": int(w.get("window", w.get("index", 0))),
            "ids_sha256": w.get("ids_sha256")
            or common.sha_bytes(json.dumps(w["ids"]).encode("utf-8")),
        }
        for w in windows["held_out_domain"][:n_parity]
    ]
    if not check_wins:
        raise SystemExit("C0 requires at least 1 held_out_domain window for step-0 parity")
    step0_torch: dict[str, list[float]] = {}

    def _measure(sub_pairs: list[tuple[int, int]]):
        mdl = model_mod.Model(
            "cuda",
            trunk_gguf=L["trunk_gguf"],
            ple_gguf=L["ple_gguf"],
            orig_dir=L["original_experts_dir"],
            train=sub_pairs,
            rank=int(S["rank"]),
            seed=0,
        )
        if "served" not in step0_torch:
            c_ids = torch.tensor([w["ids"][:-1] for w in check_wins], dtype=torch.long)
            cf = int(S["counted_from"])
            with mdl.served():
                lp_s = loss_of(mdl, mdl.states(c_ids[:, :-1]), c_ids, cf)
                step0_torch["served"] = (-lp_s.mean(dim=1)).double().tolist()
            with torch.no_grad():
                lp_0 = loss_of(mdl, mdl.states(c_ids[:, :-1]), c_ids, cf)
                step0_torch["start"] = (-lp_0.mean(dim=1)).double().tolist()
        optimizer = torch.optim.AdamW(
            [p for p in mdl.parameters() if p.requires_grad], lr=0.0
        )
        dt = 0.0
        mem = 0.0
        loss_v = kl_v = gnorm = 0.0
        for k in range(2):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            loss_v, kl_v, gnorm, _ = train_step(
                mdl,
                optimizer,
                [windows["train_domain"][k]],
                [windows["train_kl"][k]],
                kl_weight=1.0,
                clip=float(S["train"]["clip"]),
                counted_from=int(S["counted_from"]),
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = time.time() - t0
            mem = peak_gb("cuda")
        return mdl, optimizer, dt, mem, math.isfinite(loss_v + kl_v + gnorm)

    chosen_share, attempts = run_c0_shares(
        [float(x) for x in S["c0"]["shares"]],
        full_map,
        pack_dom_w,
        _measure,
        limit_gb=limit_gb,
    )

    step0_parity = None
    if "served" in step0_torch:
        import evaluate as eval_mod

        c0_dir = L["runs_dir"] / "c0_parity"
        c0_dir.mkdir(parents=True, exist_ok=True)
        cfg = common.base_engine_cfg(L)
        M = S["model"]
        T = int(S["window"]) - 2
        st_path = c0_dir / "states.bin"
        if st_path.is_file():
            st_path.unlink()
        common.run_serve_session(
            common.engine_args_scoring(cfg, max_tokens=S["window"]),
            [("GEN 1", w["ids"][:-1]) for w in check_wins],
            cwd=cfg.get("cwd"),
            strata_env={**common.SCORING_ENV, "STRATA_PREFILL_DUMP_R_ALL": str(st_path)},
            stderr_path=c0_dir / "stderr.txt",
        )
        want_b = len(check_wins) * T * M["streams"] * M["hidden"] * 2
        if st_path.stat().st_size != want_b:
            raise SystemExit(f"C0 Tundra states.bin size {st_path.stat().st_size} != {want_b}")
        head = eval_mod.Head(
            L["trunk_gguf"],
            dev="cuda" if torch.cuda.is_available() else "cpu",
            streams=M["streams"],
            hidden=M["hidden"],
        )
        sc = eval_mod.score_states_file(
            head, st_path, check_wins, [1.0], counted_from=int(S["counted_from"])
        )
        tundra_srv = (-sc["lp"].astype(np.float64).mean(axis=1)).tolist()
        if st_path.is_file():
            st_path.unlink()
        step0_parity = compare_step0_losses(
            step0_torch["served"],
            tundra_srv,
            step0_torch.get("start"),
            mean_limit=float(S["c0"]["parity_mean_limit"]),
            window_limit=float(S["c0"]["parity_window_limit"]),
        )

    parity_ok = bool(step0_parity is not None and step0_parity["ok"])
    c0_ok = bool(chosen_share is not None and parity_ok)
    out_path = a.out or (L["runs_dir"] / "c0.json")
    fit_att = next((x for x in attempts if x.get("fits")), None)
    rep = {
        "ok": c0_ok,
        "max_memory_gb": limit_gb,
        "chosen_share": chosen_share,
        "attempts": attempts,
        "estimated_hours": (
            c0_time_estimates(float(fit_att["seconds"]), int(S["search"]["steps"]))
            if fit_att is not None
            else None
        ),
        "step0_parity": step0_parity,
    }
    common.atomic_write_text(out_path, json.dumps(rep, indent=1))
    print(f"C0: ok={c0_ok} chosen_share={chosen_share} parity_ok={parity_ok} -> {out_path}")
    return 0 if c0_ok else 1


def cmd_run(a) -> int:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    S = common.S
    L = common.local(
        (
            "out_dir",
            "runs_dir",
            "trunk_gguf",
            "ple_gguf",
            "original_experts_dir",
        )
    )
    arms_path = a.arms or (L["runs_dir"] / "arms.json")
    arms_data = json.loads(arms_path.read_text(encoding="utf-8"))
    pairs = arm_pairs_from_json(arms_data, a.arm, a.seed)
    roles_meta, windows = load_training_roles(L["out_dir"])
    stop = a.stop if a.stop is not None else a.steps
    name = a.name or f"{a.arm}_s{a.seed}"
    run_dir = L["runs_dir"] / "train" / name

    setup = {
        "arm": a.arm,
        "seed": int(a.seed),
        "rate": float(a.rate),
        "steps": int(a.steps),
        "stop": int(stop),
        "kl": 0.0 if a.arm == "MAP_nokl" else float(a.kl),
        "rank": int(S["rank"]),
        "n_experts": len(pairs),
    }
    dev = "cpu" if a.cpu else "cuda"
    m = model_mod.Model(
        dev,
        trunk_gguf=L["trunk_gguf"],
        ple_gguf=L["ple_gguf"],
        orig_dir=L["original_experts_dir"],
        train=pairs,
        rank=int(S["rank"]),
        seed=int(a.seed),
        layers=a.layers,
    )
    M = S["model"]
    is_search_run = str(name).startswith("search_")
    execute_training_run(
        m,
        pairs=pairs,
        roles_meta=roles_meta,
        windows=windows,
        run_dir=run_dir,
        setup=setup,
        counted_from=int(S["counted_from"]),
        train_cfg=S["train"],
        rep_cfg=S["repetition"] if a.in_loop_rep else None,
        save_eval_deltas=not is_search_run and not a.no_eval_deltas,
        arch=M["architecture"],
        model_dims=(M["experts"], M["hidden"], M["expert_hidden"]),
    )
    print(f"finished {name} -> {run_dir / 'done.json'}")
    return 0


def cmd_search(a) -> int:
    S = common.S
    L = common.local(("runs_dir",))
    require_passing_c0(a.c0 or (L["runs_dir"] / "c0.json"))
    py = str(L.get("python_train", pathlib.Path(sys.executable)))
    arms_path = a.arms or (L["runs_dir"] / "arms.json")
    C = S["search"]
    train_root = L["runs_dir"] / "train"
    train_root.mkdir(parents=True, exist_ok=True)

    map_pairs_s0 = arm_pairs_from_json(
        json.loads(arms_path.read_text(encoding="utf-8")), "MAP", 0
    )

    def invoke(rate: float, stop: int, kl: float):
        name = f"search_MAP_r{rate:g}_n{C['steps']}_s{stop}_k{kl:g}"
        rdir = train_root / name
        exp_setup = {
            "arm": "MAP",
            "seed": 0,
            "rate": float(rate),
            "steps": int(C["steps"]),
            "stop": int(stop),
            "kl": float(kl),
            "rank": int(S["rank"]),
            "n_experts": len(map_pairs_s0),
            "pairs_sha256": pairs_sha256(map_pairs_s0),
        }
        if (rdir / "done.json").is_file():
            check_done_matches_setup(rdir / "done.json", exp_setup)
            return "OK", parse_held_out_curve(rdir)
        for _ in range(2):
            if (rdir / "done.json").is_file():
                return "OK", parse_held_out_curve(rdir)
            cmd = [
                py,
                "-u",
                "-X",
                "utf8",
                str(HERE / "trainer.py"),
                "run",
                "--arm",
                "MAP",
                "--seed",
                "0",
                "--rate",
                str(rate),
                "--steps",
                str(C["steps"]),
                "--stop",
                str(stop),
                "--kl",
                str(kl),
                "--name",
                name,
                "--arms",
                str(arms_path),
            ]
            rc = subprocess.run(cmd, check=False).returncode
            if rc == NOT_FINITE_EXIT:
                return "NOT_FINITE", None
        if (rdir / "done.json").is_file():
            return "OK", parse_held_out_curve(rdir)
        raise SystemExit(f"search run {name} failed twice")

    chosen = choose_hyperparameters(
        invoke,
        rates=[float(x) for x in C["rates"]],
        steps=int(C["steps"]),
        kl_weights=[float(x) for x in C["kl_weights"]],
        harm_limit=float(C["harm_limit"]),
    )
    out_path = a.out or (L["runs_dir"] / "search.json")
    common.atomic_write_text(out_path, json.dumps(chosen, indent=1))
    print(f"search result -> {out_path}: {json.dumps(chosen)}")
    return 0 if chosen.get("ok") else 1


def cmd_suite(a) -> int:
    S = common.S
    L = common.local(("runs_dir",))
    py = str(L.get("python_train", pathlib.Path(sys.executable)))
    arms_path = a.arms or (L["runs_dir"] / "arms.json")
    arms_data = json.loads(arms_path.read_text(encoding="utf-8"))
    search_path = a.search or (L["runs_dir"] / "search.json")
    chosen = json.loads(search_path.read_text(encoding="utf-8"))
    if not chosen.get("ok") or not chosen.get("kl_enough"):
        raise SystemExit(
            f"search.json does not have a passing rate + KL choice: {chosen}"
        )

    rate, steps, stop, kl = (
        chosen["rate"],
        chosen["steps"],
        chosen["stop"],
        chosen["kl"],
    )
    jobs = [
        (arm, seed, kl, f"{arm}_s{seed}")
        for arm in ("MAP", "BUSY", "RANDOM", "ABLATION")
        for seed in S["seeds"]
    ] + [("MAP_nokl", 0, 0.0, "MAP_nokl_s0")]

    for arm, seed, kw, name in jobs:
        rdir = L["runs_dir"] / "train" / name
        pairs = arm_pairs_from_json(arms_data, arm, int(seed))
        exp_setup = {
            "arm": arm,
            "seed": int(seed),
            "rate": float(rate),
            "steps": int(steps),
            "stop": int(stop),
            "kl": 0.0 if arm == "MAP_nokl" else float(kw),
            "rank": int(S["rank"]),
            "n_experts": len(pairs),
            "pairs_sha256": pairs_sha256(pairs),
        }
        if (rdir / "done.json").is_file():
            check_done_matches_setup(rdir / "done.json", exp_setup)
            print(f"{name}: already done", flush=True)
            continue
        cmd = [
            py,
            "-u",
            "-X",
            "utf8",
            str(HERE / "trainer.py"),
            "run",
            "--arm",
            arm,
            "--seed",
            str(seed),
            "--rate",
            str(rate),
            "--steps",
            str(steps),
            "--stop",
            str(stop),
            "--kl",
            str(kw),
            "--name",
            name,
            "--arms",
            str(arms_path),
        ]
        rc = subprocess.run(cmd, check=False).returncode
        if rc != 0:
            raise SystemExit(f"suite run {name} exited with {rc}")
    return 0


def main(argv: list[str]) -> int:
    common.limit_cpu()
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)

    p_c0 = sp.add_parser("c0")
    p_c0.add_argument("--c1", type=pathlib.Path, default=None)
    p_c0.add_argument("--out", type=pathlib.Path, default=None)

    p_run = sp.add_parser("run")
    p_run.add_argument("--arm", required=True)
    p_run.add_argument("--seed", type=int, required=True)
    p_run.add_argument("--rate", type=float, required=True)
    p_run.add_argument("--steps", type=int, required=True)
    p_run.add_argument("--stop", type=int, default=None)
    p_run.add_argument("--kl", type=float, required=True)
    p_run.add_argument("--name", default=None)
    p_run.add_argument("--arms", type=pathlib.Path, default=None)
    p_run.add_argument("--cpu", action="store_true")
    p_run.add_argument("--layers", type=int, default=None)
    p_run.add_argument("--in-loop-rep", action="store_true")
    p_run.add_argument("--no-eval-deltas", action="store_true")

    p_search = sp.add_parser("search")
    p_search.add_argument("--arms", type=pathlib.Path, default=None)
    p_search.add_argument("--c0", type=pathlib.Path, default=None)
    p_search.add_argument("--out", type=pathlib.Path, default=None)

    p_suite = sp.add_parser("suite")
    p_suite.add_argument("--arms", type=pathlib.Path, default=None)
    p_suite.add_argument("--search", type=pathlib.Path, default=None)

    a = ap.parse_args(argv)
    if a.cmd == "c0":
        return cmd_c0(a)
    if a.cmd == "run":
        return cmd_run(a)
    if a.cmd == "search":
        return cmd_search(a)
    return cmd_suite(a)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
