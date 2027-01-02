"""Measurement scorers for protocol B (train/PREREG.md, "Measured"):

  1-2. Loss and harm elsewhere: the 16 validation and 16 test groups of all
       four domains (128 windows per split, scored on positions 256..1021 via
       Tundra's `STRATA_PREFILL_DUMP_R_ALL` and `Head` across the temperature
       grid). Validation runs first; opening `test` requires `--open-test`
       and completed validation scores for all arms and seeds.
  3.   Repetition: share of 4-grams already seen in the same 128-token
       continuation, greedy (`GEN 128`) and sampled (`GEN 128 temperature=0.7 seed=0`),
       from the first 256 tokens of the 16 domain test articles and the first
       4 test articles (key order) of each other domain (28 prompts in all).
  4.   Domain questions (MMLU): `cais/mmlu` at `c30699e8`, `clinical_knowledge`
       (265) and `college_medicine` (173), all 438 test questions, zero-shot
       fixed prompt ending in `Answer:`, checking for every question and
       every letter `A..D` (`357, 417, 351, 414`) that `encode(prompt + ' ' + L)`
       equals `encode(prompt) + [id(' ' + L)]`, scored in one pass per question
       from Tundra's `STRATA_DUMP_FIRST_LOGITS`.

    python evaluate.py loss --split validation|test [--open-test] [--model NAME]
    python evaluate.py repetition --open-test [--model NAME]
    python evaluate.py mmlu-fetch
    python evaluate.py mmlu [--model NAME]
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import urllib.request

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import trainer  # noqa: E402

MAIN_ARMS = ("MAP", "BUSY", "RANDOM", "ABLATION")


def expected_models(seeds: list[int], include_nokl: bool = True) -> list[str]:
    names = ["served"] + [f"{a}_s{s}" for a in MAIN_ARMS for s in seeds]
    if include_nokl:
        names.append("MAP_nokl_s0")
    return names


def require_test_gate(eval_root: pathlib.Path, seeds: list[int], open_test: bool) -> None:
    """Single-read guard: refuse to open test splits unless `--open-test` is
    passed and all required validation runs (`served` + 4 arms x 3 seeds) exist."""
    if not open_test:
        raise SystemExit("refusing to read test split without --open-test")
    required = ["served"] + [f"{a}_s{s}" for a in MAIN_ARMS for s in seeds]
    missing = [
        m
        for m in required
        if not (eval_root / "validation" / m / "score.npz").is_file()
    ]
    if missing:
        raise SystemExit(
            f"refusing to open test split before validation is complete; missing {missing}"
        )


class Head:
    """Final GatedResidual output mixer and LM head from `trunk_gguf`
    (matching Tundra's `gr_read` and `g3b/score.py`)."""

    def __init__(
        self,
        trunk_gguf: pathlib.Path | None,
        dev: str | torch.device = "cpu",
        *,
        tensors: dict[str, np.ndarray] | None = None,
        streams: int = 4,
        hidden: int = 2048,
    ):
        self.dev = dev
        self.streams = int(streams)
        self.hidden = int(hidden)
        if tensors is None:
            from gguf import GGUFReader
            from gguf.quants import dequantize

            if trunk_gguf is None:
                raise ValueError("either trunk_gguf or tensors must be given")
            found = {
                x.name: x
                for x in GGUFReader(str(trunk_gguf)).tensors
                if x.name.startswith("output")
            }
            get = lambda k: np.array(
                dequantize(found[k].data, found[k].tensor_type), dtype=np.float32
            )
            tensors = {
                "norm": get("output_hc_norm.weight"),
                "down": get("output_hc_down.weight"),
                "up": get("output_hc_up.weight"),
                "out": get("output.weight"),
            }
        self.norm = torch.from_numpy(np.asarray(tensors["norm"], np.float32)).to(dev)
        self.down = torch.from_numpy(np.asarray(tensors["down"], np.float32)).to(dev)
        self.up = torch.from_numpy(np.asarray(tensors["up"], np.float32)).to(dev)
        self.out = torch.from_numpy(np.asarray(tensors["out"], np.float32)).to(dev)
        hc_n = self.streams * self.hidden
        if (
            self.down.shape[1] != hc_n
            or self.up.shape != self.down.shape[::-1]
            or self.out.shape[1] != self.hidden
            or self.norm.shape != (hc_n,)
        ):
            raise ValueError("output mixer / head shapes disagree with model config")

    def logits(self, r16: np.ndarray) -> torch.Tensor:
        """`r16` (positions, streams * hidden) uint16 BF16 bits -> float32 logits."""
        f32 = (np.asarray(r16, dtype=np.uint16).astype(np.uint32) << 16).view(
            np.float32
        )
        r = torch.from_numpy(f32).to(self.dev).view(-1, self.streams, self.hidden)
        rms = torch.rsqrt((r * r).mean(dim=2, keepdim=True) + 1e-6)
        x = (r * self.norm.view(self.streams, self.hidden) * rms).view(
            -1, self.streams * self.hidden
        )
        lo = torch.nn.functional.silu((x @ self.down.T) / self.streams)
        mixed = (
            (x * torch.sigmoid(lo @ self.up.T))
            .view(-1, self.streams, self.hidden)
            .mean(dim=1)
        )
        z = mixed @ self.out.T
        if not torch.isfinite(z).all():
            raise RuntimeError("non-finite logits in Head")
        return z

    def __call__(self, r16: np.ndarray) -> torch.Tensor:
        return torch.log_softmax(self.logits(r16), dim=1)


def score_states_file(
    head: Head,
    states_path: pathlib.Path,
    windows: list[dict],
    temperatures: list[float],
    *,
    counted_from: int,
) -> dict[str, np.ndarray]:
    """Score `states.bin` across `temperatures` on positions `counted_from .. T - 1`."""
    T = len(windows[0]["ids"]) - 2
    n_pos = T - counted_from
    if n_pos <= 0:
        raise ValueError(f"window prefill T={T} <= counted_from={counted_from}")
    mm = np.memmap(
        states_path,
        dtype=np.uint16,
        mode="r",
        shape=(len(windows), T, head.streams * head.hidden),
    )
    lp = np.zeros((len(windows), n_pos), dtype=np.float32)
    lpt = np.zeros((len(temperatures), len(windows), n_pos), dtype=np.float32)
    with torch.inference_mode():
        for i, w in enumerate(windows):
            targets = torch.tensor(
                w["ids"][counted_from + 1 : T + 1],
                device=head.dev,
                dtype=torch.long,
            )[:, None]
            z = head.logits(mm[i, counted_from:])
            logp1 = torch.log_softmax(z, dim=1)
            lp[i] = logp1.gather(1, targets)[:, 0].cpu().numpy()
            for ti, temp in enumerate(temperatures):
                zt = z / float(temp)
                lp_t = zt.gather(1, targets)[:, 0] - torch.logsumexp(zt, dim=1)
                lpt[ti, i] = lp_t.cpu().numpy()
    return {
        "lp": lp,
        "lpt": lpt,
        "temps": np.asarray(temperatures, dtype=np.float64),
        "domains": np.asarray([w["domain"] for w in windows]),
        "groups": np.asarray([w["group"] for w in windows]),
        "page_ids": np.asarray([int(w["page_id"]) for w in windows], dtype=np.int64),
        "window_indices": np.asarray(
            [int(w["window"]) for w in windows], dtype=np.int64
        ),
        "ids_sha256": np.asarray([w["ids_sha256"] for w in windows]),
    }


# ---------- MMLU formatting, BPE boundary check & 1-pass scoring ----------


def format_mmlu_prompt(question: str, choices: list[str] | tuple[str, ...]) -> str:
    """Fixed zero-shot MMLU prompt (train/PREREG.md:157-159)."""
    if len(choices) != 4:
        raise ValueError(f"expected 4 MMLU choices, got {len(choices)}")
    return (
        f"{question}\n"
        f"A. {choices[0]}\n"
        f"B. {choices[1]}\n"
        f"C. {choices[2]}\n"
        f"D. {choices[3]}\n"
        "Answer:"
    )


def verify_mmlu_bpe_boundary(
    encode_fn,
    questions: list[dict],
    letter_ids: dict[str, int],
) -> list[list[int]]:
    """Verify for every letter and every question that
    `encode(prompt + ' ' + L) == encode(prompt) + [letter_ids[L]]`,
    returning the verified prompt token ID lists. Raises ValueError on any breach."""
    if sorted(letter_ids) != ["A", "B", "C", "D"]:
        raise ValueError(f"expected letters A..D, got {sorted(letter_ids)}")
    for letter, lid in letter_ids.items():
        got_piece = list(encode_fn(" " + letter))
        if got_piece != [int(lid)]:
            raise ValueError(
                f"letter ' {letter}' tokenized to {got_piece}, expected [{lid}]"
            )
    prompt_ids_all: list[list[int]] = []
    for idx, q in enumerate(questions):
        prompt = format_mmlu_prompt(q["question"], q["choices"])
        p_ids = list(encode_fn(prompt))
        if not p_ids:
            raise ValueError(f"question {idx}: empty tokenized prompt")
        for letter, lid in letter_ids.items():
            combined = list(encode_fn(prompt + " " + letter))
            if combined != p_ids + [int(lid)]:
                raise ValueError(
                    f"question {idx} ({q.get('subset', '?')}): "
                    f"prompt + ' {letter}' alters prompt BPE tokenization"
                )
        prompt_ids_all.append(p_ids)
    return prompt_ids_all


def score_mmlu_logits_dir(
    first_prefix: pathlib.Path,
    questions: list[dict],
    letter_ids: dict[str, int],
    *,
    request_token_counts: list[int] | None = None,
    expected_token_counts: list[int] | None = None,
) -> dict:
    """Read `<first_prefix>.0 .. <first_prefix>.{N-1}` F32 full-vocab logit
    dumps, verify 1-to-1 alignment with `questions` (no missing or extra dump
    files, and matching prompt token counts when provided), and score all."""
    if request_token_counts is not None and expected_token_counts is not None:
        if request_token_counts != expected_token_counts:
            raise ValueError(
                "engine request prompt_tokens do not match verified MMLU prompts 1-to-1"
            )
    dump_files = sorted(first_prefix.parent.glob(f"{first_prefix.name}.*"))
    want_names = {f"{first_prefix.name}.{i}" for i in range(len(questions))}
    got_names = {f.name for f in dump_files}
    if got_names != want_names:
        extra = sorted(got_names - want_names)[:5]
        miss = sorted(want_names - got_names)[:5]
        raise ValueError(
            f"MMLU dump file set mismatch: missing={miss}, extra={extra}"
        )
    letters = ("A", "B", "C", "D")
    lids = [int(letter_ids[L]) for L in letters]
    vocab_bytes: int | None = None
    items: list[dict] = []
    by_subset: dict[str, list[int]] = {}

    for idx, q in enumerate(questions):
        fpath = pathlib.Path(f"{first_prefix}.{idx}")
        if not fpath.is_file():
            raise FileNotFoundError(f"missing first-logits dump {fpath}")
        sz = fpath.stat().st_size
        if sz == 0 or sz % 4 != 0:
            raise ValueError(f"{fpath}: invalid byte length {sz}")
        if vocab_bytes is None:
            vocab_bytes = sz
        elif sz != vocab_bytes:
            raise ValueError(f"{fpath}: size {sz} != {vocab_bytes}")
        z = np.fromfile(fpath, dtype=np.float32).astype(np.float64)
        if not np.isfinite(z).all():
            raise ValueError(f"{fpath}: contains non-finite logits")
        if max(lids) >= z.size:
            raise ValueError(f"{fpath}: vocab size {z.size} <= max letter id {max(lids)}")
        z_max = float(z.max())
        lse = z_max + math.log(float(np.exp(z - z_max).sum()))
        lps = {L: float(z[int(letter_ids[L])] - lse) for L in letters}
        pred = max(letters, key=lambda L: lps[L])
        gold = letters[int(q["answer"])] if isinstance(q["answer"], int) else str(q["answer"])
        correct = int(pred == gold)
        sub = str(q.get("subset", "all"))
        by_subset.setdefault(sub, []).append(correct)
        items.append(
            {
                "index": idx,
                "subset": sub,
                "gold": gold,
                "predicted": pred,
                "correct": correct,
                "log_probs": lps,
            }
        )

    total_correct = sum(r["correct"] for r in items)
    return {
        "n_questions": len(items),
        "n_correct": total_correct,
        "accuracy": (total_correct / len(items)) if items else 0.0,
        "by_subset": {
            s: {
                "n_questions": len(cs),
                "n_correct": sum(cs),
                "accuracy": sum(cs) / len(cs),
            }
            for s, cs in sorted(by_subset.items())
        },
        "items": items,
    }


def fetch_mmlu_subsets(mmlu_dir: pathlib.Path) -> pathlib.Path:
    """Download pinned test parquet files of `cais/mmlu` at `c30699e8` and
    cache `questions.jsonl`."""
    import pyarrow.parquet as pq

    cfg = common.S["mmlu"]
    repo, rev = cfg["repository"], cfg["revision"]
    mmlu_dir = pathlib.Path(mmlu_dir)
    mmlu_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    for sub, want_n in cfg["subsets"].items():
        pfile = mmlu_dir / f"{sub}_test_{rev}.parquet"
        if not pfile.is_file():
            url = (
                f"https://huggingface.co/datasets/{repo}/resolve/{rev}/"
                f"{sub}/test-00000-of-00001.parquet"
            )
            req = urllib.request.Request(
                url, headers={"User-Agent": "moe-domain-experts/protocol-b"}
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                pfile.write_bytes(resp.read())
        tbl = pq.read_table(pfile).to_pylist()
        if len(tbl) != int(want_n):
            raise SystemExit(
                f"MMLU {sub}: got {len(tbl)} test questions, expected {want_n}"
            )
        for row in tbl:
            ans = int(row["answer"])
            if not 0 <= ans < 4 or len(row["choices"]) != 4:
                raise SystemExit(f"MMLU {sub}: malformed row {row}")
            all_rows.append(
                {
                    "subset": sub,
                    "question": str(row["question"]),
                    "choices": [str(c) for c in row["choices"]],
                    "answer": ans,
                }
            )
    q_jsonl = mmlu_dir / "questions.jsonl"
    q_jsonl.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_rows),
        encoding="utf-8",
    )
    return q_jsonl


def load_mmlu_questions(mmlu_dir: pathlib.Path) -> list[dict]:
    cfg = common.S["mmlu"]
    q_jsonl = pathlib.Path(mmlu_dir) / "questions.jsonl"
    if not q_jsonl.is_file():
        fetch_mmlu_subsets(mmlu_dir)
    rows = [
        json.loads(line)
        for line in q_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    want_total = sum(int(v) for v in cfg["subsets"].values())
    if len(rows) != want_total:
        raise SystemExit(
            f"MMLU questions.jsonl has {len(rows)} rows, expected {want_total}"
        )
    for sub, want_n in cfg["subsets"].items():
        got_n = sum(1 for r in rows if r["subset"] == sub)
        if got_n != int(want_n):
            raise SystemExit(f"MMLU {sub}: {got_n} rows != {want_n}")
    return rows


# ---------- Repetition prompt builder & scorer ----------


def build_repetition_test_prompts(
    ds_dir: pathlib.Path,
    tok_path: pathlib.Path,
    *,
    domain: str,
    domains: list[str] | tuple[str, ...],
    domain_groups: int = 16,
    other_groups_each: int = 4,
    prompt_tokens: int = 256,
) -> list[dict]:
    """First `prompt_tokens` tokens of each of the 16 domain test articles and
    the first 4 test articles (in draw key order) of each other domain."""
    from tokenizers import Tokenizer

    manifest, draw_by_dom, arts = common.load_dataset_index(ds_dir)
    tok_sha = common.sha_file(tok_path)
    if tok_sha != manifest["tokenizer"]["tokenizer.json"]:
        raise SystemExit("tokenizer.json sha256 mismatch")
    tok = Tokenizer.from_file(str(tok_path))
    prompts: list[dict] = []

    ordered_doms = [domain] + [d for d in domains if d != domain]
    for d in ordered_doms:
        need = domain_groups if d == domain else other_groups_each
        test_rows = [r for r in draw_by_dom[d] if r["split"] == "test"]
        if len(test_rows) < need:
            raise SystemExit(f"{d}: {len(test_rows)} test groups < {need}")
        for r in test_rows[:need]:
            pid = int(r["representative"])
            tdata = json.loads(
                (pathlib.Path(ds_dir) / "texts" / f"{pid}.json").read_text(
                    encoding="utf-8"
                )
            )
            text = tdata["text"]
            if common.sha_bytes(text.encode("utf-8")) != arts[pid]["text_sha256"]:
                raise SystemExit(f"texts/{pid}.json: text_sha256 mismatch")
            ids = tok.encode(text, add_special_tokens=False).ids[:prompt_tokens]
            if len(ids) != prompt_tokens:
                raise SystemExit(f"page {pid}: fewer than {prompt_tokens} tokens")
            prompts.append(
                {
                    "domain": d,
                    "group": r["group"],
                    "page_id": pid,
                    "role": "domain" if d == domain else "other",
                    "ids": ids,
                }
            )
    return prompts


def summarize_repetition_run(
    prompts: list[dict],
    greedy_continuations: list[list[int]],
    sampled_continuations: list[list[int]],
    *,
    ngram: int = 4,
) -> dict:
    if len(prompts) != len(greedy_continuations) or len(prompts) != len(
        sampled_continuations
    ):
        raise ValueError("continuation count disagrees with prompt count")
    rows = []
    for p, g_toks, s_toks in zip(
        prompts, greedy_continuations, sampled_continuations
    ):
        rows.append(
            {
                "domain": p["domain"],
                "group": p["group"],
                "page_id": p["page_id"],
                "role": p["role"],
                "greedy_len": len(g_toks),
                "sampled_len": len(s_toks),
                "greedy_rep4": trainer.repeated_ngram_share(g_toks, ngram),
                "sampled_rep4": trainer.repeated_ngram_share(s_toks, ngram),
                "greedy_tokens": g_toks,
                "sampled_tokens": s_toks,
            }
        )
    dom_rows = [r for r in rows if r["role"] == "domain"]
    oth_rows = [r for r in rows if r["role"] == "other"]
    return {
        "n_prompts": len(rows),
        "greedy_mean": float(np.mean([r["greedy_rep4"] for r in rows])),
        "sampled_mean": float(np.mean([r["sampled_rep4"] for r in rows])),
        "domain_greedy_mean": float(np.mean([r["greedy_rep4"] for r in dom_rows])),
        "domain_sampled_mean": float(np.mean([r["sampled_rep4"] for r in dom_rows])),
        "other_greedy_mean": float(np.mean([r["greedy_rep4"] for r in oth_rows])),
        "other_sampled_mean": float(np.mean([r["sampled_rep4"] for r in oth_rows])),
        "items": rows,
    }


# ---------- CLI commands ----------


def _lora_for_model(runs_dir: pathlib.Path, model_name: str) -> pathlib.Path | None:
    if model_name == "served":
        return None
    f = runs_dir / "train" / model_name / "lora.gguf"
    if not f.is_file():
        raise SystemExit(f"missing LoRA GGUF for {model_name}: {f}")
    return f


def cmd_loss(a) -> int:
    S = common.S
    L = common.local(
        (
            "dataset_dir",
            "tokenizer",
            "runs_dir",
            "tundra_exe",
            "pack_dir",
            "trunk_gguf",
            "ple_gguf",
            "expert_profile",
        )
    )
    eval_root = L["runs_dir"] / "eval"
    if a.split == "test":
        require_test_gate(eval_root, list(S["seeds"]), bool(a.open_test))

    wins = common.published_windows(
        L["dataset_dir"], L["tokenizer"], split=a.split, domains=S["domains"]
    )
    if len(wins) != 128:
        raise SystemExit(f"{a.split}: expected 128 windows, got {len(wins)}")

    models = [a.model] if a.model else expected_models(list(S["seeds"]))
    cfg = common.base_engine_cfg(L)
    M = S["model"]
    T = S["window"] - 2
    head = Head(
        L["trunk_gguf"],
        dev="cuda" if torch.cuda.is_available() else "cpu",
        streams=M["streams"],
        hidden=M["hidden"],
    )

    for mname in models:
        if mname == "MAP_nokl_s0" and not (
            L["runs_dir"] / "train" / mname / "lora.gguf"
        ).is_file():
            continue
        out_dir = eval_root / a.split / mname
        if (out_dir / "score.npz").is_file():
            print(f"{a.split}/{mname}: already scored", flush=True)
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        lora_f = _lora_for_model(L["runs_dir"], mname)
        args = common.engine_args_scoring(
            cfg, max_tokens=S["window"], lora_file=lora_f, lora_scale=1
        )
        states_path = out_dir / "states.bin"
        if states_path.is_file():
            states_path.unlink()
        env = {
            **common.SCORING_ENV,
            "STRATA_PREFILL_DUMP_R_ALL": str(states_path),
        }
        reqs = [("GEN 1", w["ids"][:-1]) for w in wins]
        meta = common.run_serve_session(
            args,
            reqs,
            cwd=cfg.get("cwd"),
            strata_env=env,
            stderr_path=out_dir / "stderr.txt",
        )
        want_bytes = len(wins) * T * M["streams"] * M["hidden"] * 2
        if states_path.stat().st_size != want_bytes:
            raise SystemExit(
                f"{out_dir}: states.bin size {states_path.stat().st_size} != {want_bytes}"
            )
        scored = score_states_file(
            head,
            states_path,
            wins,
            list(S["temperatures"]),
            counted_from=int(S["counted_from"]),
        )
        common.atomic_savez(out_dir / "score.npz", compressed=True, **scored)
        common.atomic_write_text(
            out_dir / "run.json",
            json.dumps(
                {
                    "model": mname,
                    "split": a.split,
                    "lora_sha256": common.sha_file(lora_f) if lora_f else None,
                    "hardware": common.hardware_info(),
                    **meta,
                },
                indent=1,
            ),
        )
        if mname != "served" and states_path.is_file():
            states_path.unlink()
        print(f"scored {a.split}/{mname} -> {out_dir / 'score.npz'}", flush=True)
    return 0


def _score_repetition_with_tundra(
    cfg: dict,
    prompts: list[dict],
    *,
    lora_f: pathlib.Path | None,
    rcfg: dict,
    stderr_path: pathlib.Path,
) -> dict:
    new_n = int(rcfg["new_tokens"])
    stemp = float(rcfg["sample_temperature"])
    stopk = int(rcfg.get("sample_top_k", 20))
    sseed = int(rcfg["sample_seed"])
    args = common.engine_args_generation(
        cfg,
        max_tokens=int(rcfg["prompt_tokens"]) + new_n,
        lora_file=lora_f,
        lora_scale=1,
    )
    reqs = [(f"GEN {new_n}", p["ids"]) for p in prompts] + [
        (
            f"GEN {new_n} temperature={stemp:g} top_k={stopk} seed={sseed}",
            p["ids"],
        )
        for p in prompts
    ]
    meta = common.run_serve_session(
        args,
        reqs,
        cwd=cfg.get("cwd"),
        strata_env=None,
        stderr_path=stderr_path,
    )
    n_p = len(prompts)
    g_cont = [r["emitted"] for r in meta["requests"][:n_p]]
    s_cont = [r["emitted"] for r in meta["requests"][n_p:]]
    return summarize_repetition_run(
        prompts, g_cont, s_cont, ngram=int(rcfg["ngram"])
    )


def cmd_repetition(a) -> int:
    import lora_gguf

    S = common.S
    rcfg = S["repetition"]
    if getattr(a, "held_out_curve", False):
        L = common.local(
            (
                "out_dir",
                "runs_dir",
                "tundra_exe",
                "pack_dir",
                "trunk_gguf",
                "ple_gguf",
                "expert_profile",
            )
        )
        roles_meta, windows = trainer.load_training_roles(L["out_dir"])
        raw_ids = trainer.held_out_eval_prompts(
            windows["held_out_domain"],
            roles_meta,
            n_prompts=int(rcfg["eval_prompts"]),
            prompt_tokens=int(rcfg["prompt_tokens"]),
        )
        groups = roles_meta["roles"]["held_out_domain"]["groups"][
            : len(raw_ids)
        ]
        prompts = [
            {
                "domain": S["domain"],
                "group": g["group"],
                "page_id": int(g["page_id"]),
                "role": "domain",
                "ids": ids,
            }
            for g, ids in zip(groups, raw_ids)
        ]
        cfg = common.base_engine_cfg(L)
        M = S["model"]
        curve_root = L["runs_dir"] / "eval" / "repetition_held_out"
        curve_root.mkdir(parents=True, exist_ok=True)
        srv_f = curve_root / "served_step0.json"
        if srv_f.is_file():
            srv_rep = json.loads(srv_f.read_text(encoding="utf-8"))
        else:
            srv_rep = _score_repetition_with_tundra(
                cfg,
                prompts,
                lora_f=None,
                rcfg=rcfg,
                stderr_path=curve_root / "served.stderr.txt",
            )
            common.atomic_write_text(srv_f, json.dumps(srv_rep, indent=1))
        models = (
            [a.model]
            if a.model
            else [
                m
                for m in expected_models(list(S["seeds"]))
                if m != "served"
            ]
        )
        for mname in models:
            ed_dir = L["runs_dir"] / "train" / mname / "eval_deltas"
            if not ed_dir.is_dir():
                continue
            out_f = curve_root / f"{mname}.json"
            if out_f.is_file():
                continue
            steps_out = {
                "0": {
                    "greedy_mean": srv_rep["greedy_mean"],
                    "sampled_mean": srv_rep["sampled_mean"],
                }
            }
            for npz_p in sorted(
                ed_dir.glob("step_*.npz"),
                key=lambda p: int(p.stem.split("_")[1]),
            ):
                st = npz_p.stem.split("_")[1]
                tmp_gguf = curve_root / f"_{mname}_step_{st}.gguf"
                try:
                    lora_gguf.write(
                        dict(np.load(npz_p)),
                        tmp_gguf,
                        M["architecture"],
                        M["experts"],
                        M["hidden"],
                        M["expert_hidden"],
                        dtype="f32",
                    )
                    rep_st = _score_repetition_with_tundra(
                        cfg,
                        prompts,
                        lora_f=tmp_gguf,
                        rcfg=rcfg,
                        stderr_path=curve_root / f"{mname}_step_{st}.stderr.txt",
                    )
                    steps_out[st] = {
                        "greedy_mean": rep_st["greedy_mean"],
                        "sampled_mean": rep_st["sampled_mean"],
                    }
                finally:
                    if tmp_gguf.is_file():
                        tmp_gguf.unlink()
            common.atomic_write_text(
                out_f,
                json.dumps({"model": mname, "steps": steps_out}, indent=1),
            )
            print(f"repetition_held_out/{mname}: {len(steps_out)} steps -> {out_f}", flush=True)
        return 0

    L = common.local(
        (
            "dataset_dir",
            "tokenizer",
            "runs_dir",
            "tundra_exe",
            "pack_dir",
            "trunk_gguf",
            "ple_gguf",
            "expert_profile",
        )
    )
    eval_root = L["runs_dir"] / "eval"
    require_test_gate(eval_root, list(S["seeds"]), bool(a.open_test))
    prompts = build_repetition_test_prompts(
        L["dataset_dir"],
        L["tokenizer"],
        domain=S["domain"],
        domains=S["domains"],
        domain_groups=int(rcfg["domain_test_groups"]),
        other_groups_each=int(rcfg["other_test_groups_each"]),
        prompt_tokens=int(rcfg["prompt_tokens"]),
    )
    models = [a.model] if a.model else expected_models(list(S["seeds"]))
    cfg = common.base_engine_cfg(L)

    for mname in models:
        if mname == "MAP_nokl_s0" and not (
            L["runs_dir"] / "train" / mname / "lora.gguf"
        ).is_file():
            continue
        out_f = eval_root / "repetition" / f"{mname}.json"
        if out_f.is_file():
            print(f"repetition/{mname}: already scored", flush=True)
            continue
        out_f.parent.mkdir(parents=True, exist_ok=True)
        lora_f = _lora_for_model(L["runs_dir"], mname)
        rep = _score_repetition_with_tundra(
            cfg,
            prompts,
            lora_f=lora_f,
            rcfg=rcfg,
            stderr_path=eval_root / "repetition" / f"{mname}.stderr.txt",
        )
        rep["model"] = mname
        rep["lora_sha256"] = common.sha_file(lora_f) if lora_f else None
        common.atomic_write_text(out_f, json.dumps(rep, indent=1))
        print(
            f"repetition/{mname}: greedy={rep['greedy_mean']:.4f}, "
            f"sampled={rep['sampled_mean']:.4f} -> {out_f}",
            flush=True,
        )
    return 0


def cmd_mmlu(a) -> int:
    from tokenizers import Tokenizer

    S = common.S
    L = common.local(
        (
            "dataset_dir",
            "tokenizer",
            "runs_dir",
            "mmlu_dir",
            "tundra_exe",
            "pack_dir",
            "trunk_gguf",
            "ple_gguf",
            "expert_profile",
        )
    )
    manifest, _, _ = common.load_dataset_index(L["dataset_dir"])
    if common.sha_file(L["tokenizer"]) != manifest["tokenizer"]["tokenizer.json"]:
        raise SystemExit("tokenizer.json sha256 mismatch")
    tok = Tokenizer.from_file(str(L["tokenizer"]))
    questions = load_mmlu_questions(L["mmlu_dir"])
    letter_ids = {k: int(v) for k, v in S["mmlu"]["letters"].items()}
    prompt_ids = verify_mmlu_bpe_boundary(
        lambda s: tok.encode(s, add_special_tokens=False).ids,
        questions,
        letter_ids,
    )
    max_p = max(len(ids) for ids in prompt_ids)
    models = [a.model] if a.model else expected_models(list(S["seeds"]))
    cfg = common.base_engine_cfg(L)
    eval_root = L["runs_dir"] / "eval" / "mmlu"

    for mname in models:
        if mname == "MAP_nokl_s0" and not (
            L["runs_dir"] / "train" / mname / "lora.gguf"
        ).is_file():
            continue
        out_f = eval_root / f"{mname}.json"
        if out_f.is_file():
            print(f"mmlu/{mname}: already scored", flush=True)
            continue
        work_dir = eval_root / f"_{mname}_logits"
        if work_dir.exists():
            for old in work_dir.glob("*"):
                old.unlink()
        work_dir.mkdir(parents=True, exist_ok=True)
        lora_f = _lora_for_model(L["runs_dir"], mname)
        args = common.engine_args_scoring(
            cfg, max_tokens=max_p + 16, lora_file=lora_f, lora_scale=1
        )
        first_prefix = work_dir / "first"
        env = {
            **common.SCORING_ENV,
            "STRATA_DUMP_FIRST_LOGITS": str(first_prefix),
        }
        reqs = [("GEN 1", ids) for ids in prompt_ids]
        meta = common.run_serve_session(
            args,
            reqs,
            cwd=cfg.get("cwd"),
            strata_env=env,
            stderr_path=eval_root / f"{mname}.stderr.txt",
        )
        scored = score_mmlu_logits_dir(
            first_prefix,
            questions,
            letter_ids,
            request_token_counts=[int(r["prompt_tokens"]) for r in meta["requests"]],
            expected_token_counts=[len(ids) for ids in prompt_ids],
        )
        scored["model"] = mname
        scored["lora_sha256"] = common.sha_file(lora_f) if lora_f else None
        common.atomic_write_text(out_f, json.dumps(scored, indent=1))
        for f in work_dir.glob("first.*"):
            f.unlink()
        work_dir.rmdir()
        print(
            f"mmlu/{mname}: {scored['n_correct']}/{scored['n_questions']} "
            f"({scored['accuracy']:.2%}) -> {out_f}",
            flush=True,
        )
    return 0


def main(argv: list[str]) -> int:
    common.limit_cpu()
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)

    p_loss = sp.add_parser("loss")
    p_loss.add_argument("--split", choices=("validation", "test"), required=True)
    p_loss.add_argument("--open-test", action="store_true")
    p_loss.add_argument("--model", default=None)

    p_rep = sp.add_parser("repetition")
    p_rep.add_argument("--open-test", action="store_true")
    p_rep.add_argument("--held-out-curve", action="store_true")
    p_rep.add_argument("--model", default=None)

    sp.add_parser("mmlu-fetch")

    p_mmlu = sp.add_parser("mmlu")
    p_mmlu.add_argument("--model", default=None)

    a = ap.parse_args(argv)
    if a.cmd == "loss":
        return cmd_loss(a)
    if a.cmd == "repetition":
        return cmd_repetition(a)
    if a.cmd == "mmlu-fetch":
        L = common.local(("mmlu_dir",))
        p = fetch_mmlu_subsets(L["mmlu_dir"])
        print(f"fetched MMLU test subsets -> {p}")
        return 0
    return cmd_mmlu(a)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
