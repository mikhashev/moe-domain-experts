"""Shared helpers for protocol B (train/PREREG.md): CPU priority and thread
bounds, checksums, dataset window loading with split isolation, Tundra
command builders, and repository privacy checks (ADR-003).
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import pathlib
import platform
import re
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
MAP_DIR = ROOT / "map"
S = json.loads((HERE / "settings.json").read_text(encoding="utf-8"))

SCORING_ENV = {
    "STRATA_ROUTE_TAIL_SKIP": "0",
    "STRATA_PREFILL_CPU_SHARE": "0",
    "STRATA_PCIE_FRAC_DEFAULT": "old",
}

PATH_PATTERNS = (
    re.compile(r"(?i)c:[/\\]users[/\\]"),
    re.compile(r"(?i)/home/[a-z0-9_.-]+/"),
    re.compile(r"(?i)\.dpc[/\\]"),
    re.compile(r"(?i)autoresearch-win-rtx"),
)

PRIVATE_ID_PATTERNS = (
    re.compile(r"\bS68\b"),
    re.compile(r"\bs68[-_]"),
    re.compile(r"(?i)qwen4_pilot"),
)

FORBIDDEN_PATTERNS = PATH_PATTERNS + PRIVATE_ID_PATTERNS


def limit_cpu(max_threads: int = 8, reserve_cores: int = 6) -> int:
    """Lower process priority and cap worker threads so at least
    `reserve_cores` logical CPUs stay free."""
    total = os.cpu_count() or 8
    threads = max(1, min(int(max_threads), max(1, total - int(reserve_cores))))
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(var, str(threads))
    if sys.platform == "win32":
        try:
            k32 = ctypes.windll.kernel32
            k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)
        except Exception:
            pass
    elif hasattr(os, "nice"):
        try:
            os.nice(10)
        except OSError:
            pass
    if "torch" in sys.modules:
        try:
            sys.modules["torch"].set_num_threads(threads)
        except Exception:
            pass
    return threads


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(path: pathlib.Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: pathlib.Path | str, content: str) -> None:
    """Write UTF-8 text atomically via a sibling temporary file."""
    dst = pathlib.Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(dst)


def atomic_savez(
    path: pathlib.Path | str, *, compressed: bool = True, **arrays
) -> None:
    """Write a `.npz` archive atomically so readers never see a partial file."""
    import numpy as np

    dst = pathlib.Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp.npz")
    fn = np.savez_compressed if compressed else np.savez
    fn(tmp, **arrays)
    tmp.replace(dst)


def local(required: tuple[str, ...] = ()) -> dict[str, pathlib.Path]:
    p = HERE / "local.json"
    if not p.is_file():
        raise SystemExit(f"{p} is missing: copy local.example.json")
    raw = json.loads(p.read_text(encoding="utf-8"))
    out = {
        k: pathlib.Path(v)
        for k, v in raw.items()
        if not k.startswith("_") and isinstance(v, str)
    }
    missing = [k for k in required if k not in out]
    if missing:
        raise SystemExit(f"{p}: missing keys {missing}")
    return out


def load_dataset_index(ds_dir: pathlib.Path):
    """Load and checksum-verify manifest.json and draw.json.
    Returns (manifest, draw_by_domain, articles_by_page_id)."""
    ds_dir = pathlib.Path(ds_dir)
    manifest = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))
    sp = ds_dir / "selection_process"
    for name in ("candidates.jsonl", "draw.json"):
        f = sp / name
        if f.is_file() and name in manifest.get("files", {}):
            if sha_file(f) != manifest["files"][name]:
                raise SystemExit(f"{name}: sha256 disagrees with manifest.json")
    draw = json.loads((sp / "draw.json").read_text(encoding="utf-8"))["draw"]
    by_domain = {
        d: sorted(draw[d], key=lambda r: r["key"])
        for d in S["domains"]
        if d in draw
    }
    arts = {int(a["page_id"]): a for a in manifest["articles"]}
    return manifest, by_domain, arts


def published_windows(
    ds_dir: pathlib.Path,
    tok_path: pathlib.Path,
    *,
    split: str,
    domains: list[str] | tuple[str, ...] | None = None,
) -> list[dict]:
    """Load and verify the dataset's two 1,024-token windows per article for
    one split ('discovery', 'validation', or 'test'), ordered as in
    manifest['window_order']. Never opens articles of other splits."""
    if split not in ("discovery", "validation", "test"):
        raise ValueError(f"published_windows: unexpected split {split!r}")
    from tokenizers import Tokenizer

    manifest, _, arts = load_dataset_index(ds_dir)
    tok_sha = sha_file(tok_path)
    want_tok = manifest.get("tokenizer", {}).get("tokenizer.json")
    if want_tok and tok_sha != want_tok:
        raise SystemExit("tokenizer.json: sha256 disagrees with manifest.json")
    tok = Tokenizer.from_file(str(tok_path))
    dom_filter = set(domains) if domains is not None else set(S["domains"])
    w_len = int(S["window"])
    cache_ids: dict[int, list[int]] = {}
    rows: list[dict] = []

    for pid_raw, w_idx_raw in manifest["window_order"]:
        pid, w_idx = int(pid_raw), int(w_idx_raw)
        art = arts[pid]
        if art["split"] != split or art["domain"] not in dom_filter:
            continue
        if pid not in cache_ids:
            tfile = pathlib.Path(ds_dir) / "texts" / f"{pid}.json"
            tdata = json.loads(tfile.read_text(encoding="utf-8"))
            text = tdata["text"]
            if sha_bytes(text.encode("utf-8")) != art["text_sha256"]:
                raise SystemExit(f"texts/{pid}.json: text_sha256 mismatch")
            cache_ids[pid] = tok.encode(text, add_special_tokens=False).ids
        w_meta = next(w for w in art["windows"] if int(w["window"]) == w_idx)
        off = int(w_meta["offset"])
        ids = cache_ids[pid][off : off + w_len]
        ids_sha = sha_bytes(json.dumps(ids).encode("utf-8"))
        if len(ids) != w_len or ids_sha != w_meta["ids_sha256"]:
            raise SystemExit(f"page {pid} window {w_idx}: ids_sha256 mismatch")
        rows.append(
            {
                "page_id": pid,
                "window": w_idx,
                "group": art["group"],
                "domain": art["domain"],
                "split": art["split"],
                "title": art["title"],
                "offset": off,
                "ids_sha256": ids_sha,
                "ids": ids,
            }
        )
    return rows


def base_engine_cfg(L: dict[str, pathlib.Path]) -> dict:
    """Build an engine configuration dictionary from local.json paths."""
    need = ("tundra_exe", "pack_dir", "trunk_gguf", "ple_gguf", "expert_profile")
    miss = [k for k in need if k not in L]
    if miss:
        raise SystemExit(f"local.json: missing engine keys {miss}")
    args = [
        "--pack",
        str(L["pack_dir"]),
        "--native",
        str(L["trunk_gguf"]),
        "--ple-gguf",
        str(L["ple_gguf"]),
        "--ple-io",
        "ram",
        "--expert-profile",
        str(L["expert_profile"]),
        "--vram-reserve-mib",
        "1152",
        "--spec",
        "8",
    ]
    return {
        "exe": str(L["tundra_exe"]),
        "cwd": str(L["tundra_cwd"]) if "tundra_cwd" in L else None,
        "args": args,
    }


def engine_args_scoring(
    cfg: dict,
    *,
    max_tokens: int,
    lora_file: pathlib.Path | None = None,
    lora_scale: str | float | None = 1,
) -> list[str]:
    """Fixed deterministic prompt-scoring CLI flags (G6-T / quant_quality,
    with --short-read 0 and --prefill auto, no control vector)."""
    args = [
        cfg["exe"],
        "--serve",
        *cfg["args"],
        "--expert-cache",
        "1",
        "--adapt-every",
        "100000",
        "--pcie-frac",
        "0",
        "--suffix-draft",
        "0",
        "--prompt-cache",
        "0",
        "--kv",
        "fp16",
        "--max-context",
        str(max(1536, int(max_tokens) + 512)),
        "--short-read",
        "0",
        "--prefill",
        "auto",
    ]
    if lora_file is not None:
        spec = (
            f"{lora_file}:{lora_scale}"
            if lora_scale is not None
            else str(lora_file)
        )
        args += ["--lora", spec]
    return args


def engine_args_generation(
    cfg: dict,
    *,
    max_tokens: int,
    lora_file: pathlib.Path | None = None,
    lora_scale: str | float | None = 1,
) -> list[str]:
    """Serve CLI flags for greedy and sampled free continuation (no cvec,
    no prompt cache, no suffix draft)."""
    args = [
        cfg["exe"],
        "--serve",
        *cfg["args"],
        "--expert-cache",
        "auto",
        "--prefill",
        "auto",
        "--kv",
        "int8",
        "--max-context",
        str(max(2048, int(max_tokens) + 512)),
        "--prompt-cache",
        "0",
        "--suffix-draft",
        "0",
        "--short-read",
        "0",
    ]
    if lora_file is not None:
        spec = (
            f"{lora_file}:{lora_scale}"
            if lora_scale is not None
            else str(lora_file)
        )
        args += ["--lora", spec]
    return args


def hardware_info() -> dict:
    """Hardware fingerprint without host name, user name or serial numbers."""
    gpu = []
    try:
        q = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        for line in q.splitlines():
            if line.strip():
                gpu.append(
                    dict(zip(("name", "compute_cap", "driver"), line.split(", ")))
                )
    except Exception:
        pass
    return {
        "gpu": gpu,
        "cpu": platform.processor(),
        "os": f"{platform.system()} {platform.version()}",
    }


def run_serve_session(
    args: list[str],
    requests: list[tuple[str, list[int]]],
    *,
    cwd: str | None = None,
    strata_env: dict[str, str] | None = None,
    stderr_path: pathlib.Path,
) -> dict:
    """Run one `strata --serve` process for a list of `(gen_header, ids)`
    requests, e.g. `('GEN 1', ids)` or `('GEN 128 temperature=0.7 seed=0', ids)`.
    Clears inherited STRATA_/TUNDRA_ debug variables first."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("STRATA_", "TUNDRA_"))
    }
    if strata_env:
        env.update(strata_env)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(stderr_path, "w", encoding="utf-8", errors="replace") as errf:
        p = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errf,
            text=True,
            cwd=cwd,
            env=env,
            bufsize=1,
        )
        for line in p.stdout:
            if line.startswith("READY"):
                break
        else:
            rc = p.wait()
            raise SystemExit(f"engine exited before READY (exit {rc})")
        startup = time.time() - t0
        out_reqs = []
        for idx, (hdr, ids) in enumerate(requests):
            t1 = time.time()
            p.stdin.write(f"{hdr} " + ",".join(map(str, ids)) + "\n")
            p.stdin.flush()
            emitted: list[int] = []
            done = None
            for line in p.stdout:
                if line.startswith("T "):
                    emitted.append(int(line.split()[1]))
                elif line.startswith(("DONE", "ERR")):
                    done = line.strip()
                    break
            if done is None or not done.startswith("DONE") or "nonfinite" in done:
                p.kill()
                p.wait()
                raise SystemExit(f"request {idx}: engine answered {done!r}")
            out_reqs.append(
                {
                    "index": idx,
                    "prompt_tokens": len(ids),
                    "emitted": emitted,
                    "answer": done,
                    "seconds": round(time.time() - t1, 4),
                }
            )
        t_stop = time.time()
        try:
            p.stdin.write("QUIT\n")
            p.stdin.flush()
            rc = p.wait(timeout=300)
        except (OSError, subprocess.TimeoutExpired):
            p.kill()
            rc = p.wait()
        shutdown = time.time() - t_stop
    if rc != 0:
        raise SystemExit(f"engine exited with status {rc}")
    return {
        "startup_seconds": round(startup, 2),
        "shutdown_seconds": round(shutdown, 2),
        "exit": rc,
        "requests": out_reqs,
    }


def scrub_check(root_dir: pathlib.Path = HERE) -> list[str]:
    """Check tracked/publishable files under `root_dir` for machine paths or
    private G6 identifiers (ADR-003). Machine-path patterns apply to every text
    file (including `.md`); private G6 code identifiers apply to all code,
    configuration, and specification files."""
    skip_names = {"local.json"}
    code_suffixes = (".py", ".json", ".toml", ".txt", ".lean", ".csv")
    doc_suffixes = (".md",)
    bad: list[str] = []
    for f in sorted(pathlib.Path(root_dir).rglob("*")):
        if not f.is_file() or "__pycache__" in f.parts or f.name in skip_names:
            continue
        if f.suffix not in code_suffixes + doc_suffixes:
            continue
        patterns = PATH_PATTERNS if f.suffix in doc_suffixes else FORBIDDEN_PATTERNS
        text = f.read_text(encoding="utf-8")
        # Do not flag common.py's own regex definitions
        is_self = f.resolve() == pathlib.Path(__file__).resolve()
        for lineno, line in enumerate(text.splitlines(), 1):
            if is_self and "re.compile(" in line:
                continue
            for pat in patterns:
                if pat.search(line):
                    rel = f.relative_to(root_dir)
                    bad.append(f"{rel}:{lineno}: matched {pat.pattern!r}")
    return bad
