"""Export and verify trained expert LoRAs as GGUF adapter files for
Tundra's `--lora` flag (train/PREREG.md, README section 9).

  - One 3D tensor pair per trained role of an active layer:
      blk.<L>.ffn_<role>_exps.weight.lora_a   (experts, rank, n_in)
      blk.<L>.ffn_<role>_exps.weight.lora_b   (experts, n_out, rank)
    Untrained experts in that layer are zero (dropped by Tundra's
    `lora_active_slices`).
  - `adapter.lora.alpha` is written equal to `rank` so Tundra's
    `(alpha / rank) * scale` equals `1.0` at `--lora FILE:1`.
  - Supports F32 (default, matching G6-T) and nearest-even BF16.

    python lora_gguf.py write DELTA.npz OUT.gguf [--bf16]
    python lora_gguf.py check DELTA.npz OUT.gguf [--bf16] [--tundra-check]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

ROLES = ("gate", "up", "down")
TYPES = {"f32": "F32", "bf16": "BF16"}


def shapes(hidden: int, ffn: int) -> dict[str, tuple[int, int]]:
    """(n_in, n_out) of each role's matrix in Tundra's schema."""
    return {"gate": (hidden, ffn), "up": (hidden, ffn), "down": (ffn, hidden)}


def delta_from_adapter_state(
    adapter_state: dict, pairs: list[tuple[int, int]]
) -> dict[str, np.ndarray]:
    """Convert a Model.adapter() state_dict into `{l_e_role_a/b: f32 array}`."""
    out: dict[str, np.ndarray] = {}
    for l, e in sorted(pairs):
        for r in ROLES:
            for x in ("a", "b"):
                key = f"layers.{l}.mlp.experts.trained.{e}.{r}_{x}"
                if key not in adapter_state:
                    raise KeyError(f"missing adapter parameter {key}")
                arr = adapter_state[key].detach().cpu().float().numpy()
                out[f"{l}_{e}_{r}_{x}"] = np.ascontiguousarray(arr, np.float32)
    if len(out) != len(adapter_state):
        raise ValueError(
            f"adapter has {len(adapter_state)} tensors, pairs expected {len(out)}"
        )
    return out


def matrices(z: dict[str, np.ndarray]) -> dict[tuple[int, int, str], tuple[np.ndarray, np.ndarray]]:
    out = {}
    for k in z:
        l_s, e_s, r, x = k.split("_")
        if x == "a":
            out[(int(l_s), int(e_s), r)] = (z[k], z[f"{l_s}_{e_s}_{r}_b"])
    return out


def tensors(
    z: dict[str, np.ndarray], experts: int, hidden: int, ffn: int
) -> tuple[dict[str, np.ndarray], int]:
    m, dims = matrices(z), shapes(hidden, ffn)
    if not m:
        raise ValueError("empty LoRA delta dictionary")
    ranks = {int(a.shape[0]) for a, _ in m.values()}
    if len(ranks) != 1:
        raise ValueError(f"one rank expected, got {sorted(ranks)}")
    rank = ranks.pop()
    out: dict[str, np.ndarray] = {}
    for (l, e, r), (a, b) in sorted(m.items()):
        n_in, n_out = dims[r]
        if a.shape != (rank, n_in) or b.shape != (n_out, rank):
            raise ValueError(
                f"L{l} e{e} {r}: A {a.shape}, B {b.shape}, "
                f"expected ({rank}, {n_in}) and ({n_out}, {rank})"
            )
        if not (0 <= e < experts):
            raise ValueError(f"L{l}: expert {e} outside 0..{experts - 1}")
        base = f"blk.{l}.ffn_{r}_exps.weight"
        if base + ".lora_a" not in out:
            out[base + ".lora_a"] = np.zeros((experts, rank, n_in), np.float32)
            out[base + ".lora_b"] = np.zeros((experts, n_out, rank), np.float32)
        out[base + ".lora_a"][e] = a
        out[base + ".lora_b"][e] = b
    return out, rank


def bf16_bits(x: np.ndarray) -> np.ndarray:
    """Round float32 `x` to nearest-even BF16, returned as uint16 bits."""
    x = np.ascontiguousarray(x, np.float32)
    if not np.isfinite(x).all():
        raise ValueError("non-finite value in LoRA delta")
    u = x.view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_values(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def stored(x: np.ndarray, dtype: str) -> np.ndarray:
    return x if dtype == "f32" else bf16_values(bf16_bits(x))


def write(
    z: dict[str, np.ndarray],
    path: pathlib.Path | str,
    arch: str,
    experts: int,
    hidden: int,
    ffn: int,
    dtype: str = "f32",
) -> int:
    """Write a GGUF LoRA file and return its rank."""
    import gguf

    if dtype not in TYPES:
        raise ValueError(f"dtype must be one of {sorted(TYPES)}, got {dtype!r}")
    t, rank = tensors(z, experts, hidden, ffn)
    w = gguf.GGUFWriter(str(path), arch)
    w.add_string("general.type", "adapter")
    w.add_string("adapter.type", "lora")
    w.add_float32("adapter.lora.alpha", float(rank))
    for name, x in t.items():
        if dtype == "f32":
            w.add_tensor(name, x)
        else:
            w.add_tensor(
                name,
                bf16_bits(x).view(np.uint8),
                raw_dtype=gguf.GGMLQuantizationType.BF16,
            )
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return rank


def field(reader, key: str):
    f = reader.fields[key]
    v = f.parts[f.data[0]]
    return bytes(v).decode() if f.types[0].name == "STRING" else float(v[0])


def read_back(
    z: dict[str, np.ndarray],
    path: pathlib.Path | str,
    arch: str,
    experts: int,
    hidden: int,
    ffn: int,
    dtype: str = "f32",
) -> list[str]:
    """Return any discrepancies found reading `path` back with gguf-py."""
    import gguf

    want, rank = tensors(z, experts, hidden, ffn)
    r = gguf.GGUFReader(str(path))
    bad: list[str] = []
    meta = {
        "general.architecture": arch,
        "general.type": "adapter",
        "adapter.type": "lora",
        "adapter.lora.alpha": float(rank),
    }
    for k, v in meta.items():
        got = field(r, k) if k in r.fields else None
        if got != v:
            bad.append(f"{k}: {got!r}, expected {v!r}")
    have = {t.name: t for t in r.tensors}
    if set(have) != set(want):
        bad.append(f"tensors: {sorted(set(have) ^ set(want))[:4]} differ")
    kind = TYPES[dtype]
    for name, x in want.items():
        t = have.get(name)
        if t is None:
            continue
        ne = [int(n) for n in t.shape]
        if ne != list(x.shape[::-1]) or t.tensor_type.name != kind:
            bad.append(
                f"{name}: ne {ne} {t.tensor_type.name}, "
                f"expected {list(x.shape[::-1])} {kind}"
            )
        elif dtype == "f32":
            if not np.array_equal(np.asarray(t.data).reshape(x.shape), x):
                bad.append(f"{name}: values differ")
        else:
            got = np.asarray(t.data).view(np.uint16).reshape(x.shape)
            ref = gguf.quants.quantize(x, gguf.GGMLQuantizationType.BF16)
            if not np.array_equal(got, bf16_bits(x)):
                bad.append(f"{name}: bits differ from nearest-even BF16")
            elif not np.array_equal(got, ref.view(np.uint16)):
                bad.append(f"{name}: bits differ from gguf-py BF16")
    return bad


def fingerprint(x: np.ndarray) -> tuple[float, float]:
    f = x.astype(np.float64).ravel()
    return float(f.sum()), float((f * np.arange(f.size)).sum())


def against_tundra(
    z: dict[str, np.ndarray],
    report: dict,
    experts: int,
    hidden: int,
    ffn: int,
    dtype: str = "f32",
    tol: float = 1e-9,
) -> list[str]:
    want, rank = tensors(z, experts, hidden, ffn)
    if not report.get("ok"):
        return [f"Tundra refused the file: {report.get('error')}"]
    bad: list[str] = []
    if report["alpha"] != float(rank) or report["max_rank"] != rank:
        bad.append(
            f"alpha {report['alpha']} rank {report['max_rank']}, expected {rank}"
        )
    pairs = {p["base"]: p for p in report["pairs"]}
    bases = {n[:-7] for n in want}
    if set(pairs) != bases:
        bad.append(f"pairs {sorted(set(pairs) ^ bases)[:4]} differ")
    for base in sorted(bases & set(pairs)):
        p = pairs[base]
        a = stored(want[base + ".lora_a"], dtype)
        b = stored(want[base + ".lora_b"], dtype)
        active = [e for e in range(experts) if a[e].any() and b[e].any()]
        if p["scale"] != 1.0:
            bad.append(f"{base}: scale {p['scale']}, expected 1")
        types = (p.get("a_type"), p.get("b_type"))
        if types != (TYPES[dtype],) * 2:
            bad.append(f"{base}: types {types}, expected {TYPES[dtype]}")
        if p["active"] != active:
            bad.append(f"{base}: active {p['active']}, expected {active}")
            continue
        for e, got in zip(active, p["slices"]):
            exp = fingerprint(a[e]) + fingerprint(b[e])
            if any(abs(g - w) > tol * max(1.0, abs(w)) for g, w in zip(got, exp)):
                bad.append(f"{base} e{e}: sums {got}, expected {exp}")
    return bad


def run_tundra_check(
    exe: pathlib.Path,
    lora_path: pathlib.Path,
    arch: str,
    layers: int,
    experts: int,
    hidden: int,
    ffn: int,
) -> dict:
    out = subprocess.run(
        [
            str(exe),
            str(lora_path),
            arch,
            str(layers),
            str(experts),
            str(hidden),
            str(ffn),
        ],
        capture_output=True,
        text=True,
    )
    if out.returncode not in (0, 2):
        raise SystemExit(f"{exe} exited {out.returncode}: {out.stderr}")
    return json.loads(out.stdout)


def main(argv: list[str]) -> int:
    common.limit_cpu()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("write", "check"))
    ap.add_argument("delta", type=pathlib.Path)
    ap.add_argument("gguf_out", type=pathlib.Path)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--tundra-check", action="store_true")
    a = ap.parse_args(argv)

    M = common.S["model"]
    dtype = "bf16" if a.bf16 else "f32"
    z = dict(np.load(a.delta))
    dims = (M["experts"], M["hidden"], M["expert_hidden"])
    arch = M["architecture"]
    if a.cmd == "write":
        a.gguf_out.parent.mkdir(parents=True, exist_ok=True)
        rank = write(z, a.gguf_out, arch, *dims, dtype=dtype)
        print(
            f"{a.gguf_out.name}: {len(matrices(z))} matrices, rank {rank}, "
            f"{TYPES[dtype]}, {a.gguf_out.stat().st_size:,} bytes"
        )
        return 0
    bad = read_back(z, a.gguf_out, arch, *dims, dtype=dtype)
    if a.tundra_check:
        L = common.local(("tundra_lora_check",))
        rep = run_tundra_check(
            L["tundra_lora_check"], a.gguf_out, arch, M["layers"], *dims
        )
        bad += against_tundra(z, rep, *dims, dtype=dtype)
    for b in bad:
        print("FAIL", b)
    print(f"{a.gguf_out.name}: {'PASS' if not bad else f'{len(bad)} problems'}")
    return 0 if not bad else 10


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
