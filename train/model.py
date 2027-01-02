"""Standalone PyTorch representation of the served Qwen4-35B-A3B model with
selected experts trainable via rank-8 LoRA on their original BF16 weights
(train/PREREG.md, "What is known already" -> "The trainer", "Set-up").

  - Frozen experts remain in VRAM as their GGUF quantized bytes and are
    decoded on the fly in chunks of 32 via `iq.decode` (no external DLLs).
  - Trained experts load their original BF16 weights from
    `original_experts_dir` (fetching missing 6.3 MB slices by HTTP Range from
    the public Hugging Face checkpoint `Qwen/Qwen4-35B-A3B` at the pinned
    revision in `settings.json`) and attach a rank-8 LoRA (`B` initialized to
    zero, `A` to `N(0, 1 / n_in)`) on `gate`, `up` and `down`.
  - Records per-step routed tokens and summed routing weight for every
    trained expert once per forward pass (immune to gradient-checkpointing
    backward recomputation and disabled inside `served()` / `start()`).
"""
from __future__ import annotations

import contextlib
import functools
import json
import pathlib
import struct
import sys
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import iq  # noqa: E402

ROLES = ("gate", "up", "down")

LINEAR_MAP = {
    "linear_attn.in_proj_qkv.weight": "attn_qkv.weight",
    "linear_attn.in_proj_z.weight": "attn_gate.weight",
    "linear_attn.in_proj_b.weight": "ssm_beta.weight",
    "linear_attn.in_proj_a.weight": "ssm_alpha.weight",
    "linear_attn.A_log": "ssm_a",
    "linear_attn.dt_bias": "ssm_dt.bias",
    "linear_attn.norm.weight": "ssm_norm.weight",
    "linear_attn.out_proj.weight": "ssm_out.weight",
    "linear_attn.conv1d.weight": "ssm_conv1d.weight",
}
FULL_MAP = {
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    "self_attn.indexer.q_layernorm.weight": "indexer.q_norm.weight",
    "self_attn.indexer.k_layernorm.weight": "indexer.k_norm.weight",
}
BOTH_MAP = {
    "mlp.gate.weight": "ffn_gate_inp.weight",
    "mlp.shared_expert_gate.weight": "ffn_gate_inp_shexp.weight",
    **{f"mlp.shared_expert.{r}_proj.weight": f"ffn_{r}_shexp.weight" for r in ROLES},
    **{
        f"{a}_hyper_connection.{x}.weight": f"hc_{b}_{y}.weight"
        for a, b in (("attn", "attn"), ("mlp", "ffn"))
        for x, y in (
            ("hc_norm", "norm"),
            ("input_mix_weight_down", "down"),
            ("input_mix_weight_up", "up"),
            ("block_inject_weight", "inject"),
        )
    },
}
PLE_MAP = {
    "ple.key_proj.weight": "ple_key.weight",
    "ple.value_proj.weight": "ple_value.weight",
    "ple.norm_key.weight": "ple_norm_key.weight",
    "ple.norm_query.weight": "ple_norm_query.weight",
    "ple.norm_conv.weight": "ple_norm_conv.weight",
    "ple.conv1d.weight": "ple_conv1d.weight",
}
MIXER_MAP = {
    "hc_norm.weight": "output_hc_norm.weight",
    "input_mix_weight_down.weight": "output_hc_down.weight",
    "input_mix_weight_up.weight": "output_hc_up.weight",
}


def _http_get(url: str, byte_range: tuple[int, int] | None = None) -> bytes:
    headers = {"User-Agent": "moe-domain-experts/protocol-b"}
    if byte_range is not None:
        start, length = byte_range
        headers["Range"] = f"bytes={start}-{start + length - 1}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    if byte_range is not None and len(data) != byte_range[1]:
        raise RuntimeError(
            f"HTTP Range {url} returned {len(data)} bytes, expected {byte_range[1]}"
        )
    return data


def original_base_url() -> str:
    orig = common.S["original"]
    return f"{orig['repository'].rstrip('/')}/resolve/{orig['revision']}/"


def load_original_expert(
    orig_dir: pathlib.Path,
    layer: int,
    expert: int,
    *,
    num_experts: int,
    hidden: int,
    ffn: int,
) -> dict[str, np.ndarray]:
    """Load `{gate, up, down}` float32 arrays of one original BF16 expert,
    fetching and caching `{layer}_{expert}.npy` on first access if absent."""
    orig_dir = pathlib.Path(orig_dir)
    f = orig_dir / f"{layer}_{expert}.npy"
    if not f.is_file():
        orig_dir.mkdir(parents=True, exist_ok=True)
        base_url = original_base_url()
        idx_path = orig_dir / "model.safetensors.index.json"
        if not idx_path.is_file():
            idx_path.write_bytes(_http_get(base_url + idx_path.name))
        files = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        parts = []
        for proj, shape in (
            ("gate_up_proj", [num_experts, 2 * ffn, hidden]),
            ("down_proj", [num_experts, hidden, ffn]),
        ):
            key = f"model.language_model.layers.{layer}.mlp.experts.{proj}"
            shard_name = files[key]
            hdr_len = struct.unpack("<Q", _http_get(base_url + shard_name, (0, 8)))[0]
            hdr = json.loads(_http_get(base_url + shard_name, (8, hdr_len)))[key]
            if hdr["dtype"] != "BF16" or hdr["shape"] != shape:
                raise RuntimeError(f"unexpected safetensors metadata for {key}: {hdr}")
            per = shape[1] * shape[2] * 2
            offset = 8 + hdr_len + int(hdr["data_offsets"][0]) + expert * per
            raw = _http_get(base_url + shard_name, (offset, per))
            parts.append(np.frombuffer(raw, dtype=np.uint16).copy())
        tmp = f.with_suffix(".part.npy")
        np.save(tmp, np.concatenate(parts))
        tmp.replace(f)
    w = (np.load(f).astype(np.uint32) << 16).view(np.float32)
    k = ffn * hidden
    return {
        "gate": w[:k].reshape(ffn, hidden),
        "up": w[k : 2 * k].reshape(ffn, hidden),
        "down": w[2 * k :].reshape(hidden, ffn),
    }


def check_original_expert_gap(
    orig_weights: dict[str, np.ndarray],
    served_weights: dict[str, np.ndarray],
    *,
    layer: int,
    expert: int,
    max_gap: float,
) -> dict[str, float]:
    """Verify that each original BF16 expert matrix (`gate`, `up`, `down`) is
    within `max_gap` relative Frobenius distance of the served quantized slice."""
    gaps: dict[str, float] = {}
    for r in ROLES:
        o = np.asarray(orig_weights[r], dtype=np.float32)
        s = np.asarray(served_weights[r], dtype=np.float32)
        if o.shape != s.shape:
            raise RuntimeError(
                f"L{layer} E{expert} {r}: original shape {o.shape} != served {s.shape}"
            )
        denom = max(float(np.linalg.norm(o)), 1e-12)
        rel = float(np.linalg.norm(o - s)) / denom
        if not np.isfinite(rel) or rel > float(max_gap):
            raise RuntimeError(
                f"L{layer} E{expert} {r}: relative gap {rel:.4f} exceeds max_gap={max_gap}"
            )
        gaps[r] = rel
    return gaps


class GGUFTrunk:
    """Reader over the served 40-layer trunk GGUF without external C DLLs."""

    def __init__(self, trunk_path: pathlib.Path):
        from gguf import GGUFReader

        self.path = pathlib.Path(trunk_path)
        self.reader = GGUFReader(str(self.path))
        self.tensors = {t.name: t for t in self.reader.tensors}

    def dequant_tensor(self, name: str) -> np.ndarray:
        from gguf.constants import GGMLQuantizationType
        from gguf.quants import dequantize

        t = self.tensors[name]
        shape = [int(x) for x in t.shape][::-1]
        q = GGMLQuantizationType(int(t.tensor_type))
        raw = np.asarray(t.data)
        if q == GGMLQuantizationType.F32:
            return np.frombuffer(raw.tobytes(), dtype=np.float32).reshape(shape).copy()
        return np.asarray(
            dequantize(raw.reshape(*shape[:-1], -1), q), dtype=np.float32
        ).reshape(shape)

    def raw_expert_bytes(self, layer: int, role: str, num_experts: int) -> tuple[int, np.ndarray]:
        t = self.tensors[f"blk.{layer}.ffn_{role}_exps.weight"]
        raw = np.fromfile(
            self.path, dtype=np.uint8, count=int(t.n_bytes), offset=int(t.data_offset)
        )
        return int(t.tensor_type), raw.reshape(num_experts, -1)


class Frozen(torch.autograd.Function):
    """Forward and memory-saving backward over frozen quantized experts."""

    @staticmethod
    def forward(ctx, x, w, bank, plan):
        ctx.save_for_backward(x, w)
        ctx.bank, ctx.plan = bank, plan
        out = torch.zeros_like(x)
        for (g, u, d), (t, s) in bank.each(plan):
            h = x[t]
            out.index_add_(0, t, ((F.silu(h @ g.T) * (h @ u.T)) @ d.T) * w[t, s, None])
        return out

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        gx, gw = torch.zeros_like(x), torch.zeros_like(w)
        for (g, u, d), (t, s) in ctx.bank.each(ctx.plan):
            h, k = x[t], w[t, s, None]
            a, b, back = h @ g.T, h @ u.T, grad[t] @ d
            sg = torch.sigmoid(a)
            act = a * sg
            gx.index_add_(
                0,
                t,
                k * ((back * b * (sg + act * (1.0 - sg))) @ g + (back * act) @ u),
            )
            gw[t, s] = (back * act * b).sum(1)
        return gx, gw, None, None


class Bank:
    """One layer's frozen experts kept as quantized bytes on the target device."""

    def __init__(
        self,
        trunk: GGUFTrunk,
        layer: int,
        dev: torch.device | str,
        *,
        num_experts: int,
        hidden: int,
        ffn: int,
        chunk: int = 32,
    ):
        self.chunk = chunk
        self.num_experts = num_experts
        self.hidden = hidden
        self.ffn = ffn
        self.typ: dict[str, int] = {}
        self.raw: dict[str, torch.Tensor] = {}
        for r in ROLES:
            tid, arr = trunk.raw_expert_bytes(layer, r, num_experts)
            self.typ[r] = tid
            self.raw[r] = torch.from_numpy(arr).to(dev)

    def decode_one(self, expert: int) -> dict[str, np.ndarray]:
        """Decode a single expert's `{gate, up, down}` matrices to CPU float32."""
        out: dict[str, np.ndarray] = {}
        for r in ROLES:
            shape = (self.hidden, self.ffn) if r == "down" else (self.ffn, self.hidden)
            t = iq.decode(self.typ[r], self.raw[r][int(expert)].flatten()).view(*shape)
            out[r] = t.detach().cpu().float().numpy()
        return out

    def each(self, plan: dict[int, tuple[torch.Tensor, torch.Tensor]]):
        for c in range(0, self.num_experts, self.chunk):
            need = [e for e in range(c, min(c + self.chunk, self.num_experts)) if e in plan]
            if need:
                w = {
                    r: iq.decode(self.typ[r], self.raw[r][need].flatten()).view(
                        len(need),
                        *(
                            (self.hidden, self.ffn)
                            if r == "down"
                            else (self.ffn, self.hidden)
                        ),
                    )
                    for r in ROLES
                }
                for i, e in enumerate(need):
                    yield (w["gate"][i], w["up"][i], w["down"][i]), plan[e]


class DenseBank:
    """Float32 expert bank used by CPU unit tests without GGUF files."""

    def __init__(self, weights: dict[str, torch.Tensor]):
        self.weights = weights
        self.num_experts = int(weights["gate"].shape[0])

    def decode_one(self, expert: int) -> dict[str, np.ndarray]:
        """Decode a single expert's `{gate, up, down}` matrices to CPU float32."""
        out: dict[str, np.ndarray] = {}
        for r in ROLES:
            shape = (self.hidden, self.ffn) if r == "down" else (self.ffn, self.hidden)
            t = iq.decode(self.typ[r], self.raw[r][int(expert)].flatten()).view(*shape)
            out[r] = t.detach().cpu().float().numpy()
        return out

    def each(self, plan: dict[int, tuple[torch.Tensor, torch.Tensor]]):
        for e in sorted(plan):
            yield (
                self.weights["gate"][e],
                self.weights["up"][e],
                self.weights["down"][e],
            ), plan[e]


class Trained(torch.nn.Module):
    """Frozen original BF16 expert weights plus rank-`r` LoRA `B @ A` on
    `gate`, `up`, and `down` (`B` initialized to zero)."""

    def __init__(
        self,
        orig_weights: dict[str, np.ndarray | torch.Tensor],
        rank: int,
        dev: torch.device | str,
        gen: torch.Generator,
    ):
        super().__init__()
        self.plain = False
        for r in ROLES:
            arr = orig_weights[r]
            t = (
                arr.detach().clone().float().to(dev)
                if isinstance(arr, torch.Tensor)
                else torch.from_numpy(np.array(arr, dtype=np.float32)).to(dev)
            )
            self.register_buffer(r, t, persistent=False)
            a_init = (
                torch.randn(rank, t.shape[1], generator=gen, dtype=torch.float32)
                / (t.shape[1] ** 0.5)
            ).to(dev)
            b_init = torch.zeros(t.shape[0], rank, dtype=torch.float32, device=dev)
            self.register_parameter(r + "_a", torch.nn.Parameter(a_init))
            self.register_parameter(r + "_b", torch.nn.Parameter(b_init))

    def part(self, r: str, x: torch.Tensor) -> torch.Tensor:
        base = x @ getattr(self, r).T
        if self.plain:
            return base
        return base + (x @ getattr(self, r + "_a").T) @ getattr(self, r + "_b").T

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.part("down", F.silu(self.part("gate", x)) * self.part("up", x))


class Experts(torch.nn.Module):
    """Replaces transformers' MoE experts module and logs per-step routing
    to trained experts once per forward pass."""

    def __init__(self, layer_idx: int, bank, trained: dict[int, Trained]):
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.bank = bank
        self.trained = torch.nn.ModuleDict({str(e): m for e, m in sorted(trained.items())})
        self.off = False
        self.recorder: dict | None = None

    def _record_step(
        self,
        plan: dict[int, tuple[torch.Tensor, torch.Tensor]],
        w: torch.Tensor,
    ) -> None:
        rec = self.recorder
        if (
            rec is None
            or self.off
            or self.layer_idx in rec["seen_layers"]
            or any(m.plain for m in self.trained.values())
        ):
            return
        rec["seen_layers"].add(self.layer_idx)
        seq_len = int(rec["seq_len"])
        n_dom_seqs = int(rec["n_domain_seqs"])
        counted_from = int(rec["counted_from"])
        entries = rec["experts"]
        for e_str in self.trained:
            e = int(e_str)
            if e in plan:
                t, s = plan[e]
                ws = w[t, s].detach().double()
                seq_i = t // seq_len
                pos_i = t % seq_len
                is_dom = seq_i < n_dom_seqs
                is_cnt = pos_i >= counted_from
                dom_cnt = is_dom & is_cnt
                kl_cnt = (~is_dom) & is_cnt
                row = {
                    "domain_tokens": int(is_dom.sum().item()),
                    "domain_weight": float(ws[is_dom].sum().item()),
                    "domain_counted_tokens": int(dom_cnt.sum().item()),
                    "domain_counted_weight": float(ws[dom_cnt].sum().item()),
                    "kl_tokens": int((~is_dom).sum().item()),
                    "kl_weight": float(ws[~is_dom].sum().item()),
                    "kl_counted_tokens": int(kl_cnt.sum().item()),
                    "kl_counted_weight": float(ws[kl_cnt].sum().item()),
                }
            else:
                row = {
                    "domain_tokens": 0,
                    "domain_weight": 0.0,
                    "domain_counted_tokens": 0,
                    "domain_counted_weight": 0.0,
                    "kl_tokens": 0,
                    "kl_weight": 0.0,
                    "kl_counted_tokens": 0,
                    "kl_counted_weight": 0.0,
                }
            entries[f"{self.layer_idx}_{e}"] = row

    def forward(self, x: torch.Tensor, ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            order = ids.flatten().argsort(stable=True)
            es, n = ids.flatten()[order].unique_consecutive(return_counts=True)
            plan = {
                int(e): (p // ids.shape[1], p % ids.shape[1])
                for e, p in zip(es.tolist(), order.split(n.tolist()))
            }
            self._record_step(plan, w)
        mine = {} if self.off else self.trained
        frozen_plan = {e: p for e, p in plan.items() if str(e) not in mine}
        out = Frozen.apply(x, w, self.bank, frozen_plan)
        for e_str, m in mine.items():
            e = int(e_str)
            if e in plan:
                t, s = plan[e]
                out = out.index_add(0, t, m(x[t]) * w[t, s, None])
        return out


class RoutingRecorderMixin:
    """Context manager and helpers shared by the 35B Model and ToyModel."""

    @contextlib.contextmanager
    def record_routing(
        self, *, n_domain_seqs: int, seq_len: int, counted_from: int
    ):
        rec = {
            "n_domain_seqs": int(n_domain_seqs),
            "seq_len": int(seq_len),
            "counted_from": int(counted_from),
            "seen_layers": set(),
            "experts": {},
        }
        exp_mods = self._expert_modules()
        for em in exp_mods:
            em.recorder = rec
        try:
            yield rec["experts"]
        finally:
            for em in exp_mods:
                em.recorder = None

    @contextlib.contextmanager
    def served(self):
        exp_mods = self._expert_modules()
        for em in exp_mods:
            em.off = True
        try:
            with torch.no_grad():
                yield self
        finally:
            for em in exp_mods:
                em.off = False

    @contextlib.contextmanager
    def start(self):
        ts = [t for em in self._expert_modules() for t in em.trained.values()]
        for t in ts:
            t.plain = True
        try:
            with torch.no_grad():
                yield self
        finally:
            for t in ts:
                t.plain = False

    def adapter(self) -> dict[str, torch.Tensor]:
        return {
            k: v
            for k, v in self.state_dict().items()
            if k.endswith(("_a", "_b")) and ".trained." in k
        }

    def sizes(self) -> list[tuple[int, int, str, float]]:
        out = []
        for em in self._expert_modules():
            l = em.layer_idx
            for e_str, t in em.trained.items():
                for r in ROLES:
                    delta = getattr(t, r + "_b").detach() @ getattr(t, r + "_a").detach()
                    denom = float(getattr(t, r).norm().item()) or 1.0
                    out.append((l, int(e_str), r, float(delta.norm().item()) / denom))
        return out


def record_step_routing(
    m, *, n_domain_seqs: int, seq_len: int, counted_from: int
):
    """Module-level entrypoint into `m.record_routing(...)` so static call
    graphs (Orbit) track callers across modules unambiguously."""
    return m.record_routing(
        n_domain_seqs=n_domain_seqs,
        seq_len=seq_len,
        counted_from=counted_from,
    )


class PLETable(torch.nn.Module):
    """N-gram PLE embedding table decoded lazily from `ple_gguf`."""

    def __init__(self, ple_gguf: pathlib.Path):
        super().__init__()
        from gguf import GGUFReader

        ts = [x for x in GGUFReader(str(ple_gguf)).tensors if len(x.shape) == 2]
        if len(ts) != 1:
            raise RuntimeError(f"expected one 2D tensor in {ple_gguf}, got {len(ts)}")
        self.t = ts[0]
        self.weight = torch.empty(0)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        from gguf.quants import dequantize

        u, back = np.unique(ids.cpu().numpy(), return_inverse=True)
        v = dequantize(np.ascontiguousarray(self.t.data[u]), self.t.tensor_type)
        return torch.from_numpy(v[back.reshape(ids.shape)]).to(ids.device)


def _load_qwen4_config(orig_dir: pathlib.Path):
    from transformers.models.qwen4_moe.configuration_qwen4_moe import (
        Qwen4MoeTextConfig,
    )

    orig_dir = pathlib.Path(orig_dir)
    cfg_path = orig_dir / "config.json"
    if not cfg_path.is_file():
        orig_dir.mkdir(parents=True, exist_ok=True)
        cfg_path.write_bytes(_http_get(original_base_url() + "config.json"))
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    text_cfg = raw["text_config"] if "text_config" in raw else raw
    c = Qwen4MoeTextConfig(**text_cfg)
    c._attn_implementation = "eager"
    return c


def _fit_module(trunk: GGUFTrunk, module, names: dict[str, str], prefix: str, missing=(), change=None):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as QM

    own = module.state_dict()
    sd = {}
    norms = {
        f"{n}.weight"
        for n, m in module.named_modules()
        if isinstance(m, QM.Qwen4MoeTextRMSNorm)
    }
    for k, g in names.items():
        v = torch.from_numpy(trunk.dequant_tensor(prefix + g))
        sd[k] = (v - 1.0 if k in norms else v).reshape(own[k].shape)
    left = set(own) - set(sd) - set(missing)
    if left:
        raise RuntimeError(f"unloaded module parameters: {sorted(left)}")
    if change is not None:
        change(sd)
    module.load_state_dict(sd, strict=False)


def _unshuffle_linear_attn(sd: dict[str, torch.Tensor], cfg) -> None:
    k = cfg.linear_num_key_heads
    v = cfg.linear_num_value_heads
    d = cfg.linear_value_head_dim
    back = torch.arange(v).view(v // k, k).T.reshape(-1)
    rows = lambda x, n: x.reshape(v, n, *x.shape[1:])[back].reshape(x.shape)
    for n, per in (
        ("dt_bias", 1),
        ("A_log", 1),
        ("in_proj_a.weight", 1),
        ("in_proj_b.weight", 1),
        ("in_proj_z.weight", d),
    ):
        sd["linear_attn." + n] = rows(sd["linear_attn." + n], per)
    sd["linear_attn.A_log"] = torch.log(-sd["linear_attn.A_log"])
    o = sd["linear_attn.out_proj.weight"]
    at = 2 * k * cfg.linear_key_head_dim
    sd["linear_attn.out_proj.weight"] = rows(o.T, d).T.contiguous()
    for n in ("in_proj_qkv.weight", "conv1d.weight"):
        x = sd["linear_attn." + n]
        sd["linear_attn." + n] = torch.cat([x[:at], rows(x[at:], d)])


def _build_decoder_layer(cfg, trunk: GGUFTrunk, ple_gguf: pathlib.Path, l: int):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as QM

    with torch.device("meta"):
        m = QM.Qwen4MoeTextDecoderLayer(cfg, l)
    has_table = m.ple is not None
    buffers = {}
    if has_table:
        del m.ple.ple_embedding.ngram_embedding
        m.ple.ple_embedding.ngram_embedding = PLETable(ple_gguf)
        p = m.ple.ple_embedding
        buffers = {
            "layer_multipliers": QM._build_layer_multipliers(
                p.unigram_vocab_size, p.ngram_size, p.ple_layer_index, p.seed
            ),
            "ngram_heads_vocab_sizes": torch.tensor(p.head_vocab_sizes),
            "ngram_heads_offsets": torch.tensor(p.head_offsets),
        }
    m.mlp.experts = torch.nn.Identity()
    m = m.to_empty(device="cpu")
    if has_table:
        for bk, bv in buffers.items():
            setattr(m.ple.ple_embedding, bk, torch.nn.Buffer(bv))
        m.ple.ple_embedding.ngram_embedding = PLETable(ple_gguf)
    full = cfg.layer_types[l] != "linear_attention"
    names = BOTH_MAP | (FULL_MAP if full else LINEAR_MAP) | (PLE_MAP if has_table else {})
    miss = {k for k in m.state_dict() if "ple_embedding" in k} | (
        {"self_attn.indexer.index_qk_proj.weight"} if full else set()
    )
    _fit_module(
        trunk,
        m,
        names,
        f"blk.{l}.",
        miss,
        None if full else lambda sd: _unshuffle_linear_attn(sd, cfg),
    )
    if full:
        qk = np.concatenate(
            [trunk.dequant_tensor(f"blk.{l}.indexer.{x}_proj.weight") for x in "qk"]
        )
        m.self_attn.indexer.index_qk_proj.weight.data.copy_(torch.from_numpy(qk))
    return m.eval()


class Model(RoutingRecorderMixin, torch.nn.Module):
    """The 40-layer served Qwen4-35B-A3B model with selected experts trainable."""

    def __init__(
        self,
        dev: str | torch.device,
        *,
        trunk_gguf: pathlib.Path,
        ple_gguf: pathlib.Path,
        orig_dir: pathlib.Path,
        train: list[tuple[int, int]] = (),
        rank: int = 8,
        seed: int = 0,
        layers: int | None = None,
    ):
        super().__init__()
        from transformers.models.qwen4_moe import modeling_qwen4_moe as QM

        self.QM = QM
        self.cfg = _load_qwen4_config(orig_dir)
        self.dev = dev
        gen = torch.Generator().manual_seed(int(seed))
        trunk = GGUFTrunk(trunk_gguf)
        M = common.S["model"]
        n_exp, hid, ffn = M["experts"], M["hidden"], M["expert_hidden"]

        self.embed = torch.from_numpy(trunk.dequant_tensor("token_embd.weight"))
        self.layers = torch.nn.ModuleList()
        n_layers = self.cfg.num_hidden_layers if layers is None else int(layers)
        max_gap = float(common.S["original"]["max_gap"])
        for l in range(n_layers):
            m = _build_decoder_layer(self.cfg, trunk, ple_gguf, l).requires_grad_(False).to(dev)
            bank = Bank(
                trunk, l, dev, num_experts=n_exp, hidden=hid, ffn=ffn
            )
            tr = {}
            for k, e in train:
                if int(k) == l:
                    ei = int(e)
                    orig_w = load_original_expert(
                        orig_dir,
                        l,
                        ei,
                        num_experts=n_exp,
                        hidden=hid,
                        ffn=ffn,
                    )
                    check_original_expert_gap(
                        orig_w,
                        bank.decode_one(ei),
                        layer=l,
                        expert=ei,
                        max_gap=max_gap,
                    )
                    tr[ei] = Trained(orig_w, rank, dev, gen)
            m.mlp.experts = Experts(l, bank, tr)
            self.layers.append(m)
        self.rotary = QM.Qwen4MoeTextRotaryEmbedding(self.cfg).to(dev)
        with torch.device("meta"):
            mixer = QM.Qwen4MoeTextGatedResidual(self.cfg, use_combine=False)
        mixer = mixer.to_empty(device="cpu")
        _fit_module(trunk, mixer, MIXER_MAP, "")
        self.mixer = mixer.requires_grad_(False).to(dev)
        self.head = torch.from_numpy(trunk.dequant_tensor("output.weight")).to(dev)

    def _expert_modules(self) -> list[Experts]:
        return [m.mlp.experts for m in self.layers]

    def states(self, ids: torch.Tensor) -> torch.Tensor:
        ids = torch.as_tensor(ids, dtype=torch.long)
        h = self.embed[ids.cpu()].to(self.dev)
        pos = self.rotary(
            h,
            torch.arange(ids.shape[1], device=self.dev)
            .view(1, 1, -1)
            .expand(3, len(ids), -1),
        )
        mask = self.QM.create_compression_mask(
            config=self.cfg, inputs_embeds=h, attention_mask=None, cache=None
        )
        h = h.repeat(1, 1, self.cfg.hc_count)
        ids_dev = ids.to(self.dev)
        grad = torch.is_grad_enabled() and any(
            p.requires_grad for p in self.parameters()
        )
        for m in self.layers:
            f = functools.partial(
                m,
                position_embeddings=pos,
                attention_mask=mask,
                conv_mask=None,
                cache=None,
                ple_input_ids=ids_dev,
            )
            use_ckpt = grad and (
                h.requires_grad or any(p.requires_grad for p in m.parameters())
            )
            h = checkpoint(f, h, use_reentrant=False) if use_ckpt else f(h)
        return h

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return self.mixer(h) @ self.head.T


class _ToyLayer(torch.nn.Module):
    def __init__(
        self,
        layer_idx: int,
        hidden: int,
        ffn: int,
        num_experts: int,
        top_k: int,
        trained: dict[int, Trained],
        gen: torch.Generator,
    ):
        super().__init__()
        self.top_k = top_k
        self.gate = torch.nn.Linear(hidden, num_experts, bias=False)
        with torch.no_grad():
            self.gate.weight.copy_(
                torch.randn(num_experts, hidden, generator=gen) * 0.2
            )
        self.gate.requires_grad_(False)
        bank_w = {
            "gate": torch.randn(num_experts, ffn, hidden, generator=gen) * 0.1,
            "up": torch.randn(num_experts, ffn, hidden, generator=gen) * 0.1,
            "down": torch.randn(num_experts, hidden, ffn, generator=gen) * 0.1,
        }
        self.mlp = torch.nn.Module()
        self.mlp.experts = Experts(layer_idx, DenseBank(bank_w), trained)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, S, H = h.shape
        flat = h.reshape(B * S, H)
        scores = torch.softmax(self.gate(flat), dim=-1)
        top_w, top_ids = torch.topk(scores, k=self.top_k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True)
        out = self.mlp.experts(flat, top_ids, top_w)
        return h + out.view(B, S, H)


class ToyModel(RoutingRecorderMixin, torch.nn.Module):
    """Tiny CPU MoE model exercising the exact `Experts`, `Trained`, `Frozen`,
    gradient checkpointing and per-step token logging paths in unit tests."""

    def __init__(
        self,
        *,
        vocab_size: int = 64,
        hidden: int = 16,
        ffn: int = 24,
        layers: int = 2,
        num_experts: int = 8,
        top_k: int = 2,
        train: list[tuple[int, int]] = (),
        rank: int = 4,
        seed: int = 0,
    ):
        super().__init__()
        self.dev = "cpu"
        gen = torch.Generator().manual_seed(int(seed))
        self.embed = torch.randn(vocab_size, hidden, generator=gen) * 0.2
        self.layers = torch.nn.ModuleList()
        for l in range(layers):
            tr = {}
            for k, e in train:
                if int(k) == l:
                    orig = {
                        "gate": (torch.randn(ffn, hidden, generator=gen) * 0.15).numpy(),
                        "up": (torch.randn(ffn, hidden, generator=gen) * 0.15).numpy(),
                        "down": (torch.randn(hidden, ffn, generator=gen) * 0.15).numpy(),
                    }
                    tr[int(e)] = Trained(orig, rank, "cpu", gen)
            self.layers.append(_ToyLayer(l, hidden, ffn, num_experts, top_k, tr, gen))
        self.head = torch.randn(vocab_size, hidden, generator=gen) * 0.2

    def _expert_modules(self) -> list[Experts]:
        return [m.mlp.experts for m in self.layers]

    def states(self, ids: torch.Tensor) -> torch.Tensor:
        ids = torch.as_tensor(ids, dtype=torch.long)
        h = self.embed[ids]
        grad = torch.is_grad_enabled() and any(
            p.requires_grad for p in self.parameters()
        )
        for m in self.layers:
            use_ckpt = grad and (
                h.requires_grad or any(p.requires_grad for p in m.parameters())
            )
            h = checkpoint(m, h, use_reentrant=False) if use_ckpt else m(h)
        return h

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return h @ self.head.T
