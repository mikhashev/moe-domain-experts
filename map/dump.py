"""Read a Strata routing dump (STRATA_DBG_FEAT) under the contract of map/PREREG.md, "The dump contract".

A record: four little-endian int32 (layer, position, chunk length T, has_hidden), T*8 uint16 expert ids, T*8 bf16 weights,
and, only if has_hidden, T*hidden bf16 router inputs. The contract wants has_hidden = 0.

    python dump.py DUMP.bin LAYERS ROUTED     checks the file, prints a summary; exit 1 on any breach

parse(path, layers, routed) returns (ids, weights): uint16 [layers, routed, 8] and float32 [layers, routed, 8], or raises
DumpError naming the first breach. `routed` is the number of routed positions the whole engine run must cover per layer
(windows in the run x routed positions per window).
"""
import struct
import sys

import numpy as np

K = 8
EXPERTS = 256
HEADER = struct.Struct("<4i")
WEIGHT_SUM_TOLERANCE = 0.004   # bf16 rounds each of the eight weights to within 2**-8 of its value, relatively


class DumpError(ValueError):
    pass


def bf16_to_f32(a):
    return (a.astype(np.uint32) << 16).view(np.float32)


def parse(path, layers, routed):
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError as e:
        raise DumpError(f"cannot read the dump: {e}")
    if not data:
        raise DumpError("the dump is empty")
    ids = np.zeros((layers, routed, K), np.uint16)
    w = np.zeros((layers, routed, K), np.float32)
    seen = np.zeros((layers, routed), bool)
    at = 0
    while at < len(data):
        if at + HEADER.size > len(data):
            raise DumpError(f"a header is cut at byte {at}")
        l, pos, t, hidden = HEADER.unpack_from(data, at)
        at += HEADER.size
        if hidden != 0:
            raise DumpError(f"record at byte {at - HEADER.size}: has_hidden = {hidden}, the router input was dumped")
        if not 0 <= l < layers:
            raise DumpError(f"record at byte {at - HEADER.size}: layer {l} outside 0..{layers - 1}")
        if t <= 0 or pos < 0 or pos + t > routed:
            raise DumpError(f"record at byte {at - HEADER.size}: positions {pos}..{pos + t - 1} outside 0..{routed - 1}")
        need = t * K * 2 * 2
        if at + need > len(data):
            raise DumpError(f"record at byte {at - HEADER.size} is cut: {len(data) - at} of {need} bytes")
        rid = np.frombuffer(data, "<u2", t * K, at).reshape(t, K)
        rw = bf16_to_f32(np.frombuffer(data, "<u2", t * K, at + t * K * 2)).reshape(t, K)
        at += need
        if seen[l, pos:pos + t].any():
            raise DumpError(f"layer {l}: a position in {pos}..{pos + t - 1} is written twice")
        if (rid >= EXPERTS).any():
            raise DumpError(f"layer {l}, positions {pos}..: an expert id of {int(rid.max())}, the model has {EXPERTS}")
        if any(len(set(r)) != K for r in rid.tolist()):
            raise DumpError(f"layer {l}, positions {pos}..: a position without {K} distinct experts")
        if not np.isfinite(rw).all() or (rw < 0).any():
            raise DumpError(f"layer {l}, positions {pos}..: a weight that is not finite or is negative")
        s = rw.astype(np.float64).sum(1)
        if (np.abs(s - 1) > WEIGHT_SUM_TOLERANCE).any():
            raise DumpError(f"layer {l}, positions {pos}..: weights sum to {float(s[np.abs(s - 1).argmax()]):.6f}, not 1 within {WEIGHT_SUM_TOLERANCE}")
        ids[l, pos:pos + t], w[l, pos:pos + t], seen[l, pos:pos + t] = rid, rw, True
    if not seen.all():
        l, p = np.argwhere(~seen)[0]
        raise DumpError(f"layer {l}: position {p} is missing ({int((~seen).sum())} missing in all)")
    return ids, w


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    try:
        ids, w = parse(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
    except DumpError as e:
        raise SystemExit(f"FAIL: {e}")
    s = w.astype(np.float64).sum(2)
    print(f"OK: {ids.shape[0]} layers x {ids.shape[1]} positions, weight sums {s.min():.6f}..{s.max():.6f}")
