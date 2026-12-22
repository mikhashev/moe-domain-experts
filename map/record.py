"""Turn one window's routing into the record of map/PREREG.md, "What is recorded per window" (record schema 4).

    python record.py TOKENIZER.json WINDOWS.jsonl DUMP.bin ROUTED OUT.npz [--common COMMON.json]

WINDOWS.jsonl lists the windows of one engine run in the order they were sent (windows.py output); DUMP.bin is that run's
dump; ROUTED is the number of routed positions per window. Counted positions are 256 .. ROUTED - 1 of each window, and
routed position p is taken to route input token p (the calibration checks this mapping).

For each window and each mask (all, no_digit, letter, common): n = eligible counted positions; hits[l, e] = positions whose
top 8 contain expert e of layer l; weight[l, e] = sum of its router weights there, as integers in units of 2**-24 so that
merging is exact; each weight is rounded to that unit before it is summed. Token predicates work on the token's own bytes decoded as UTF-8 (undecodable bytes dropped):
no_digit = no character with str.isdigit(); letter = some character with str.isalpha(). Special tokens are never
eligible. Without --common the common mask is left out (n = -1).
"""
import argparse
import json

import numpy as np

import sys as _sys
_sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))   # works under python -I too
import dump  # noqa: E402

FIRST_COUNTED = 256
MASKS = ("all", "no_digit", "letter", "common")
UNIT = 2 ** -24


def byte_decoder():
    """the inverse of the GPT-2 byte-level alphabet the tokenizer's pieces are written in"""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def token_flags(tok_path):
    """-> (no_digit, letter, special): bool arrays over the vocabulary"""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tok_path)
    size = tok.get_vocab_size(with_added_tokens=True)
    dec = byte_decoder()
    special = np.zeros(size, bool)
    with open(tok_path, encoding="utf-8") as f:
        added = json.load(f).get("added_tokens", [])
    for t in added:
        if t.get("special") and t["id"] < size:
            special[t["id"]] = True
    no_digit, letter = np.zeros(size, bool), np.zeros(size, bool)
    for i in range(size):
        no_digit[i], letter[i] = classify_piece(tok.id_to_token(i) or "", dec)
    return no_digit, letter, special


def classify_piece(piece, dec):
    """a vocabulary piece in the byte-level alphabet -> (no_digit, letter): the piece's bytes decoded as UTF-8, undecodable
    bytes dropped; a piece outside the alphabet (an added token) is read as it is"""
    text = bytes(dec[c] for c in piece).decode("utf-8", errors="ignore") if all(c in dec for c in piece) else piece
    return (not any(c.isdigit() for c in text)), any(c.isalpha() for c in text)


def window_record(ids_window, routed_ids, routed_w, flags, common):
    """routed_ids, routed_w: [layers, routed, 8] for this window -> n [4], hits [4, layers, 256], weight [4, layers, 256]"""
    no_digit, letter, special = flags
    layers, routed, _ = routed_ids.shape
    toks = np.asarray(ids_window[:routed])
    counted = np.zeros(routed, bool)
    counted[FIRST_COUNTED:] = True
    counted &= ~special[toks]
    masks = [counted, counted & no_digit[toks], counted & letter[toks],
             counted & np.isin(toks, common) if common is not None else None]
    n = np.full(4, -1, np.int64)
    hits = np.zeros((4, layers, dump.EXPERTS), np.uint32)
    weight = np.zeros((4, layers, dump.EXPERTS), np.uint64)
    wq = np.rint(routed_w.astype(np.float64) / UNIT).astype(np.uint64)
    for k, m in enumerate(masks):
        if m is None:
            continue
        n[k] = int(m.sum())
        for l in range(layers):
            e = routed_ids[l, m].reshape(-1).astype(np.int64)
            hits[k, l] = np.bincount(e, minlength=dump.EXPERTS)
            weight[k, l] = np.bincount(e, weights=wq[l, m].reshape(-1).astype(np.float64), minlength=dump.EXPERTS).astype(np.uint64)
        assert (hits[k].sum(1) == dump.K * n[k]).all(), "hits of a layer must sum to 8 x n"
    return n, hits, weight


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tokenizer"), ap.add_argument("windows"), ap.add_argument("dump"), ap.add_argument("routed", type=int), ap.add_argument("out")
    ap.add_argument("--common")
    ap.add_argument("--layers", type=int, default=40)
    a = ap.parse_args()
    with open(a.windows, encoding="utf-8") as f:
        wins = [json.loads(x) for x in f]
    if a.routed <= FIRST_COUNTED:
        raise SystemExit(f"routed {a.routed}: no counted position (they start at {FIRST_COUNTED})")
    if any(len(w["ids"]) < a.routed for w in wins):
        raise SystemExit(f"a window is shorter than {a.routed} tokens")
    ids, w = dump.parse(a.dump, a.layers, a.routed * len(wins))
    flags = token_flags(a.tokenizer)
    common = np.asarray(json.load(open(a.common))["ids"]) if a.common else None
    out = {"n": [], "hits": [], "weight": []}
    for k, win in enumerate(wins):
        sl = slice(k * a.routed, (k + 1) * a.routed)
        n, h, wt = window_record(win["ids"], ids[:, sl], w[:, sl], flags, common)
        out["n"].append(n), out["hits"].append(h), out["weight"].append(wt)
    np.savez_compressed(a.out, schema=4, masks=np.array(MASKS), ids_sha256=np.array([x["ids_sha256"] for x in wins]),
                        n=np.array(out["n"]), hits=np.array(out["hits"]), weight=np.array(out["weight"]))
    print(f"{a.out}: {len(wins)} windows, n per mask of the first {out['n'][0].tolist()}")


if __name__ == "__main__":
    main()
