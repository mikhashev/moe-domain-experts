"""Read the five calibration runs of map/calibration.md and print the acceptance table.

    python calibrate.py CALIB_DIR TOKENIZER.json      (CALIB_DIR holds windows.jsonl and run1 .. run5)
"""
import hashlib
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dump      # noqa: E402
import record    # noqa: E402

LAYERS = 40


def runjson(d):
    return json.loads((d / "run.json").read_text(encoding="utf-8"))


def main(calib, tok):
    c = pathlib.Path(calib)
    with open(c / "windows.jsonl", encoding="utf-8") as f:
        wins = [json.loads(x) for x in f]
    n, routed = len(wins), len(wins[0]["ids"]) - 1
    lines = []
    say = lambda s: (print(s), lines.append(s))
    for k in range(1, 6):
        r = runjson(c / f"run{k}")
        say(f"run {k}: ok {r['ok']}, starts {len(r['runs'])}, load {sum(x['load_seconds'] for x in r['runs']):.1f} s, "
            f"per window {np.mean([q['seconds'] for x in r['runs'] for q in x['requests']]):.3f} s, exit {[x['exit'] for x in r['runs']]}")
    ids1, w1 = dump.parse(c / "run1/dump.bin", LAYERS, routed * n)
    say(f"run 1: dump parses, {LAYERS} layers x {routed} positions x {n} windows, weight sums {w1.sum(2).min():.6f}..{w1.sum(2).max():.6f}")
    same = True
    for k in range(n):
        ids2, w2 = dump.parse(c / f"run2/dump.{k}.bin", LAYERS, routed)
        sl = slice(k * routed, (k + 1) * routed)
        same &= np.array_equal(ids1[:, sl], ids2) and np.array_equal(w1[:, sl], w2)
    say(f"run 1 against run 2 (one start for all against one per window): {'identical ids and weights' if same else 'DIFFERENT'} -> production uses {'one start for all windows' if same else 'one start per window'}")
    b1, b3 = (c / "run1/dump.bin").read_bytes(), (c / "run3/dump.bin").read_bytes()
    say(f"run 3 against run 1 (dump with --gen 16 and first logits): {'byte-identical' if b1 == b3 else 'DIFFERENT'}")
    r3, r4 = runjson(c / "run3"), runjson(c / "run4")
    t3 = [q["tokens"] for x in r3["runs"] for q in x["requests"]]
    t4 = [q["tokens"] for x in r4["runs"] for q in x["requests"]]
    for k in range(n):
        a = np.fromfile(c / f"run3/first.{k}", np.float32)
        b = np.fromfile(c / f"run4/first.{k}", np.float32)
        say(f"window {k}: with against without the dump: logits max |diff| {np.abs(a - b).max():.6g}, same argmax {int(a.argmax()) == int(b.argmax())}, "
            f"16 tokens same {t3[k] == t4[k]}")
    ids5, w5 = dump.parse(c / "run5/dump.bin", LAYERS, routed * n)
    s1, s5 = np.sort(ids1.astype(int), 2), np.sort(ids5.astype(int), 2)
    differ = (s1 != s5).any(2).mean(1)
    say(f"run 1 against run 5 (release binary against our build of the tag): ids {'identical' if np.array_equal(ids1, ids5) else 'differ'}, weights {'identical' if np.array_equal(w1, w5) else 'differ'}; "
        f"share of positions whose set of 8 differs, by layer: max {differ.max():.4f}, mean {differ.mean():.4f}")
    flags = record.token_flags(tok)
    for k in range(n):
        sl = slice(k * routed, (k + 1) * routed)
        nn, hits, _ = record.window_record(wins[k]["ids"], ids1[:, sl], w1[:, sl], flags, None)
        assert (hits[:3].sum(2) == 8 * nn[:3, None]).all()
    say(f"record.py on run 1: hits sum to 8 x n in every layer and mask, all {n} windows; n of window 0 per mask (all, no_digit, letter): {nn[:3].tolist() if n == 1 else record.window_record(wins[0]['ids'], ids1[:, :routed], w1[:, :routed], flags, None)[0][:3].tolist()}")
    (c / "calibration_result.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
