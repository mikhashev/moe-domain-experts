"""The token list of the `common` mask (map/PREREG.md, "What is recorded per window"): the 1,000 most frequent
non-special token ids over the counted positions of all four domains' discovery windows, ties by token id. Text only,
computed before the first routing window is run.

    python common.py TOKENIZER.json WINDOWS.jsonl DRAW.json [--out common.json]

Counted positions are FIRST_COUNTED .. ROUTED-1 of each window's ids, as record.py counts them; the split of each window
is read from draw.py's draw.json. Writes {"ids": [...], "count_of_ids": [...], "windows": n, "positions": n, ...}.
"""
import argparse
import hashlib
import json
import pathlib
import sys
from collections import Counter

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from record import FIRST_COUNTED   # noqa: E402

ROUTED = 1023
SIZE = 1000


def special_ids(tok_path):
    added = json.loads(pathlib.Path(tok_path).read_text(encoding="utf-8")).get("added_tokens", [])
    return {t["id"] for t in added if t.get("special")}


def common(windows, special, size=SIZE):
    c = Counter()
    for w in windows:
        c.update(t for t in w["ids"][FIRST_COUNTED:ROUTED] if t not in special)
    ranked = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:size]
    return [t for t, _ in ranked], [n for _, n in ranked], sum(c.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tokenizer")
    ap.add_argument("windows")
    ap.add_argument("draw")
    ap.add_argument("--out", default="common.json")
    a = ap.parse_args()
    drawn = json.loads(pathlib.Path(a.draw).read_text(encoding="utf-8"))["draw"]
    split = {r["representative"]: r["split"] for rows in drawn.values() for r in rows}
    wins = [json.loads(x) for x in pathlib.Path(a.windows).read_text(encoding="utf-8").splitlines()]
    disc = [w for w in wins if split[w["page_id"]] == "discovery"]
    ids, counts, positions = common(disc, special_ids(a.tokenizer))
    if len(ids) < SIZE:
        raise SystemExit(f"only {len(ids)} distinct tokens")
    out = {"mask": "common", "rule": f"the {SIZE} most frequent non-special token ids over positions {FIRST_COUNTED}..{ROUTED - 1} "
                                     "of all discovery windows, ties by token id",
           "windows": len(disc), "positions": positions,
           "tokenizer_sha256": hashlib.sha256(pathlib.Path(a.tokenizer).read_bytes()).hexdigest(),
           "draw_sha256": hashlib.sha256(pathlib.Path(a.draw).read_bytes()).hexdigest(),
           "windows_sha256": hashlib.sha256(pathlib.Path(a.windows).read_bytes()).hexdigest(),
           "ids": ids, "count_of_ids": counts}
    pathlib.Path(a.out).write_text(json.dumps(out), encoding="utf-8")
    print(f"{len(disc)} discovery windows, {positions} counted positions, {len(ids)} ids -> {a.out} "
          f"sha256 {hashlib.sha256(pathlib.Path(a.out).read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
