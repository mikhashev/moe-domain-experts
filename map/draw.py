"""The draw (map/PREREG.md, "Choosing the articles", step 4, and "Changes after the stage 1 freeze", item 13).

    python draw.py GROUPS.json SEED [--out draw.json]

Within each domain the groups are ordered by sha256("<seed>:<domain>:<page_id of the representative>") read as a hex
number, ascending; the first 12 become discovery, the next 16 validation, the next 16 test, and the rest are not used
in v1. Standard library only, so anyone can repeat it. Writes the order, the key of every group and the split, with the
sha256 of GROUPS.json and the seed.
"""
import argparse
import hashlib
import json
import pathlib

SPLITS = (("discovery", 12), ("validation", 16), ("test", 16))


def key(seed, domain, rep):
    return hashlib.sha256(f"{seed}:{domain}:{rep}".encode("ascii")).hexdigest()


def draw(groups, seed):
    need = sum(n for _, n in SPLITS)
    out = {}
    for d in dict.fromkeys(g["domain"] for g in groups):
        gs = sorted((g for g in groups if g["domain"] == d), key=lambda g: key(seed, d, g["representative"]))
        if len(gs) < need:
            raise SystemExit(f"{d}: {len(gs)} groups, the draw needs {need}")
        rows, i = [], 0
        for split, n in SPLITS:
            for g in gs[i:i + n]:
                rows.append({"split": split, "group": g["id"], "representative": g["representative"], "title": g["title"],
                             "key": key(seed, d, g["representative"])})
            i += n
        rows += [{"split": "unused", "group": g["id"], "representative": g["representative"], "title": g["title"],
                  "key": key(seed, d, g["representative"])} for g in gs[i:]]
        out[d] = rows
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("groups")
    ap.add_argument("seed")
    ap.add_argument("--out", default="draw.json")
    a = ap.parse_args()
    raw = pathlib.Path(a.groups).read_bytes()
    result = draw(json.loads(raw)["groups"], a.seed)
    pathlib.Path(a.out).write_text(json.dumps({"seed": a.seed, "groups_sha256": hashlib.sha256(raw).hexdigest(),
                                               "rule": "sha256('<seed>:<domain>:<representative page_id>') ascending; 12 / 16 / 16",
                                               "draw": result}, ensure_ascii=False, indent=1), encoding="utf-8")
    for d, rows in result.items():
        print(d, {s: sum(r["split"] == s for r in rows) for s in ("discovery", "validation", "test", "unused")})
    print("->", a.out)


if __name__ == "__main__":
    main()
