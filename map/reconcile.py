"""Put the reviewers' labels side by side for the maintainer's decisions (map/PREREG.md, "Choosing the articles", step 3).

    python reconcile.py QUERY_DIR REVIEWER=FILE[,FILE...] [REVIEWER=FILE[,FILE...] ...]

e.g. anti=labels_anti.csv zcode=labels_zcode_3domains.csv,labels_zcode_clinical_79.csv cc=labels_cc_3domains.csv,labels_cc_clinical.csv

A reviewer may have several files (one per part of the work) and may leave a candidate out (no row, or an empty label).
Writes QUERY_DIR/reconcile.md: the sha256 of every file read; per domain, every candidate on which the reviewers who
labelled it do not all agree, or that not every reviewer labelled, with each label and reason; the count of the
unanimous ones; and the leakage joins proposed in `retells` by any reviewer, closed transitively, each with who proposed
which edge. Writes QUERY_DIR/decisions_template.csv: one row per candidate to decide, for the maintainer.
Decides nothing itself.
"""
import csv
import hashlib
import html
import json
import pathlib
import sys
from collections import defaultdict


def main(qdir, specs):
    q = pathlib.Path(qdir)
    cands = [json.loads(x) for x in (q / "candidates.jsonl").read_text(encoding="utf-8").splitlines()]
    byid = {c["page_id"]: c for c in cands}
    labels, hashes, edges = defaultdict(dict), [], defaultdict(set)
    reviewers = [s.split("=", 1)[0] for s in specs]
    for spec in specs:
        who, files = spec.split("=", 1)
        for name in files.split(","):
            p = q / name
            hashes.append((who, name, hashlib.sha256(p.read_bytes()).hexdigest()))
            for r in csv.DictReader(open(p, encoding="utf-8")):
                pid = int(r["page_id"])
                if pid not in byid:
                    raise SystemExit(f"{name}: page_id {pid} is not a candidate")
                if r["label"].strip():
                    if who in labels[pid]:
                        raise SystemExit(f"{who} labels {pid} twice")
                    labels[pid][who] = (r["label"].strip(), r["reason"].strip())
                for t in r["retells"].split():
                    if int(t) not in byid or int(t) == pid:
                        raise SystemExit(f"{name}: page_id {pid} retells {t}, not another candidate")
                    a, b = sorted((pid, int(t)))
                    edges[(a, b)].add(who)
    out = ["# Labels side by side", "", "Files read:", ""] + [f"- {w}: `{n}` sha256 `{h}`" for w, n, h in hashes] + [""]
    todo = []
    for d in dict.fromkeys(c["domain"] for c in cands):
        rows = [c for c in cands if c["domain"] == d]
        split = [c for c in rows if len({v[0] for v in labels[c["page_id"]].values()}) != 1 or len(labels[c["page_id"]]) < len(reviewers)]
        agreed = defaultdict(int)
        for c in rows:
            if c not in split:
                agreed[next(iter(labels[c["page_id"]].values()))[0]] += 1
        out += [f"## {d}: {len(rows) - len(split)} unanimous ({', '.join(f'{k} {v}' for k, v in sorted(agreed.items()))}), {len(split)} to decide", ""]
        for c in split:
            out += [f"**{c['page_id']} [{html.unescape(c['title'])}]({c['url']})**", ""]
            for w in reviewers:
                lab, why = labels[c["page_id"]].get(w, ("—", "not labelled"))
                out.append(f"- {w}: **{lab}** · {why}")
            out.append("")
            todo.append(c)
    # leakage groups: transitive closure of all proposed edges
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in edges:
        parent[find(a)] = find(b)
    groups = defaultdict(list)
    for x in parent:
        groups[find(x)].append(x)
    out += ["## Proposed leakage joins", ""]
    for g in sorted((sorted(v) for v in groups.values()), key=lambda v: v[0]):
        doms = sorted({byid[x]["domain"] for x in g})
        names = ", ".join(f"{x} {html.unescape(byid[x]['title'])} ({byid[x]['domain']})" for x in g)
        out.append(f"- group {names}" + (" — **spans two domains: border**" if len(doms) > 1 else ""))
        for (a, b), who in sorted(edges.items()):
            if a in g:
                out.append(f"  - {a}–{b}: proposed by {', '.join(sorted(who))}")
    (q / "reconcile.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    with open(q / "decisions_template.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["domain", "page_id", "title", *reviewers, "decision", "note"])
        for c in todo:
            w.writerow([c["domain"], c["page_id"], html.unescape(c["title"]),
                        *[labels[c["page_id"]].get(r, ("",))[0] for r in reviewers], "", ""])
    print(f"{len(todo)} to decide, {len(groups)} proposed groups -> {q / 'reconcile.md'}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2:])
