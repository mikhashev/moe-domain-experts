"""Fix the leakage groups and their representatives from the maintainer's decisions (map/PREREG.md, "Units" and
"Choosing the articles", step 4).

    python groups.py QUERY_DIR --decisions DECISIONS.csv REVIEWER=FILE[,FILE...] [REVIEWER=FILE[,FILE...] ...]
                             [--min-reviewers N] [--undecided majority] [--links LINKS.csv] [--exclude 12,34]
                             [--min 44] [--out groups.json]

e.g. python groups.py . --decisions decisions_template.csv --undecided majority \
        anti=labels_anti.csv zcode=labels_zcode_3domains.csv,labels_zcode_clinical_79.csv \
        cc=labels_cc_3domains.csv,labels_cc_clinical.csv

The steps are the ones PREREG fixes, in its order; the order matters, because a component whose smallest page_id is
not eligible still has a group and a representative.

1. Every candidate's final label: the maintainer's decision where decisions.csv has one (a row may name any
   candidate, a unanimous one too); else the label all reviewers gave; else --undecided: error (the default) refuses
   the candidate, majority takes the label most reviewers gave (a tie is refused). A candidate nobody labelled and
   nobody decided is refused.
2. Eligible: final label in, and not in --exclude (failed a later check).
3. The graph, over all candidates of all domains before any is dropped: two candidates are proposed a join when at
   least --min-reviewers reviewers list one in the other's `retells`; a join stands unless LINKS.csv separates it, and
   LINKS.csv may join a pair nobody proposed. Closed transitively.
4. A component that spans two domains is excluded as border, whatever its labels.
5. A component with at least one eligible article is a group; its representative is the eligible article with the
   smallest page_id. The component's other articles are recorded: they are what bridges.

decisions.csv is reconcile.py's decisions_template.csv with `decision` filled in (in, out, border) and a `note`.
LINKS.csv is `a,b,decision,reason` with decision join or separate.

Writes QUERY_DIR/groups.json: the sha256 of every file read, the rule and its arguments, every candidate's final
label and where it comes from, every proposed or adjudicated link with who proposed it and on what basis it stands
or falls, every component, the groups with their representatives, and the count per domain. Says which domains are
under --min and exits 1 for them. Does not draw.
"""
import argparse
import csv
import hashlib
import html
import json
import pathlib
import sys
from collections import Counter, defaultdict

RULE_VERSION = "groups-1"
LABELS = {"in", "out", "border"}
SPLIT = (12, 16, 16)                 # PREREG.md, "Units": discovery, validation, test


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def as_read(title):
    """A title as a reader sees it: entities decoded, one run of white space."""
    return " ".join(html.unescape(str(title)).split())


def read_candidates(q):
    cands = [json.loads(x) for x in (q / "candidates.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    byid = {}
    for c in cands:
        if c["page_id"] in byid:
            raise SystemExit(f"candidates.jsonl: page_id {c['page_id']} twice")
        byid[c["page_id"]] = c
    return cands, byid


def read_labels(q, specs, byid):
    """labels[page_id][reviewer], links[(a, b)] = the reviewers who proposed it, the files read, the reviewers."""
    labels, links, files, reviewers = defaultdict(dict), defaultdict(set), [], []
    for spec in specs:
        who, names = spec.split("=", 1)
        if who in reviewers:
            raise SystemExit(f"reviewer {who} given twice: give a reviewer's files as one {who}=FILE,FILE")
        reviewers.append(who)
        seen = set()
        for name in names.split(","):
            files.append({"role": "labels", "reviewer": who, "name": name, "sha256": sha256(q / name)})
            for r in rows(q / name):
                pid = int(r["page_id"])
                if pid not in byid:
                    raise SystemExit(f"{name}: page_id {pid} is not a candidate")
                if pid in seen:
                    raise SystemExit(f"{name}: {who} gives page_id {pid} twice")
                seen.add(pid)
                if r.get("domain") and r["domain"] != byid[pid]["domain"]:
                    raise SystemExit(f"{name}: page_id {pid} is in domain {byid[pid]['domain']}, not {r['domain']}")
                if r.get("title") and as_read(r["title"]) != as_read(byid[pid]["title"]):
                    raise SystemExit(f"{name}: page_id {pid} has another title than candidates.jsonl")
                label = (r.get("label") or "").strip()
                if label:
                    if label not in LABELS:
                        raise SystemExit(f"{name}: page_id {pid} has label {label!r}, not one of {sorted(LABELS)}")
                    labels[pid][who] = label
                for t in (r.get("retells") or "").split():
                    other = int(t)
                    if other not in byid:
                        raise SystemExit(f"{name}: page_id {pid} retells {other}, which is not a candidate")
                    if other != pid:
                        links[tuple(sorted((pid, other)))].add(who)
    return labels, links, files, reviewers


def read_decisions(path, byid):
    """decisions[page_id] = label, notes[page_id] = the maintainer's note."""
    decisions, notes = {}, {}
    for r in rows(path):
        pid = int(r["page_id"])
        if pid not in byid:
            raise SystemExit(f"{path}: page_id {pid} is not a candidate")
        if pid in decisions:
            raise SystemExit(f"{path}: page_id {pid} decided twice")
        if r.get("domain") and r["domain"] != byid[pid]["domain"]:
            raise SystemExit(f"{path}: page_id {pid} is in domain {byid[pid]['domain']}, not {r['domain']}")
        label = (r.get("decision") or "").strip()
        if label:
            if label not in LABELS:
                raise SystemExit(f"{path}: page_id {pid} is decided {label!r}, not one of {sorted(LABELS)}")
            decisions[pid], notes[pid] = label, (r.get("note") or "").strip()
    return decisions, notes


def read_links(path, byid):
    """{(a, b): (join or separate, reason)}: the maintainer's adjudication of a link."""
    out = {}
    for r in rows(path):
        a, b = sorted((int(r["a"]), int(r["b"])))
        if a not in byid or b not in byid:
            raise SystemExit(f"{path}: {a}–{b} is not a pair of candidates")
        if a == b:
            raise SystemExit(f"{path}: page_id {a} linked to itself")
        if (a, b) in out:
            raise SystemExit(f"{path}: {a}–{b} adjudicated twice")
        decision = (r.get("decision") or "").strip()
        if decision not in ("join", "separate"):
            raise SystemExit(f"{path}: {a}–{b} is decided {decision!r}, not join or separate")
        out[(a, b)] = (decision, (r.get("reason") or "").strip())
    return out


def final_label(pid, labels, decisions, reviewers, undecided):
    """(label, where it comes from) for one candidate."""
    votes = labels.get(pid, {})
    if pid in decisions:
        return decisions[pid], "decision"
    if len(votes) == len(reviewers) and len(set(votes.values())) == 1:
        return next(iter(votes.values())), "agreement"
    if undecided == "error":
        raise SystemExit(f"page_id {pid}: the reviewers do not all agree {votes} and the decision is empty")
    if not votes:
        raise SystemExit(f"page_id {pid}: labelled by nobody and the decision is empty")
    best = Counter(votes.values()).most_common(2)
    if len(best) > 1 and best[0][1] == best[1][1]:
        raise SystemExit(f"page_id {pid}: no majority in {votes} and the decision is empty")
    return best[0][0], "majority"


def adjudicated_links(links, adjudication, min_reviewers):
    """[(a, b, who proposed it, basis, join or separate, reason)] for every proposed or adjudicated pair."""
    out = []
    for (a, b), who in sorted(links.items()):
        if (a, b) in adjudication:
            decision, why = adjudication[(a, b)]
            out.append((a, b, sorted(who), "adjudicated", decision, why))
        else:
            out.append((a, b, sorted(who), "reviewers", "join" if len(who) >= min_reviewers else "separate", ""))
    for (a, b), (decision, why) in sorted(adjudication.items()):
        if (a, b) not in links:
            out.append((a, b, [], "adjudicated", decision, why))
    return sorted(out)


def find(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def components_of(byid, links):
    """Sorted components over every candidate: the links that stand, closed transitively."""
    parent = {pid: pid for pid in byid}
    for a, b, _, _, decision, _ in links:
        if decision == "join":
            parent[find(parent, a)] = find(parent, b)
    out = defaultdict(list)
    for pid in byid:
        out[find(parent, pid)].append(pid)
    return sorted(sorted(v) for v in out.values())


def parser():
    p = argparse.ArgumentParser(prog="groups.py", description="Fix the leakage groups and their representatives "
                                                              "from the maintainer's decisions")
    p.add_argument("qdir", help="the query's directory, with candidates.jsonl and the label files")
    p.add_argument("labels", nargs="+", metavar="REVIEWER=FILE[,FILE...]",
                   help="a reviewer's label files: page_id, label, reason, retells")
    p.add_argument("--decisions", required=True,
                   help="reconcile.py's decisions_template.csv with `decision` filled in; a row may name any candidate")
    p.add_argument("--min-reviewers", type=int, default=1, metavar="N",
                   help="a retell link is a join when at least N reviewers proposed it (default 1)")
    p.add_argument("--undecided", choices=("error", "majority"), default="error",
                   help="a candidate the reviewers do not all agree on and the maintainer left empty: "
                        "error (the default) or the label most reviewers gave")
    p.add_argument("--links", help="CSV a,b,decision,reason: the maintainer's adjudication of a link "
                                   "(join, also one nobody proposed) or of a proposed link (separate)")
    p.add_argument("--exclude", default="", metavar="IDS",
                   help="page_ids that failed a later check, comma separated: not eligible")
    p.add_argument("--min", type=int, default=44, metavar="N", help="groups a domain needs (default 44)")
    p.add_argument("--out", help="where to write (default QUERY_DIR/groups.json)")
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    q = pathlib.Path(a.qdir)
    cands, byid = read_candidates(q)
    files = [{"role": "candidates", "name": "candidates.jsonl", "sha256": sha256(q / "candidates.jsonl")}]
    labels, links, read, reviewers = read_labels(q, a.labels, byid)
    files += read
    decisions, notes = read_decisions(a.decisions, byid)
    files.append({"role": "decisions", "name": str(a.decisions), "sha256": sha256(a.decisions)})
    adjudication = read_links(a.links, byid) if a.links else {}
    if a.links:
        files.append({"role": "links", "name": str(a.links), "sha256": sha256(a.links)})
    excluded = {int(x) for x in a.exclude.split(",") if x.strip()}
    if excluded - set(byid):
        raise SystemExit(f"--exclude names page_ids that are not candidates: {sorted(excluded - set(byid))}")

    final = {}
    for c in cands:
        label, source = final_label(c["page_id"], labels, decisions, reviewers, a.undecided)
        final[c["page_id"]] = {"label": label, "by": source, "votes": {r: labels[c["page_id"]].get(r) for r in reviewers},
                               "note": notes[c["page_id"]] if source == "decision" else ""}
    all_links = adjudicated_links(links, adjudication, a.min_reviewers)
    domains = list(dict.fromkeys(c["domain"] for c in cands))
    counts = {d: {"eligible": 0, "groups": 0} for d in domains}
    components, numbered = [], []
    for members in components_of(byid, all_links):
        doms = sorted({byid[m]["domain"] for m in members})
        eligible = [m for m in members if final[m]["label"] == "in" and m not in excluded]
        component = {"members": members, "domains": doms,
                     "status": "border" if len(doms) > 1 else "group" if eligible else "no eligible article",
                     "bridging": [{"page_id": m, "label": final[m]["label"], "excluded": m in excluded}
                                  for m in members if m not in eligible]}
        if component["status"] == "group":
            component["representative"] = eligible[0]        # members are sorted: the smallest eligible page_id
            numbered.append((doms[0], eligible[0], component, eligible))
        components.append(component)
    groups = []
    for d in domains:
        for n, (dom, rep, component, eligible) in enumerate(sorted((x for x in numbered if x[0] == d), key=lambda x: x[1])):
            counts[d]["groups"] += 1
            component["group"] = f"{d}-{n + 1:02d}"
            groups.append({"id": component["group"], "domain": dom, "representative": rep, "members": eligible,
                           "title": as_read(byid[rep]["title"]), "revision_id": byid[rep].get("revision_id"),
                           "url": byid[rep].get("url"), "bridging": [b["page_id"] for b in component["bridging"]]})
    for c in cands:
        if final[c["page_id"]]["label"] == "in" and c["page_id"] not in excluded:
            counts[c["domain"]]["eligible"] += 1
    under = [d for d in domains if counts[d]["groups"] < a.min]
    out = {"rule": {"version": RULE_VERSION, "min_reviewers_per_link": a.min_reviewers, "undecided": a.undecided,
                    "min_groups": a.min, "split": list(SPLIT), "excluded": sorted(excluded)},
           "files": files, "reviewers": reviewers, "candidates": len(cands),
           "final_labels": {str(pid): final[pid] for pid in sorted(final)},
           "links": [{"a": x, "b": y, "proposed_by": who, "basis": basis, "decision": decision, "reason": why}
                     for x, y, who, basis, decision, why in all_links],
           "components": components, "groups": groups, "counts": counts, "under_min": under}
    path = pathlib.Path(a.out) if a.out else q / "groups.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    for d in domains:
        print(f"{d}: {counts[d]['eligible']} eligible articles in {counts[d]['groups']} groups")
    if under:
        print(f"under {a.min} groups: {', '.join(under)}")
    print(f"-> {path}")
    return 1 if under else 0


if __name__ == "__main__":
    sys.exit(main())
