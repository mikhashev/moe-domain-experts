"""Build the blind labelling sheet from a candidate query (map/PREREG.md, "Choosing the articles", step 3).

    python sheet.py QUERY_DIR

Writes QUERY_DIR/sheet.md (per domain: the inclusion table, then every candidate with a link to its fixed revision, its
length and the opening of its clean text) and one empty label file per reviewer, QUERY_DIR/labels_<reviewer>.csv with
columns domain, page_id, title, label (in / out / border), reason (one line), retells (page_ids of other candidates this
one substantially retells, separated by spaces; for the leakage groups). Holds no routing; reads nothing but the query.
"""
import csv
import html
import json
import pathlib
import sys

REVIEWERS = ("anti", "zcode")   # the two planned reviewers; the third (CC, map/PREREG.md item 9) was added later and
                                 # filled labels_cc_*.csv with the same columns by hand from this sheet
OPENING = 600
TABLE = """| Domain | Take | Neighbour | Leave out |
|---|---|---|---|
| `physics` | General physics: optics, electromagnetism, thermodynamics, condensed matter | `astronomy` | astrophysical objects, cosmology |
| `astronomy` | Astronomical objects, observation, celestial mechanics | `physics` | biographies, lists of objects, instrument catalogues |
| `molecular_biology` | Cell and molecular biology, genetics, biological processes | `clinical_medicine` | articles whose subject is a disease, a diagnosis or a treatment |
| `clinical_medicine` | Diseases, diagnosis, clinical approaches and treatment | `molecular_biology` | general articles on molecules or cell mechanisms without a clinical focus |

Articles on the border of a pair are **border** (left out of v1). An article that is not about its domain at all is **out**."""


def main(qdir):
    q = pathlib.Path(qdir)
    cands = [json.loads(x) for x in (q / "candidates.jsonl").read_text(encoding="utf-8").splitlines()]
    for r in REVIEWERS:
        if (q / f"labels_{r}.csv").exists():
            raise SystemExit(f"labels_{r}.csv exists; not overwritten")
    out = ["# Labelling sheet, English core v1", "",
           "Label every candidate **in**, **out** or **border** with one line of reason, from the table below and the text, "
           "without looking at the other reviewer's labels and without any routing data. In `retells`, give the page_ids "
           "of other candidates (any domain) that this one substantially retells: a main article and its sub-article, "
           "near-duplicate text. A plain link is not a join.", "", TABLE, ""]
    domains = sorted({c["domain"] for c in cands}, key=[c["domain"] for c in cands].index)
    for d in domains:
        rows = [c for c in cands if c["domain"] == d]
        out += [f"## {d} ({len(rows)} candidates)", ""]
        for i, c in enumerate(rows, 1):
            text = json.loads((q / "texts" / f"{c['page_id']}.json").read_text(encoding="utf-8"))["text"]
            opening = " ".join(text[:OPENING].split()) + ("…" if len(text) > OPENING else "")
            title = html.unescape(c["title"])      # query q1 kept HTML entities in titles ("Maxwell&#039;s equations")
            out += [f"**{i}. [{title}]({c['url']})** · page_id {c['page_id']} · {c['n_tokens']} tokens · found through {c['found_through']}", "",
                    f"> {opening}", ""]
    (q / "sheet.md").write_text("\n".join(out), encoding="utf-8")
    for r in REVIEWERS:
        with open(q / f"labels_{r}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["domain", "page_id", "title", "label", "reason", "retells"])
            for c in cands:
                w.writerow([c["domain"], c["page_id"], html.unescape(c["title"]), "", "", ""])
    print(f"{len(cands)} candidates in {len(domains)} domains -> {q / 'sheet.md'}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
