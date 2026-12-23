"""Clean the same revisions of a candidate query again, with the current cleaner (map/PREREG.md, "Changes after the stage 1
freeze"). Two steps; the second runs offline.

    python reextract.py QUERY_DIR fetch
        saves the API's parse of every revision the query read: QUERY_DIR/html/<revision_id>.json.gz for every candidate,
        and for every page the query dropped as too short, its revision at the query's start time (resolved through the
        revision history, recorded in QUERY_DIR/html/short_revisions.json). Fetches only what is not saved yet.

    python reextract.py QUERY_DIR clean TOKENIZER.json OUT_NAME
        cleans every saved parse with extract.py as it is now, into QUERY_DIR/OUT_NAME/texts/<page_id>.json, and writes
        QUERY_DIR/OUT_NAME/summary.json: per page the old and new N, both text checksums, and whether the page now passes or
        fails the length rule; the tokenizer's checksum; the cleaner version. Changes no file of the query itself.
"""
import gzip
import hashlib
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import extract   # noqa: E402

MIN_TOKENS = 2048


def lines(p):
    return [json.loads(x) for x in pathlib.Path(p).read_text(encoding="utf-8").splitlines()]


def fetch(q):
    h = q / "html"
    h.mkdir(exist_ok=True)
    started = json.loads((q / "query.json").read_text(encoding="utf-8"))["started"]
    short_path = h / "short_revisions.json"
    short = json.loads(short_path.read_text(encoding="utf-8")) if short_path.exists() else {}
    for d in lines(q / "decisions.jsonl"):
        if d["decision"].startswith("short") and str(d["page_id"]) not in short:
            r = extract.get({"action": "query", "prop": "revisions", "pageids": d["page_id"], "rvprop": "ids|timestamp",
                             "rvlimit": 1, "rvdir": "older", "rvstart": started})
            rev = r["query"]["pages"][0]["revisions"][0]
            short[str(d["page_id"])] = {"revision_id": rev["revid"], "timestamp": rev["timestamp"], "domain": d["domain"]}
            short_path.write_text(json.dumps(short, indent=1), encoding="utf-8")
            time.sleep(1)
    revs = [c["revision_id"] for c in lines(q / "candidates.jsonl")] + [v["revision_id"] for v in short.values()]
    for i, rev in enumerate(revs, 1):
        f = h / f"{rev}.json.gz"
        if not f.exists():
            f.write_bytes(gzip.compress(json.dumps(extract.fetch_parse(rev), ensure_ascii=False).encode("utf-8")))
            time.sleep(1)
        if i % 50 == 0:
            print(i, "of", len(revs), flush=True)
    print(f"{len(revs)} parses saved in {h}")


def clean(q, tok_path, name):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tok_path)
    out = q / name
    (out / "texts").mkdir(parents=True, exist_ok=False)
    short = json.loads((q / "html" / "short_revisions.json").read_text(encoding="utf-8"))
    pages = [(c["page_id"], c["revision_id"], c["domain"], "candidate", c["n_tokens"], c["text_sha256"]) for c in lines(q / "candidates.jsonl")]
    pages += [(int(k), v["revision_id"], v["domain"], "short", None, None) for k, v in short.items()]
    rows = []
    for pid, rev, dom, was, old_n, old_sha in pages:
        p = json.loads(gzip.decompress((q / "html" / f"{rev}.json.gz").read_bytes()))
        art = extract.extract(p)
        if art["page_id"] != pid or art["revision_id"] != rev:
            raise SystemExit(f"saved parse {rev} is page {art['page_id']} revision {art['revision_id']}, expected {pid} {rev}")
        n = len(tok.encode(art["text"], add_special_tokens=False).ids)
        (out / "texts" / f"{pid}.json").write_text(json.dumps(art, ensure_ascii=False), encoding="utf-8")
        rows.append({"page_id": pid, "revision_id": rev, "domain": dom, "was": was, "old_n": old_n, "n": n,
                     "passes": n >= MIN_TOKENS, "old_text_sha256": old_sha,
                     "text_sha256": hashlib.sha256(art["text"].encode("utf-8")).hexdigest(), "removed": art["removed"]})
    summary = {"cleaner_version": extract.CLEANER_VERSION, "tokenizer_sha256": hashlib.sha256(pathlib.Path(tok_path).read_bytes()).hexdigest(),
               "candidates_now_short": [r["page_id"] for r in rows if r["was"] == "candidate" and not r["passes"]],
               "short_now_passing": [r["page_id"] for r in rows if r["was"] == "short" and r["passes"]],
               "pages": rows}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"{len(rows)} pages cleaned with {extract.CLEANER_VERSION}; candidates now short {summary['candidates_now_short']}; "
          f"short pages now passing {summary['short_now_passing']}")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[2] == "fetch":
        fetch(pathlib.Path(sys.argv[1]))
    elif len(sys.argv) == 5 and sys.argv[2] == "clean":
        clean(pathlib.Path(sys.argv[1]), sys.argv[3], sys.argv[4])
    else:
        raise SystemExit(__doc__)
