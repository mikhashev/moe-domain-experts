"""Run the candidate query of map/candidates.md. Reads Wikipedia's and Wikidata's public APIs; runs no model and reads no
routing.

    python candidates.py TOKENIZER.json OUT_DIR

Writes, as it goes (a broken run keeps what it has): OUT_DIR/pools.json (every page found per domain, the snapshot a later
continuation would use), OUT_DIR/decisions.jsonl (every page looked at, in order, with the reason it was kept or not),
OUT_DIR/candidates.jsonl, OUT_DIR/texts/<page_id>.json, and at the end OUT_DIR/query.json. Needs the `tokenizers` package.
"""
import hashlib
import json
import pathlib
import re
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import extract   # noqa: E402

WIKIDATA = "https://www.wikidata.org/w/api.php"
PER_DOMAIN = 80
MIN_TOKENS = 2048
CATEGORIES = {
    "physics": ["Optics", "Electromagnetism", "Thermodynamics", "Condensed matter physics"],
    "astronomy": ["Observational astronomy", "Celestial mechanics", "Solar System", "Stellar astronomy"],
    "molecular_biology": ["Molecular biology", "Cell biology", "Genetics"],
    "clinical_medicine": ["Medical diagnosis", "Medical treatments", "Diseases and disorders"],
}
SKIP_PREFIXES = ("List of", "Lists of", "Index of", "Outline of", "Timeline of", "Glossary of")
# subcategories not entered: about people, publications or bodies, not about the subject (published in candidates.md)
SKIP_SUBCATEGORY = re.compile(r"(people|fellows|biographies|journals|organi[sz]ations|societies|\bsociety\b|awards|stubs|^lists? of|"
                              r"catalogues|catalogs|institutions|companies|professorships|databases|\bliterature\b|\bworks\b|"
                              r"\beducation\b|\bimages\b|\bby (country|continent)\b|\bin (popular )?culture\b|^wikipedia|"
                              r"ists\b|ians\b|astronomers\b|scientists\b|researchers\b)", re.I)
PERSON_CATEGORY = re.compile(r"^Category:(Living people|\d{1,4}s? (BC )?births|\d{1,4}s? (BC )?deaths)$")
CALIBRATION = {14105, 20958, 22278, 54253}    # map/calibration.md


def members(cat, ns):
    out, cont = [], {}
    while True:
        d = extract.get({"action": "query", "list": "categorymembers", "cmtitle": f"Category:{cat}", "cmnamespace": ns,
                         "cmlimit": 500, "cmprop": "ids|title", **cont})
        out += d["query"]["categorymembers"]
        if "continue" not in d:
            return out
        cont = d["continue"]
        time.sleep(1)


def pages_of(domain):
    """article page_id -> [title, how it was found], direct members and members of direct subcategories"""
    found, skipped = {}, []
    for cat in CATEGORIES[domain]:
        for m in members(cat, 0):
            found.setdefault(m["pageid"], [m["title"], cat])
        for sub in members(cat, 14):
            name = sub["title"].split(":", 1)[1]
            if SKIP_SUBCATEGORY.search(name):
                skipped.append(name)
                continue
            for m in members(name, 0):
                found.setdefault(m["pageid"], [m["title"], f"{cat} > {name}"])
            time.sleep(1)
    return found, skipped


def meta(page_ids):
    """page_id -> page info with all its visible categories, and the Wikidata ids among them that are an instance of human"""
    pages, cont = {}, {}
    while True:                                   # categories of 50 pages can run past one answer
        d = extract.get({"action": "query", "pageids": "|".join(map(str, page_ids)), "prop": "info|pageprops|categories",
                         "ppprop": "disambiguation|wikibase_item", "cllimit": "max", "clshow": "!hidden", **cont})
        for p in d["query"]["pages"]:
            cats = p.pop("categories", [])
            pages.setdefault(p["pageid"], {**p, "categories": []})["categories"] += cats
        if "continue" not in d:
            break
        cont = d["continue"]
        time.sleep(1)
    qids = [p.get("pageprops", {}).get("wikibase_item") for p in pages.values()]
    qids = sorted({q for q in qids if q})
    humans = set()
    if qids:
        w = extract.get({"action": "wbgetentities", "ids": "|".join(qids), "props": "claims"}, api=WIKIDATA)
        for q, ent in w.get("entities", {}).items():
            for c in ent.get("claims", {}).get("P31", []):
                if c.get("mainsnak", {}).get("datavalue", {}).get("value", {}).get("id") == "Q5":
                    humans.add(q)
    return pages, humans


def main(tok_path, out):
    from tokenizers import Tokenizer
    run(Tokenizer.from_file(tok_path), out, hashlib.sha256(pathlib.Path(tok_path).read_bytes()).hexdigest())


def run(tok, out, tokenizer_sha256=None):
    out = pathlib.Path(out)
    if (out / "candidates.jsonl").exists():
        raise SystemExit(f"{out} holds an earlier query")
    (out / "texts").mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    pools, skipped_subcats = {}, {}
    for d in CATEGORIES:
        pools[d], skipped_subcats[d] = pages_of(d)
    shared = set()                                # found under two domains: a candidate of neither
    for a in CATEGORIES:
        for b in CATEGORIES:
            if a < b:
                shared |= set(pools[a]) & set(pools[b])
    (out / "pools.json").write_text(json.dumps({"started": started, "pools": pools, "skipped_subcategories": skipped_subcats,
                                                "border_by_construction": sorted(shared)}), encoding="utf-8")
    counts = {}
    with open(out / "decisions.jsonl", "w", encoding="utf-8") as dec, open(out / "candidates.jsonl", "w", encoding="utf-8") as cand:
        for d, pool in pools.items():
            kept, order = 0, 0
            ids = sorted(pool)
            for start in range(0, len(ids), 50):
                if kept >= PER_DOMAIN:
                    break
                block = ids[start:start + 50]
                pages, humans = meta(block)
                time.sleep(1)
                for pid in block:
                    if kept >= PER_DOMAIN:
                        break
                    order += 1
                    title = pool[pid][0]
                    m = pages.get(pid, {})
                    qid = m.get("pageprops", {}).get("wikibase_item")
                    cats = [c["title"] for c in m.get("categories", [])]
                    reason = ("border: found under two domains" if pid in shared else
                              "calibration article" if pid in CALIBRATION else
                              "missing" if m.get("missing") or "lastrevid" not in m else
                              "redirect" if m.get("redirect") else
                              "disambiguation" if "disambiguation" in m.get("pageprops", {}) else
                              "list-like title" if title.startswith(SKIP_PREFIXES) else
                              "a person (Wikidata instance of human)" if qid in humans else
                              "a person (births, deaths or living people category)" if any(PERSON_CATEGORY.match(c) for c in cats) else None)
                    row = {"domain": d, "order": order, "page_id": pid, "title": title}
                    if reason is None:
                        art = extract.fetch(m["lastrevid"])
                        time.sleep(1)
                        n = len(tok.encode(art["text"], add_special_tokens=False).ids)
                        if n < MIN_TOKENS:
                            reason = f"short: {n} tokens"
                        else:
                            (out / "texts" / f"{pid}.json").write_text(json.dumps(art, ensure_ascii=False), encoding="utf-8")
                            cand.write(json.dumps({"domain": d, "page_id": pid, "revision_id": art["revision_id"], "qid": qid,
                                                   "title": art["title"], "url": art["url"], "history": art["history"],
                                                   "found_through": pool[pid][1], "n_tokens": n,
                                                   "formulas_removed": art["removed"]["formulas"], "formula_chars": art["removed"]["formula_chars"],
                                                   "text_sha256": hashlib.sha256(art["text"].encode("utf-8")).hexdigest()}, ensure_ascii=False) + "\n")
                            cand.flush()
                            kept += 1
                            reason = "candidate"
                    dec.write(json.dumps({**row, "decision": reason}, ensure_ascii=False) + "\n")
                    dec.flush()
            counts[d] = {"pool": len(pool), "looked_at": order, "candidates": kept}
            print(d, counts[d], flush=True)
    digest = hashlib.sha256((out / "candidates.jsonl").read_bytes()).hexdigest()
    (out / "query.json").write_text(json.dumps({"started": started, "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                                "categories": CATEGORIES, "border_by_construction": len(shared), "counts": counts,
                                                "candidates_sha256": digest, "cleaner_version": extract.CLEANER_VERSION,
                                                "tokenizer_sha256": tokenizer_sha256}, indent=1), encoding="utf-8")
    print("candidates.jsonl sha256", digest)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
