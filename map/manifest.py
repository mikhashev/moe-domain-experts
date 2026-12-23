"""The corpus part of the manifest, frozen by checksum before the first corpus window (map/PREREG.md, "The manifest" and
"Freeze", step 2). The run part (per window time, exit status, record count and coverage, device, driver) is run.py's
run.json, written when the windows are run.

    python manifest.py QUERY_DIR TEXTS_DIR TOKENIZER_DIR ENGINE.json PREPARED.json --common common.json [--out manifest.json]

QUERY_DIR holds candidates.jsonl, query.json, groups.json, draw.json and windows.jsonl; TEXTS_DIR the clean texts the
windows were cut from. Machine paths are written as file names only. Checks that every window belongs to a drawn
article, that its text checksum is the article's, and that every drawn article has its two windows.
"""
import argparse
import hashlib
import json
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import extract   # noqa: E402
import record    # noqa: E402

PATH_FLAGS = {"--pack", "--native", "--native-dense-gguf", "--ple-gguf", "--expert-profile", "--model"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def lines(p):
    return [json.loads(x) for x in pathlib.Path(p).read_text(encoding="utf-8").splitlines()]


def git(*args):
    here = pathlib.Path(__file__).resolve().parent
    return subprocess.run(["git", *args], cwd=here, capture_output=True, text=True, check=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    for a in ("query", "texts", "tokenizer_dir", "engine", "prepared"):
        ap.add_argument(a)
    ap.add_argument("--common", required=True, help="common.py's list for the common mask")
    ap.add_argument("--out", default="manifest.json")
    a = ap.parse_args()
    q, texts = pathlib.Path(a.query), pathlib.Path(a.texts)
    if git("status", "--porcelain", "--", "."):
        raise SystemExit("map/ has uncommitted changes; commit before writing a manifest")
    cands = {c["page_id"]: c for c in lines(q / "candidates.jsonl")}
    query = json.loads((q / "query.json").read_text(encoding="utf-8"))
    groups = {g["id"]: g for g in json.loads((q / "groups.json").read_text(encoding="utf-8"))["groups"]}
    drawn = json.loads((q / "draw.json").read_text(encoding="utf-8"))
    wins = lines(q / "windows.jsonl")
    articles = []
    for domain, rows in drawn["draw"].items():
        for r in rows:
            if r["split"] == "unused":
                continue
            pid, g, c = r["representative"], groups[r["group"]], cands[r["representative"]]
            art = json.loads((texts / f"{pid}.json").read_text(encoding="utf-8"))
            text_sha = hashlib.sha256(art["text"].encode("utf-8")).hexdigest()
            ws = [w for w in wins if w["page_id"] == pid]
            if len(ws) != 2 or any(w["text_sha256"] != text_sha or w["revision_id"] != c["revision_id"] for w in ws):
                raise SystemExit(f"page {pid}: windows do not match its text")
            articles.append({
                "group": g["id"], "group_members": g["members"], "domain": domain, "split": r["split"], "draw_key": r["key"],
                "page_id": pid, "revision_id": c["revision_id"], "qid": c["qid"], "title": art["title"], "url": c["url"],
                "attribution": f"Wikipedia contributors, \"{art['title']}\", revision {c['revision_id']}, CC BY-SA 4.0; "
                               f"authors: {c['history']}",
                "retrieved": query["started"][:10], "cleaner_version": art["cleaner_version"], "text_sha256": text_sha,
                "n_tokens": ws[0]["n_tokens"], "removed": art["removed"], "kept": art.get("kept"),
                "windows": [{"window": w["window"], "offset": w["offset"], "ids_sha256": w["ids_sha256"]} for w in ws]})
    order = [(w["page_id"], w["window"]) for w in wins]
    if len(order) != 2 * len(articles) or len(set(order)) != len(order):
        raise SystemExit("windows.jsonl is not exactly the two windows of every drawn article")
    engine = json.loads(pathlib.Path(a.engine).read_text(encoding="utf-8"))
    args, skip = [], False
    for x in engine["args"]:
        args.append(pathlib.Path(x).name if skip else x)
        skip = x in PATH_FLAGS
    prepared = json.loads(pathlib.Path(a.prepared).read_text(encoding="utf-8"))
    tokdir = pathlib.Path(a.tokenizer_dir)
    m = {
        "manifest": "open expert map, English core v1, corpus part",
        "protocol": {"file": "map/PREREG.md", "sha256": sha(pathlib.Path(__file__).resolve().parent / "PREREG.md"),
                     "commit": git("rev-parse", "HEAD")},
        "query": {"started": query["started"], "finished": query["finished"], "candidates_sha256": query["candidates_sha256"],
                  "categories": query["categories"]},
        "files": {n: sha(q / n) for n in ("candidates.jsonl", "groups.json", "draw.json", "windows.jsonl")},
        "cleaner": {"version": extract.CLEANER_VERSION, "file_sha256": sha(extract.__file__), "commit": git("rev-parse", "HEAD")},
        "tokenizer": {f.name: sha(f) for f in sorted(tokdir.iterdir()) if f.is_file()},
        "record": {"schema": 4, "file_sha256": sha(record.__file__), "masks": list(record.MASKS),
                   "common": {"file": "common.json", "sha256": sha(a.common),
                              "ids": json.loads(pathlib.Path(a.common).read_text(encoding="utf-8"))["ids"]}},
        "analysis": "version and permutation RNG fixed before validation, as PREREG says; not yet",
        "run_part": "run.json of run.py, written when the windows are run: device, driver, command line, environment, "
                    "and per window the time, exit status, record count and coverage",
        "draw": {"seed": drawn["seed"], "rule": drawn["rule"], "groups_sha256": drawn["groups_sha256"]},
        "engine": {"exe": pathlib.Path(engine["exe"]).name, "exe_sha256": sha(engine["exe"]), "args": args,
                   "strata_sha256": prepared["strata_sha256"], "ple_sha256": prepared["ple_sha256"],
                   "prepared_files": prepared["files"]},
        "window_order": order,
        "articles": articles,
        "counts": {d: {s: sum(1 for x in articles if x["domain"] == d and x["split"] == s) for s in ("discovery", "validation", "test")}
                   for d in drawn["draw"]},
    }
    pathlib.Path(a.out).write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(articles)} articles, {len(order)} windows -> {a.out}  sha256 {sha(a.out)}")


if __name__ == "__main__":
    main()
