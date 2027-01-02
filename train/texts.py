"""The texts of protocol B and their roles (train/PREREG.md, "Set-up").

    python texts.py roles                     print the groups of every role, no text read
    python texts.py build [--from-rebuilt]    texts, checks and windows into out_dir

Roles, all in the draw's key order:
  train_domain   the discovery and unused groups of the domain, less
                 held_out_domain (the first `domain_unused` unused ones)
  train_kl       the discovery and unused groups of every other domain,
                 less held_out_other (the first `other_discovery`
                 discovery ones of each)
No validation or test group is in any role.

Texts: a discovery group's text is the dataset's texts/<page_id>.json
(extract-4), checked against the manifest. An unused group's text is
rebuilt from the API's parse of its revision: extract-3 of the parse must
give the sha256 in candidates.jsonl (so the revision is the one the map
read), and extract-4 of the same parse is the text used; both recorded,
and the rebuilt extract-4 text is written under out_dir/unused_texts/
(CC BY-SA 4.0) so a repetition does not depend on Wikipedia rendering the
revision the same way later (--from-rebuilt reads those saved JSON files).

Windows: each text tokenized as map/windows.py does (the manifest's
tokenizer, no special tokens), cut into consecutive windows of `window`
tokens from the start, the remainder dropped. The tokenizer is checked on
the discovery articles: the map's own two windows must give the manifest's
ids_sha256.

Writes out_dir/roles.json (groups, sha256 of every text, counts),
out_dir/unused_texts/<page_id>.json, and out_dir/windows_<role>.jsonl
(domain, group, page_id, index, ids).
"""
import gzip
import hashlib
import importlib.util
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
MAP = ROOT / "map"
sys.path.insert(0, str(HERE))
import common  # noqa: E402

S = json.loads((HERE / "settings.json").read_text(encoding="utf-8"))
ROLES = ("train_domain", "held_out_domain", "train_kl", "held_out_other")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def local():
    p = HERE / "local.json"
    if not p.is_file():
        raise SystemExit(f"{p} is missing: copy local.example.json")
    return {
        k: pathlib.Path(v)
        for k, v in json.loads(p.read_text(encoding="utf-8")).items()
        if not k.startswith("_") and isinstance(v, str)
    }


def roles(draw, domain, domains, n_unused, n_other):
    """{role: [draw row]}; rows keep the draw's key order"""
    out = {r: [] for r in ROLES}
    for d in domains:
        rows = sorted(draw[d], key=lambda r: r["key"])
        disc = [r for r in rows if r["split"] == "discovery"]
        unused = [r for r in rows if r["split"] == "unused"]
        if d == domain:
            if len(unused) < n_unused:
                raise SystemExit(f"{d}: {len(unused)} unused groups")
            out["held_out_domain"] += unused[:n_unused]
            out["train_domain"] += disc + unused[n_unused:]
        else:
            if len(disc) < n_other:
                raise SystemExit(f"{d}: {len(disc)} discovery groups")
            out["held_out_other"] += disc[:n_other]
            out["train_kl"] += disc[n_other:] + unused
    for r in ROLES:
        if any(x["split"] not in ("discovery", "unused") for x in out[r]):
            raise SystemExit(f"{r}: a validation or test group")
    return out


def cut(ids, w):
    """consecutive windows of w tokens from the start, remainder dropped"""
    return [ids[i : i + w] for i in range(0, len(ids) - w + 1, w)]


def load_module(name, source):
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    exec(compile(source, f"<{name}>", "exec"), m.__dict__)
    return m


def cleaners(manifest):
    """(extract-3, extract-4) modules, each checked by its file's sha256"""
    c = S["cleaner"]
    src3 = subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{c['extract3_commit']}:map/extract.py"],
        check=True,
        capture_output=True,
    ).stdout
    if sha(src3) != c["extract3_file_sha256"]:
        raise SystemExit("extract-3: not the file settings.json names")
    e3 = load_module("extract3", src3.decode("utf-8"))
    src4 = (MAP / "extract.py").read_bytes()
    if sha(src4) != manifest["cleaner"]["file_sha256"]:
        raise SystemExit("map/extract.py: not the cleaner the manifest names")
    e4 = load_module("extract4", src4.decode("utf-8"))
    for m, v in ((e3, "extract-3"), (e4, "extract-4")):
        if m.CLEANER_VERSION != v:
            raise SystemExit(f"{m.__name__}: version {m.CLEANER_VERSION}")
    return e3, e4


def prose(module, parse):
    """the clean text of a parse; extract-3 has no extract(), only the
    parser that fetch() feeds, so both cleaners are read the same way"""
    parser = module.Prose()
    parser.feed(parse["text"])
    return "\n\n".join(parser.paras)


def parse_of(parses_dir, revision_id, e4):
    p = parses_dir / f"{revision_id}.json.gz"
    if not p.is_file():
        parses_dir.mkdir(parents=True, exist_ok=True)
        data = e4.fetch_parse(revision_id)
        with gzip.open(p, "wt", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return json.load(f)


def cmd_roles():
    L = local()
    draw = json.loads(
        (L["dataset_dir"] / "selection_process" / "draw.json").read_text(
            encoding="utf-8"
        )
    )["draw"]
    h = S["held_out"]
    rs = roles(draw, S["domain"], S["domains"], h["domain_unused"], h["other_discovery"])
    for r in ROLES:
        print(f"{r}: {len(rs[r])} groups")
        for x in rs[r]:
            print(f"  {x['group']:24s} {x['split']:9s} {x['title']}")


def verify_rebuilt_unused_record(pid, saved, cand_row, expected_unused):
    """Verify a rebuilt unused article against both `candidates.jsonl` and the
    committed `unused_sha256.json` table (`extract-3` and `extract-4` sha256)."""
    pid = int(pid)
    key = str(pid)
    if key not in expected_unused:
        raise SystemExit(f"{pid}: missing from unused_sha256.json")
    exp = expected_unused[key]
    text = saved["text"]
    t_sha = sha(text.encode("utf-8"))
    if (
        saved.get("extract3_sha256") != cand_row["text_sha256"]
        or saved.get("extract3_sha256") != exp["extract3_sha256"]
        or saved.get("text_sha256") != t_sha
        or t_sha != exp["extract4_sha256"]
        or int(saved.get("revision_id", -1)) != int(cand_row["revision_id"])
        or int(exp["revision_id"]) != int(cand_row["revision_id"])
    ):
        raise SystemExit(f"{pid}: rebuilt unused text fails checksum verification")
    return {"extract3_sha256": cand_row["text_sha256"], "text_sha256": t_sha}


def cmd_build(from_rebuilt=False):
    from tokenizers import Tokenizer

    L = local()
    ds = L["dataset_dir"]
    expected_unused = json.loads(
        (HERE / "unused_sha256.json").read_text(encoding="utf-8")
    )
    manifest = json.loads((ds / "manifest.json").read_text(encoding="utf-8"))
    sp = ds / "selection_process"
    for name in ("candidates.jsonl", "draw.json"):
        if sha((sp / name).read_bytes()) != manifest["files"][name]:
            raise SystemExit(f"{name}: not the file the manifest names")
    draw = json.loads((sp / "draw.json").read_text(encoding="utf-8"))["draw"]
    cand = {}
    for line in (sp / "candidates.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        cand[int(r["page_id"])] = r
    arts = {int(a["page_id"]): a for a in manifest["articles"]}
    tok_sha = sha(L["tokenizer"].read_bytes())
    if tok_sha != manifest["tokenizer"]["tokenizer.json"]:
        raise SystemExit("tokenizer: not the one the manifest names")
    tok = Tokenizer.from_file(str(L["tokenizer"]))
    e3, e4 = (None, None) if from_rebuilt else cleaners(manifest)
    h = S["held_out"]
    rs = roles(draw, S["domain"], S["domains"], h["domain_unused"], h["other_discovery"])
    dom_of = {x["representative"]: d for d in S["domains"] for x in draw[d]}
    out = L["out_dir"]
    unused_dir = out / "unused_texts"
    out.mkdir(parents=True, exist_ok=True)
    unused_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "settings_sha256": sha((HERE / "settings.json").read_bytes()),
        "tokenizer_sha256": tok_sha,
        "window": S["window"],
        "roles": {},
        "checked_map_windows": 0,
    }
    for role in ROLES:
        rows, wins = [], []
        for x in rs[role]:
            pid = int(x["representative"])
            dom = dom_of[x["representative"]]
            if x["split"] == "discovery":
                a = json.loads((ds / "texts" / f"{pid}.json").read_text(encoding="utf-8"))
                text = a["text"]
                if sha(text.encode("utf-8")) != arts[pid]["text_sha256"]:
                    raise SystemExit(f"{pid}: text is not the manifest's")
                rec = {"text_sha256": arts[pid]["text_sha256"]}
            elif from_rebuilt:
                c = cand[pid]
                saved = json.loads(
                    (unused_dir / f"{pid}.json").read_text(encoding="utf-8")
                )
                text = saved["text"]
                rec = verify_rebuilt_unused_record(pid, saved, c, expected_unused)
            else:
                c = cand[pid]
                p = parse_of(L["parses_dir"], int(c["revision_id"]), e4)
                t3 = prose(e3, p)
                if sha(t3.encode("utf-8")) != c["text_sha256"]:
                    raise SystemExit(
                        f"{pid}: extract-3 does not give candidates.jsonl's sha256"
                    )
                text = prose(e4, p)
                if text != e4.extract(p)["text"]:
                    raise SystemExit(f"{pid}: prose() is not extract()")
                t_sha = sha(text.encode("utf-8"))
                payload_unused = {
                    "page_id": pid,
                    "revision_id": int(c["revision_id"]),
                    "domain": dom,
                    "group": x["group"],
                    "title": x["title"],
                    "cleaner_version": "extract-4",
                    "license": "CC-BY-SA-4.0",
                    "extract3_sha256": c["text_sha256"],
                    "text_sha256": t_sha,
                    "text": text,
                }
                rec = verify_rebuilt_unused_record(
                    pid, payload_unused, c, expected_unused
                )
                common.atomic_write_text(
                    unused_dir / f"{pid}.json",
                    json.dumps(payload_unused, ensure_ascii=False, indent=1),
                )
            ids = tok.encode(text, add_special_tokens=False).ids
            if x["split"] == "discovery":
                for w in arts[pid]["windows"]:
                    got = ids[w["offset"] : w["offset"] + S["window"]]
                    if sha(json.dumps(got).encode()) != w["ids_sha256"]:
                        raise SystemExit(f"{pid}: tokenizer differs from the map's windows")
                    report["checked_map_windows"] += 1
            cs = cut(ids, S["window"])
            rows.append(
                {
                    "group": x["group"],
                    "split": x["split"],
                    "domain": dom,
                    "page_id": pid,
                    "revision_id": int(cand[pid]["revision_id"]),
                    "n_tokens": len(ids),
                    "windows": len(cs),
                    **rec,
                }
            )
            wins += [
                {
                    "domain": dom,
                    "group": x["group"],
                    "page_id": pid,
                    "index": i,
                    "ids": w,
                }
                for i, w in enumerate(cs)
            ]
        p = out / f"windows_{role}.jsonl"
        p.write_bytes("".join(json.dumps(w) + "\n" for w in wins).encode("utf-8"))
        report["roles"][role] = {
            "groups": rows,
            "n_groups": len(rows),
            "n_windows": len(wins),
            "n_tokens": sum(r["n_tokens"] for r in rows),
            "windows_sha256": sha(p.read_bytes()),
        }
        print(
            f"{role}: {len(rows)} groups, {len(wins)} windows, "
            f"{report['roles'][role]['n_tokens']} tokens",
            flush=True,
        )
    common.atomic_write_text(out / "roles.json", json.dumps(report, indent=1))
    print(
        f"map windows checked: {report['checked_map_windows']}; -> {out / 'roles.json'}"
    )


def main(argv):
    common.limit_cpu()
    if argv == ["roles"]:
        return cmd_roles()
    if argv == ["build"]:
        return cmd_build(from_rebuilt=False)
    if argv == ["build", "--from-rebuilt"]:
        return cmd_build(from_rebuilt=True)
    raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
