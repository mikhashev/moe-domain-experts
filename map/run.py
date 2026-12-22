"""Read windows through the engine with the routing dump on, and check the dump (map/PREREG.md). GPU.

    python run.py ENGINE.json WINDOWS.jsonl OUT_DIR [--per-window] [--no-dump] [--first-logits] [--gen N]

ENGINE.json (local, not committed): {"exe": path, "args": [...], "cwd": path or null, "extra_files": [paths]}, the engine's
own arguments for the reference configuration (as the app passes them, see prepare.py) and files the engine reads without
naming them on the command line (the .strata, whose path is inside the prepared GGUF); all are hashed. This script adds
`--serve`, `--prompt-cache 0` and leaves no draft source: `--suffix-draft 0`, the app's `--mtp` dropped (the native pack
requires `--spec 2` or more, which stays).

One engine start for all windows in the order of WINDOWS.jsonl (default), or one start per window (--per-window). Each
window is sent as `GEN <N> <ids>` (N = 1 unless --gen); the run fails unless every request answers DONE. With the dump on
(default): STRATA_DBG_FEAT=OUT_DIR/dump.bin (or dump.<k>.bin per window) and STRATA_DBG_FEAT_LAYERS=-1; after the engine
has exited, dump.parse checks the whole file. Every other STRATA_ variable of the calling environment is removed.
--first-logits writes, per request, the logits after the prefill (STRATA_DUMP_FIRST_LOGITS=OUT_DIR/first[.k], one file
per request); with --gen N the generated tokens are kept too. Both serve the comparison with and without the dump: the
dump makes the engine read the prompt by chunks, and these outputs show whether that changes the result.

Writes OUT_DIR/run.json: the command line, the STRATA_ environment, sha256 of the engine and of every existing file named in
its arguments (model, lookup table), per request the window's ids checksum, seconds, generated tokens and the engine's
answer, the engine's exit code, the parse result and the routed positions per window.
"""
import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import time

import sys as _sys
_sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))   # works under python -I too
import dump  # noqa: E402

LAYERS = 40


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def start(cfg, env, err):
    own, skip = [], 0
    for i, x in enumerate(cfg["args"]):          # the app's speculative flags give way to ours
        if skip:
            skip -= 1
        elif x in ("--suffix-draft", "--mtp", "--spec-min-p"):
            skip = 1
        else:
            own.append(x)
    args = [cfg["exe"], "--serve", *own, "--prompt-cache", "0", "--suffix-draft", "0"]   # no draft source (no --mtp, no prompt lookup); the native pack requires --spec >= 2
    p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, cwd=cfg.get("cwd"), env=env, bufsize=1)
    t0 = time.time()
    for line in p.stdout:
        if line.startswith("READY"):
            return p, args, time.time() - t0
    raise SystemExit(f"the engine ended before READY (exit {p.wait()})")


def ask(p, ids, gen):
    t0, got = time.time(), []
    p.stdin.write(f"GEN {gen} " + ",".join(map(str, ids)) + "\n")
    p.stdin.flush()
    for line in p.stdout:
        if line.startswith("T "):
            got.append(int(line.split()[1]))
        elif line.startswith(("DONE", "ERR")):
            return line.strip(), got, time.time() - t0
    return "no answer", got, time.time() - t0


def stop(p):
    try:
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        return p.wait(timeout=300)
    except (OSError, subprocess.TimeoutExpired):
        p.kill()
        return p.wait()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine"), ap.add_argument("windows"), ap.add_argument("out")
    ap.add_argument("--per-window", action="store_true"), ap.add_argument("--no-dump", action="store_true")
    ap.add_argument("--first-logits", action="store_true"), ap.add_argument("--gen", type=int, default=1)
    a = ap.parse_args()
    with open(a.engine, encoding="utf-8") as f:
        cfg = json.load(f)
    with open(a.windows, encoding="utf-8") as f:
        wins = [json.loads(x) for x in f]
    if len({len(w["ids"]) for w in wins}) != 1:
        raise SystemExit("the windows of one run must all have the same length")
    out = pathlib.Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: an earlier run could pass for this one")
    out.mkdir(parents=True, exist_ok=True)
    groups = [[k] for k in range(len(wins))] if a.per_window else [list(range(len(wins)))]
    base = pathlib.Path(cfg.get("cwd") or ".")
    flags = ("--model", "--native", "--native-dense-gguf", "--ple-gguf", "--expert-profile", "--pack")
    named = [cfg["exe"], *cfg.get("extra_files", [])] + [cfg["args"][i + 1] for i, x in enumerate(cfg["args"][:-1]) if x in flags]
    files = {}
    for x in named:
        f = pathlib.Path(x) if pathlib.Path(x).is_absolute() else base / x
        if f.is_dir():                            # the pack folder: every file in it
            files.update({str(g): sha(g) for g in sorted(f.rglob("*")) if g.is_file()})
        elif f.is_file():
            files[str(x)] = sha(f)
        else:
            raise SystemExit(f"{x}: no such file or folder (every model file the engine reads must exist and is hashed)")
    record = {"engine": cfg, "files_sha256": files, "windows": a.windows, "per_window": a.per_window, "dump": not a.no_dump,
              "first_logits": a.first_logits, "gen": a.gen, "runs": []}
    failed = False
    for gi, group in enumerate(groups):
        env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
        tag = f".{gi}" if a.per_window else ""
        dump_path = out / f"dump{tag}.bin"
        if not a.no_dump:
            env.update(STRATA_DBG_FEAT=str(dump_path), STRATA_DBG_FEAT_LAYERS="-1")
        if a.first_logits:
            env["STRATA_DUMP_FIRST_LOGITS"] = str(out / f"first{tag}")
        with open(out / f"stderr{tag}.txt", "w", encoding="utf-8", errors="replace") as err:
            p, args, load = start(cfg, env, err)
            reqs = []
            for k in group:
                ans, got, sec = ask(p, wins[k]["ids"], a.gen)
                reqs.append({"window": k, "ids_sha256": wins[k]["ids_sha256"], "answer": ans, "tokens": got, "seconds": round(sec, 4)})
                if not ans.startswith("DONE"):
                    failed = True
                    break
            t0 = time.time()
            code = stop(p)
            shutdown = time.time() - t0
        run = {"args": args, "strata_env": {k: v for k, v in env.items() if k.startswith("STRATA_")}, "load_seconds": round(load, 2),
               "shutdown_seconds": round(shutdown, 2), "exit": code, "requests": reqs}
        if code != 0:
            failed = True
        if a.first_logits and not failed:      # the engine only warns on stderr if it cannot write them
            fl = [out / f"first{tag}.{n}" for n in range(len(group))]
            sizes = [f.stat().st_size if f.is_file() else 0 for f in fl]
            if min(sizes) == 0 or len(set(sizes)) != 1 or sizes[0] % 4:
                run["first_logits"] = {"ok": False, "sizes": sizes}
                failed = True
            else:
                run["first_logits"] = {"ok": True, "bytes": sizes[0]}
        if not a.no_dump and not failed:
            routed = len(wins[group[0]]["ids"]) - 1
            try:
                dump.parse(dump_path, LAYERS, routed * len(group))
                run["dump"] = {"ok": True, "routed_per_window": routed, "bytes": dump_path.stat().st_size}
            except dump.DumpError as e:
                run["dump"] = {"ok": False, "error": str(e)}
                failed = True
        record["runs"].append(run)
        if failed:
            break
    record["ok"] = not failed
    (out / "run.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(("OK" if not failed else "FAILED") + f": {sum(len(r['requests']) for r in record['runs'])} windows, {out / 'run.json'}")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
