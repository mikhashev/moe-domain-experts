#!/usr/bin/env python3
"""Stage 1.4 run driver: executes the 204 runs of SPEED-PREREG.md DRAFT 10 in the frozen
run order. One fresh --serve process per run, one GEN (ids from the manifest), QUIT.
Writes results/runs.json incrementally (every run, including failures)."""
import json, subprocess, sys, threading, time
import numpy as np
from pathlib import Path

BIN = "/home/mike/stage12b/repos/tundra2-src/engine/build/sm86-avx/tundra"
ROOT = Path("/home/mike/stage12")
PDIR = ROOT / "prompts"
OUT = ROOT / "stage14-results"
OUT.mkdir(exist_ok=True)
MODEL = ["--pack", "/home/mike/stage12/models/qwen4/pack",
         "--native", "/home/mike/stage12/models/qwen4/trunk40.gguf",
         "--ple-gguf", "/home/mike/stage12/models/qwen4/ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf",
         "--ple-io", "direct", "--expert-cache", "auto", "--prompt-cache", "0",
         "--kv", "int8", "--deterministic", "--adapt-async", "0", "--max-context", "131072",
         "--eos-ids", "248319", "--serve"]
PROFILES = {
    "native": "/home/mike/stage12b/repos/tundra2-src/terminal/data/qwen4_strp_ranks.bin",
    "gen48": "/home/mike/stage12b/repos/mde-ref/cache/results/profiles/gen48.bin",
    "gen12": "/home/mike/stage12b/repos/mde-ref/cache/results/profiles/gen12.bin",
    "hf-uniform": "/home/mike/stage12/hf_uniform_strp.bin",
    "dom_physics": "/home/mike/stage12b/repos/mde-ref/cache/results/profiles/dom_physics.bin",
    "dom_astronomy": "/home/mike/stage12b/repos/mde-ref/cache/results/profiles/dom_astronomy.bin",
    "dom_molecular_biology": "/home/mike/stage12b/repos/mde-ref/cache/results/profiles/dom_molecular_biology.bin",
    "dom_clinical_medicine": "/home/mike/stage12b/repos/mde-ref/cache/results/profiles/dom_clinical_medicine.bin",
}

order = json.loads((PDIR / "run_order.json").read_text())
manifest = json.loads((PDIR / "prompts_manifest.json").read_text())

def one_run(run: dict) -> dict:
    key = f"{run['domain']}@{run['length']}"
    ids = np.load(PDIR / manifest["ids"][key]["file"]).tolist()
    prof = PROFILES[run["arm"]]
    argv = [BIN, "--expert-profile", prof] + MODEL
    p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, bufsize=1)
    lines = []
    def pump(pipe):
        try:
            for ln in pipe:
                lines.append(ln.rstrip())
        except ValueError:
            pass
    for t in (threading.Thread(target=pump, args=(p.stdout,), daemon=True),
              threading.Thread(target=pump, args=(p.stderr,), daemon=True)):
        t.start()
    rec = dict(run)
    ready = None
    deadline = time.time() + 900
    while time.time() < deadline and ready is None and p.poll() is None:
        ready = next((ln for ln in lines if ln.startswith("READY")), None)
        time.sleep(0.3)
    rec["ready"] = ready
    if ready is None:
        rec["error"] = "no READY"
        rec["diag_line_count"] = len(lines)
        rec["diag_err_head"] = lines[:3]
        rec["diag_last5"] = lines[-5:]
        (OUT / "warmup_debug_stderr.txt").write_text("\n".join(lines), encoding="utf-8")
        p.kill()
        return rec
    seen, tokens, done, err = 0, [], None, None
    t0 = time.time()
    p.stdin.write(f"GEN 256 {','.join(map(str, ids))}\n")
    p.stdin.flush()
    deadline = time.time() + 900
    while time.time() < deadline:
        for ln in lines[seen:]:
            seen += 1
            if ln.startswith("ERR"):
                err = ln; break
            if ln.startswith("T "):
                tokens.append(ln)
            elif ln.startswith("DONE"):
                done = ln; break
        if err or done or p.poll() is not None:
            break
        time.sleep(0.3)
    rec["wall_s"] = round(time.time() - t0, 1)
    rec["n_generated"] = len(tokens)
    rec["done"] = done
    rec["err"] = err
    rec["rc"] = p.poll()
    try:
        p.stdin.write("QUIT\n"); p.stdin.flush(); p.stdin.close(); p.wait(timeout=120)
    except Exception:
        p.kill()
    rec["service_lines"] = [ln for ln in lines
                            if "expert cache auto" in ln or "expert_slots=" in ln
                            or "KV streaming" in ln or "cache hit rate" in ln
                            or ("tokens =" in ln and "read in" in ln)]
    return rec

# warm-up: its own fresh process, one GEN, QUIT. Takes the first NATIVE run (valid STRP
# profile): the raw hf-uniform file hung the engine at startup in three attempts, so it
# is never the warm-up. Cross-checks the engine's prompt-token count against the manifest.
wu = next(dict(r, rep="warmup") for r in order["runs"] if r["arm"] == "native")
wu_rec = one_run(wu)
mtok = manifest["ids"][f"{wu['domain']}@{wu['length']}"]["count"]
import re
# the engine's DONE line carries the prompt token count: "DONE <n_gen> <prompt_tokens> ..."
m = re.match(r"DONE (\d+) (\d+)", wu_rec.get("done") or "")
eng_n = int(m.group(2)) if m else None
print(f"WARMUP: engine prompt tokens {eng_n} vs manifest {mtok} -> "
      f"{'MATCH' if eng_n == mtok else 'MISMATCH — STOP'}", flush=True)
if eng_n != mtok:
    json.dump({"warmup": wu_rec}, open(OUT / "runs.json", "w"), indent=1)
    sys.exit("token cross-check failed — stage stopped")

results = []
for i, run in enumerate(order["runs"], 1):
    r = one_run(run)
    results.append(r)
    ok = "OK" if r["done"] else (r.get("error") or r.get("err") or "ERR")
    print(f"[{i}/204] {run['arm']} {run['domain']}@{run['length']} rep{run['rep']} "
          f"{ok} ngen={r['n_generated']} wall={r.get('wall_s')}s", flush=True)
    json.dump(results, open(OUT / "runs.json", "w"), indent=1)

print("RUNS_DONE", flush=True)
