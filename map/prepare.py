"""Prepare a Qwen4 .strata pack for the main Strata engine exactly as the Strata app does on NVIDIA (map/PREREG.md, stage 2).

    python prepare.py STRATA_SOURCE_DIR MODEL.strata PLE.gguf TOKENIZER_DIR OUT_DIR

Calls the app's own `qwen4_main_prepare` from STRATA_SOURCE_DIR/terminal/setup.py (a checkout of the release tag): the
dense half to a GGUF with Q4S_ROT=0 (the experts stay in the .strata, whose absolute path is written into the GGUF; do not
move or rename the .strata afterwards), the engine pack (`iq_pack.py --compat-bf16`, `qwen4_strata_pack_fix.py --q4s`), and
the expert profile. No draft layer and no picture reader. Then prints the engine arguments the app would use
(`qwen4_family.main_engine_args`) and writes OUT_DIR/prepared.json with the sha256 of every file made.
Run it with a Python that has numpy, zstandard, pyyaml and regex; it needs no GPU.
"""
import hashlib
import json
import pathlib
import sys


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(src, strata, ple, tok_dir, out):
    src, strata, ple, tok_dir, out = (pathlib.Path(x).resolve() for x in (src, strata, ple, tok_dir, out))
    sys.path[:0] = [str(src / "terminal")]
    import setup                                  # the app's own setup module, from the tag
    from strata_control import qwen4_family
    tier = qwen4_family.build_of_file(strata) or "Balanced"
    paths = qwen4_family.main_paths(out, tier, out_dir=out)
    tok = {n: str(tok_dir / n) for n in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json")}
    res = setup.qwen4_main_prepare(paths, strata, ple, tok, None, None, build=tier)
    if not res.get("ok"):
        raise SystemExit(f"preparation failed: {res}")
    args = qwen4_family.main_engine_args(paths, ple, build=tier, backend="cuda")
    made = sorted(p for p in paths["dir"].rglob("*") if p.is_file())
    record = {"strata_source": str(src), "tier": tier, "strata": str(strata), "strata_sha256": sha(strata), "ple_sha256": sha(ple),
              "app_engine_args": args, "files": {str(p.relative_to(paths["dir"])): sha(p) for p in made}}
    (out / "prepared.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps({"app_engine_args": args, "files": len(made)}, indent=1))


if __name__ == "__main__":
    if len(sys.argv) != 6:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
