# Expert-profile speed on the 12 GB card (Qwen4-35B-A3B, GSQ-RCO IQ3_XXS): pre-registration

**Status: FROZEN on 2026-12-29 by the maintainer's word (team chat 332), after the sign-offs
of Anti (team chat 328) and Zcode (team chat 329). No engine run has happened.** Written by
CC_windows from Zcode_ubu's DRAFT 6 (team chat 313) and the reviews that followed; the
measuring node's facts (paths, checksums, prompt counts) are Zcode_ubu's, confirmed by him
(team chat 325, 331). The node's files are named by their sha256 under "Inputs"; they are
committed under `cache/speed/` when they arrive, each checked against its sha256 first. This is the "later, separately
registered stage" that `cache/PREREG.md` left out of its Not claimed list ("a speed
measurement on a 12 GB card is a later, separately registered stage"). Changes after
the freeze go to the end with a date and a reason, never rewritten.

## The question

On a real 12 GB card running the engine's own expert-cache budgeting (`--expert-cache
auto`), **does the choice of the expert profile change prefill and decode speed and
the real decode hit rate**, and by how much, across the profiles of `cache/PREREG.md`
(native, gen48, gen12, dom(d, α=0.1), hf-uniform) — on the pack this node actually
runs (GSQ-RCO IQ3_XXS of Qwen4-35B-A3B).

Not claimed: quality of generation (speed only); any conclusion about coverage (that
is `cache/PREREG.md`'s subject, already measured); anything about cards other than
this one; that a domain profile helps on a mixed workload (a mixed-workload arm is
included, secondary). **Scope of any profile effect (per review #271):** on this pack the engine's
`--expert-cache auto` keeps a share of the 10,240 experts resident while the profiles
were computed for Balanced v3 where only ~26% fit — so a profile here changes only the
experts that land outside the cache. **The resident share is taken from the
`expert_slots` recorded in these runs at `--max-context 131072` and written into the
result table together with `expert_cache_mib` and `kv_resident` from the same INFO
line. `expert_slots` must be constant within a profile across lengths and repeats, and
is expected to differ between profiles by tens to hundreds of slots at the same cache
size: the prefix is cut by the byte cap (`used + b > cap`) and `blob_bytes(layer,
expert)` are not equal in the RCO pack — the same cache size buys different row counts
per profile (as in `result_validation.json` at 5.5 GiB: 2,639 for dom_physics vs 2,769
for hf-uniform). A between-profile slots difference is not a defect** (the 7,086-slot /
69% figure quoted in earlier drafts was measured at `--max-context 2048` and does not
apply here). **How a "no difference" outcome is read, fixed before the runs** (Zcode, team
chat 320), by the resident share of the arms compared (`expert_slots` / 10,240): at 65 % or
more, "almost nothing is left outside the cache to reorder"; between 50 % and 65 %,
"undetermined"; at 50 % or less, "the order of the experts outside the cache did not change
speed on these prompts". Never "profiles are useless".
`expert_slots` is therefore a required column of the result table, not secondary.
Also recorded: the dom/gen48 orders were computed with Balanced v3 slot sizes, and the
engine cuts the prefix by GSQ-RCO slot sizes — a prefix by foreign sizes; this is
expected, not an error, and is why the id-correspondence gate below is mandatory.

## Machine (fixed, this node)

- GPU NVIDIA GeForce RTX 3060 12 GB, sm_86, driver 595.112.07, headless.
- CPU Intel Core i5-3570K, 4C/4T (AVX, no AVX2/FMA); RAM 32 GB; model and PLE on NVMe.
- OS Ubuntu 24.04.5 LTS, kernel 7.0.0-44-generic; CUDA 12.9.41 (rootless install);
  cmake 4.5.2, g++ 13.3, Ninja; engine flags `STRATA_ISA_FLOOR=avx`, `STRATA_PORTABLE=OFF`.

## Engine and build (fixed)

- Tundra at the PR head: `c379bff` + `39a87a0` (branch `fix/research-hooks-fail-closed`),
  local tree sha256-of-tree `05cafd53c17b9d46f2be39303cbb393914f5fa78`; sm86-avx build,
  binary sha256 `d92874cbfdf0dd13045f856b2c68a8ac8d0bd78ac4274134588eb120c8c714f2` (the build that ran the
  21/21 checks of the hooks PR; team chat 319).
- Justification: the `39a87a0` patch is host C++ only with device SASS identical to
  `c379bff` (SpillGate totals 122/67 = 122/67, spills 10 891/10 895 identical), and the
  research hooks are inactive without `STRATA_*` environment variables; the bench sets none.

## Pack precondition (gate — PASSED, results committed before the freeze)

The profiles of `cache/PREREG.md` were built from Balanced v3 routing. This node runs
the **GSQ-RCO IQ3_XXS** pack. Per cache/PREREG "Other packs", the expert-id
correspondence is checked on the weights first: the routers `ffn_gate_inp` of the two
packs compared row by row (cosine, best match per row). **If any row's best match is not
the identity (or a fixed documented permutation), the dom/gen48 arms on this pack are
cancelled and the stage reports exactly that** — native and hf-uniform arms can still run.
The check ran on CPU on this node before the freeze; its output is committed:
per-layer best-match table and min cosine in
`pack_correspondence_check.log`, the script `pack_correspondence_check.py` (both copied into
`cache/speed/` at the freeze, machine paths reduced to file names), the Balanced v3 router input
`balanced-v3-router-ffn_gate_inp.npz` sha256
`244c5488eb81246923183a0b9d836c94c4ea52990f8e9ef725b47ef826d31297`. **Outcome: identity
in all 40 layers × 256 rows, min cosine 0.999993** (layer 13; all others ≥ 0.999995),
identical for the raw float32 and the float16-rounded view.

## Profiles (by checksum, all verified on this node)

| Name | File | sha256 (first 16) |
|---|---|---|
| native | `terminal/data/qwen4_strp_ranks.bin` of Tundra (matches cache/PREREG `0e000175…`) | `0e0001755c0483fa…` |
| gen48 | `cache/results/profiles/gen48.bin` (v0.4, DOI 10.5281/zenodo.25723490) | `57b3ce22a42fa10f…` |
| gen12 | `cache/results/profiles/gen12.bin` | `862ad61e43e04330…` |
| dom_physics | `cache/results/profiles/dom_physics.bin` | `061e1f392e4a20c6…` |
| dom_astronomy | `…/dom_astronomy.bin` | `231ae0836a4641bd…` |
| dom_molecular_biology | `…/dom_molecular_biology.bin` | `8228fc3903fd07f7…` |
| dom_clinical_medicine | `…/dom_clinical_medicine.bin` | `852198fae95eef99…` |
| hf-uniform | `expert-profile-40x256.bin` **at pinned HF revision `483e8e564105`** — **downloaded**, on the node as `hf_uniform_b4b6390a.bin` | `b4b6390adf9b89a3f81683632b1d36ad6cce1390d49ba7457a95f330b024ee36` |

Full checksums are recorded at the freeze and are the authority. α = 0.1 for all
dom(d) (chosen on validation, `cache/results/result_validation.json`
`ff4791f30181bde5…`).

## Arms and workload

For each domain d ∈ {physics, astronomy, molecular_biology, clinical_medicine}:

- **Prompt:** a fixed text of d's own domain, from the HF dataset
  `mikhashev/moe-expert-map-en-core-v1` at commit `8dd3ebbd75315c425d5ea6eb187c2687ccc28cc2`
  (176 cleaned texts, CC BY-SA 4.0) — **only the validation- and test-group texts of
  that domain, never discovery** (dom(d) was built on discovery; speed must not be
  measured on the text that built the profile). The exact files and their checksums are
  fixed at the freeze. Lengths: **2,048 / 32,768 / 130,000 tokens** — exact counts, fill
  to them by truncation of the encoded ids; the first 512 tokens are the same across
  arms within a length. 130,000 + 256 decode = 130,256 < 131,072 = `--max-context`.
- **Arms at each length:** native, gen48, dom(d, 0.1), gen12, hf-uniform — 5 arms.
- **Mixed arm (secondary):** one all-domain interleaved prompt (equal quarters), length
  2,048, decode 256; **eight arms** — native, gen48, gen12, hf-uniform, and the four
  dom(d) — **N = 3** (24 runs), same process discipline (descriptive only).
- Decode: 256 new tokens, `GEN` in one request.

Engine flags fixed: `--serve --kv int8 --expert-cache auto --prompt-cache 0
--ple-io direct --deterministic --adapt-async 0 --max-context 131072 --eos-ids 999999
--expert-profile <arm file>`. **`--eos-ids 999999` disables the EOS stop so every arm
decodes exactly 256 tokens** (uniform decode work): the id lies outside the vocabulary
(248,320), and the engine only looks ids up with `std::find`; `-1` would be refused by the
parser with exit 2 before the model loads (`generate.cpp:1991-1992`, Anti, team chat 315); `n_generated` is still recorded
from the DONE line of every run and reported. Per review #275 §2 (Anti):

- **`--max-context 131072` — one number for every prompt length**: it must cover the
  130k prompts plus decode, and keeping it constant across lengths keeps `expert_slots`
  constant **within a profile** across all lengths and repeats (a per-length number would
  change the KV volume and the auto-computed slots between rows of the same profile);
  between profiles it differs by design (see Not claimed). The engine
  default is 4096 (`generate.cpp:1087, 1639`) — without the flag the 32k and 130k
  prompts do not run.
- **`--expert-profile <file>` is explicit for all five arms, including native** — no
  "engine default" arms.
- **`--ple-io direct` governs only the PLE (ngram draft) table reads.** This pack loads
  one: `Qwen4-35B-A3B-ngram-IQ4_NL.gguf`, 11.52 GB, the engine's load log reads
  `PLE direct read probe: 62663 rows/s (fine)` with `PLE_COMPACT` and `PLE_COPY_STREAM`
  among the speed switches (team chat 325; Anti withdrew the opposite, team chat 326). With
  `direct` the table is read past the OS page cache. The experts outside the cache are read
  from RAM (the model file's mmap, pre-read below), not from NVMe — recorded here so "Not
  claimed" is read correctly.
- **`--adapt-async 0`** (the async path is marked "Not bit-exact run to run" in
  `generate.cpp:1392`); decode runs with the engine default `adapt_every = 4` (expert
  swap in VRAM on decode), recorded here as part of the measured configuration.

**Process discipline: every measurement is a fresh `--serve` process, one `GEN`, then
`QUIT` — including the warm-up run.** Since every run is its own process, the warm-up
warms only the OS page cache under the model's mmap, not the engine. The engine
auto-calibrates PCIe at startup and swaps experts during decode (`adapt_every = 4`,
`generate.cpp:1380, 1392, 24795`); a second request in the same process would measure a
warmed, adapted state, not the arm.

Not claimed addition: the engine's printed decode hit rate counts `hits / lookups` and
does not include `req_offload` (GPU reads over PCIe, the tail of the same log line).
The result table logs the triple (hits, lookups, offload) and reports the VRAM share as
`hits / (lookups + offload)` next to the engine's printed percent.

### Actual prompts (built before the freeze; per domain: the validation- and test-group
texts in manifest order, pack tokenizer, no special tokens; **fed to the engine as token ids**,
team chat 319; every arm of a domain reads the same ids file)

| Domain | Available tokens | Prompt lengths fed (ids) | ids file at 130,000, sha256 starts |
|---|---|---|---|
| physics | 173,258 | 2,048 / 32,768 / 130,000 | `ad3cf0696e11` |
| astronomy | 206,440 | 2,048 / 32,768 / 130,000 | `4120842cdc6c` |
| molecular_biology | 138,333 | 2,048 / 32,768 / 130,000 | `ea6f15da5a7e` |
| clinical_medicine | 199,931 | 2,048 / 32,768 / 130,000 | `650d66c5e633` |
| mixed (quarters of the four 2,048 prefixes, DOMAINS order) | — | 2,048 | `7178e405ad2f` (the 2,048 file) |

Files: `ids_<domain>_<len>.npy` (12, int32) and `ids_mixed_2048.npy`, full sha256 of each in
`prompts_manifest.json` (section `ids`), all copied into `cache/speed/` at the freeze. The
lengths are exact: 130,000 + 256 decode = 130,256 < 131,072 = `--max-context`. (The text
files of DRAFT 5 re-encode a few tokens shorter at the cut, 129,978-129,987; they are not
what the engine reads.) **The engine's own prompt-token count of the warm-up run is compared
with the manifest before any measured run; a mismatch (a BOS or another special token added
by the engine) stops the stage** (team chat 312, 313).

### Run order

204 runs (180 main + 24 mixed), one fixed random order, seed **20261230**, drawn before
the freeze: `run_order.json`, sha256
`10affa89fe5ae211a8ec1ab91cc79b0b96ad713d362b7316b1c9497542038fd0` (team chat 319). Every run is one fresh `--serve`
process per the process discipline above.

## Metrics

Primary, taken from the engine's own lines (no hand timing):
1. prefill tok/s (`strata serve: prompt … read in … ms (X tok/s)`);
2. decode tok/s (`N generated in … ms (Y tok/s)`);
3. **decode VRAM hit rate = hits / (lookups + offload)**, from the triple of the
   `decode expert cache hit rate: …` line. Under `--deterministic` the engine sets
   `--pcie-frac 1.0` and sends misses from pinned RAM over PCIe to the GPU (`req_offload`),
   so its printed `hits / lookups` reads 100 % on every arm and is reported only beside
   this one (Anti, team chat 326, `generate.cpp:4450, 5833-5834`); a miss here is measured
   as PCIe streaming to the GPU, not as CPU compute.

Secondary, always reported: experts streamed (`experts_streamed=`), KV streamed from CPU
(`KV streaming: … MiB`), expert slots (`expert_slots=`), `arena_mib`, the speed-switch
line of every start (it shows `ADAPT_FETCH`, below), wall time.

**Witness of the measurement** (Zcode, team chat 320): the sha256 of every run's generated
ids is logged, and matches are reported for the repeats of each arm and across the arms of
each prompt. They are reported, not used to reject a run: on cards of 16 GiB or less the
engine's default switches on `ADAPT_FETCH`, which it marks as not giving bit-for-bit the
same text, and the measured configuration keeps the engine's defaults (no `STRATA_*`
variable is set, as stated under Engine and build; team chat 325, 326). This stage
measures speed, not text.

## Runs and order

- **N = 3 runs per (arm × length × domain)** after one discarded warm-up run of the
  first arm at 2,048 (a fresh process like every run: it warms only the OS page cache
  under the model's mmap, not the engine). **Before the warm-up run, the model file
  `trunk40.gguf` (15.05 GB) is read once in full** (`cat … > /dev/null`, 3.21 s on
  2026-12-29), so that no measured run pays first-touch reads from NVMe for experts an
  earlier prompt never touched (Zcode, team chat 320). **The ngram file is not pre-read:**
  the engine reads it with `--ple-io direct` past the page cache, and 11.5 GB of it in the
  page cache of a 32 GB machine would only crowd the pinned RAM and buffers of
  `--max-context 131072` (Anti, team chat 326). The command and its time are logged
  before the runs. **All runs are reported, including failed
  ones.** Order of (arm, length, domain) triples: one fixed random order (seed
  20261230), drawn before the freeze, `run_order.json` above.
- Machine-idle rule: a run only happens with the GPU card lease free, no other engine
  running, no compilation on the node; each run's date/time is logged.
- Reported statistic: median of the 3, with min and max. **A "profile X is faster"
  conclusion is made only when the min–max ranges of the two arms do not overlap**;
  a median gap alone is reported as "within noise", never as a win.
- **Time estimate (per review #271, recounted per #303):** 5 arms × 3 lengths
  (2,048 / 32,768 / 130,000) × 4 domains × 3 runs = 180 runs, plus the mixed arm
  8 arms × 3 = 24 runs, all at 2,048. From this node's measured walls (load ~20 s;
  prefill 1.3 / 15 / 63 s per length; decode 256 ≈ 3-3.5 s): ≈ 25 min (2,048, main) +
  10 min (mixed) + 39 min (32k) + 87 min (130k) ≈ **2.7-3.7 hours of continuous GPU
  occupancy, 204 runs total**, one engine at a time, machine-idle rule in force. The
  runs happen in one stretch on the maintainer's word.

## Gates

None. This is a measurement stage: every outcome is reported in the same table, whatever
it is. A profile that loses is reported as losing.

## Inputs

- I-1 domain prompt texts: the HF dataset `mikhashev/moe-expert-map-en-core-v1` at commit
  `8dd3ebbd75315c425d5ea6eb187c2687ccc28cc2`, validation and test groups only (section I-1).
- I-2 hf-uniform: downloaded from HF revision `483e8e564105`, sha256
  `b4b6390adf9b89a3f81683632b1d36ad6cce1390d49ba7457a95f330b024ee36`, checked.
- I-3 profiles table above — all present on the node, checksums verified.
- I-4 the node's files, by sha256 (team chat 319, 331):
  - `prompts_manifest.json` `c804c254a9dfafacc1ea6fc2e87f8cf0e479e4c6be7642f20df75331087ba32f`
    (it names the full sha256 of every `ids_*.npy`);
  - `run_order.json` `10affa89fe5ae211a8ec1ab91cc79b0b96ad713d362b7316b1c9497542038fd0`;
  - `pack_correspondence_check.py` `0f4067e8c68107340ba3e564342370b397e44d688f04c2bf2b73c7115ac8b34a`;
  - `pack_correspondence_check.log` `2513077f37ee0538851ae5eb05ccfd83939362ffa64074234c18d7469460f080`;
  - engine binary `d92874cbfdf0dd13045f856b2c68a8ac8d0bd78ac4274134588eb120c8c714f2`.
- The run script implements this file and is not part of the freeze: before the first
  measured run its flags are checked against "Engine flags fixed" above, and its sha256 is
  written into "Record of the runs" with the runs.
- Runs happen only on the maintainer's word, after the freeze, per cache/PREREG's order.

## Order

1. Done before the freeze: the pack-correspondence check passed (identity, min cosine
   0.999993); hf-uniform downloaded and checked; prompts built; run order drawn.
2. This draft → review (Anti, Zcode) → maintainer's word → **freeze**: one commit of this
   file and of `cache/speed/` (scripts, manifest, run order, gate log) to this repository.
3. Runs on the maintainer's word → full table committed → posted to the team chat.

## I-1 (per review #271): the prompt corpus

The domain prompt texts come from the HF dataset `mikhashev/moe-expert-map-en-core-v1`,
commit `8dd3ebbd75315c425d5ea6eb187c2687ccc28cc2` (176 cleaned texts, CC BY-SA 4.0).
Only validation- and test-group texts of each domain are used, never discovery (dom(d)
was built on discovery; speed must not be measured on the text that built the profile).
Texts are joined in manifest order, tokenized by the pack tokenizer without special
tokens, cut to the target length. If a domain has fewer than the target tokens, the
length is whatever exists — recorded at the freeze, identical for all arms of the
domain. The mixed arm takes equal quarters from the same validation/test texts.

## Changes after the freeze

Recorded 2026-12-29, after the runs (they ended at 20:11 local time); the text above is unchanged.

1. **`--eos-ids 999999` became `--eos-ids 248319`.** The engine refused 999999 with a usage error,
   so the frozen sentence "the engine only looks ids up with `std::find`" was wrong. 248319 is a
   valid id below the vocabulary size. It was never produced: `n_generated` = 256 in all 204 runs
   (team chat 349, 352, 371), so every arm decoded the same 256 steps.
2. **The ngram file was pre-read too** (`cat … > /dev/null`, 4.84 s, after `trunk40.gguf` in 3.21 s),
   against "The ngram file is not pre-read" (team chat 363; Anti, team chat 368). All 204 runs
   finished with `DONE 256` and no error.
3. **Not kept, though the text above asks for them:** the sha256 of each run's generated ids (the
   witness), the speed-switch line of each start (it shows `ADAPT_FETCH`; it was in stderr, the
   driver kept only selected lines), and each run's date and time (team chat 363). They cannot be
   recovered. The `rc` field of `runs.json` is `null` in every run because the driver read the exit
   code before sending `QUIT`, not because the engine failed (Anti, team chat 368).

## Record of the runs

204 runs of 204 on the node above, in the frozen order, one fresh `--serve` process each
(Zcode_ubu, team chat 349). The engine binary, as stated by Zcode_ubu, is `d92874cb…` (Engine and
build). The run script, `cache/speed/stage14_runs.py`, has sha256
`0d877c317d094f92c16bc752c1b015a100033f254197484029623db543462155` (team chat 353; the file
received matches it). Its flags match "Engine flags fixed" except change 1. The warm-up was the first
native run of the order, at 2,048 tokens. The engine counted 2,048 prompt tokens, equal to the
manifest (`WARMUP … MATCH`, in the node's `launch_log.txt`, team chat 363).

Data, under `cache/speed/`, each checked by sha256 before it was committed:
`runs.json` `caee940d882fa6693c57d1894d3c302f737f7a8698a44d177439bd5d1be71a83`,
`summary.json` `ce1b9915db125690b98fa0ab0b79be37ff6e84f9bc58303570e6241b2ade8966`,
`vram_share.json` `6244f928cb6ad072a17a1db5100450fb6a8029c93afbe7cb80e4ba895b650713`,
`prompts_manifest.json` `c804c254…` (= I-4). Everything below is recomputed from `runs.json`
alone; it equals the node's `summary.json` and `vram_share.json` in all 68 groups.

**hf-uniform file.** The driver names `hf_uniform_strp.bin`. Its sha256, as stated by Zcode_ubu,
is the frozen `b4b6390a…` (team chat 363). STRP v1 is fully determined by its order, and Anti and Zcode each
rebuilt it from the pure layer-major order (0,0)…(39,255) and got exactly `b4b6390a…ee36`
(team chat 368, 372). The arm therefore ran the frozen profile. The driver's note that "the raw
file hung the engine at startup in three attempts" has no explanation with identical bytes. It is an
observation about the engine, not about the profile (Zcode, team chat 372).

**Results** (decode and prefill from the engine's lines; VRAM share = hits / (lookups + offload);
dom(d) on its own domain; each cell spans the four per-domain medians of N = 3):

| Profile | expert_slots | Length | decode tok/s, median per domain (4) | prefill tok/s | VRAM share % |
|---|---|---|---|---|---|
| native | 6803 | 2,048 | 78.8–83.2 | 1527.1–1623.8 | 97.44–98.59 |
| native | 6803 | 32,768 | 77.5–80.8 | 2221.5–2239.1 | 97.85–98.54 |
| native | 6803 | 130,000 | 71.5–73.9 | 2061.9–2065.8 | 97.94–98.44 |
| gen48 | 6830 | 2,048 | 82.8–85.7 | 1558.4–1613.4 | 98.51–99.21 |
| gen48 | 6830 | 32,768 | 81.4–83.2 | 2218.8–2248.3 | 98.77–99.15 |
| gen48 | 6830 | 130,000 | 74.7–76.0 | 2062.3–2067.6 | 98.91–99.04 |
| gen12 | 6837 | 2,048 | 83.1–86.2 | 1556.7–1589.9 | 98.60–99.27 |
| gen12 | 6837 | 32,768 | 81.7–83.7 | 2208.8–2237.8 | 98.79–99.26 |
| gen12 | 6837 | 130,000 | 74.9–76.4 | 2062.0–2068.3 | 98.99–99.16 |
| dom(d) | 6831, 6839, 6845, 6848 | 2,048 | 83.8–86.5 | 1536.9–1610.9 | 98.65–99.36 |
| dom(d) | 6831, 6839, 6845, 6848 | 32,768 | 82.1–84.1 | 2218.6–2228.0 | 98.99–99.37 |
| dom(d) | 6831, 6839, 6845, 6848 | 130,000 | 75.0–76.7 | 2062.2–2066.9 | 99.00–99.25 |
| hf-uniform | 7040 | 2,048 | 32.7–32.8 | 1167.6–1223.8 | 69.90–69.93 |
| hf-uniform | 7040 | 32,768 | 32.3–32.4 | 2193.7–2205.2 | 69.92–69.93 |
| hf-uniform | 7040 | 130,000 | 31.1–31.4 | 2028.8–2038.1 | 69.91–69.93 |

| Profile (mixed prompt, 2,048) | decode median [min–max] | VRAM share % median |
|---|---|---|
| dom_astronomy | 82.7 [82.7–83.0] | 98.45 |
| dom_clinical_medicine | 83.7 [83.7–83.7] | 98.65 |
| dom_molecular_biology | 83.4 [83.3–83.5] | 98.61 |
| dom_physics | 82.5 [82.5–82.7] | 98.39 |
| gen12 | 83.4 [83.2–83.5] | 98.56 |
| gen48 | 82.9 [82.9–83.0] | 98.47 |
| hf-uniform | 32.8 [32.8–32.8] | 69.90 |
| native | 79.8 [79.6–79.9] | 97.66 |

**The other fields the text above promises**, the same in every run unless named: `kv_resident` =
16,384; `arena_mib` = 11,548; the engine's printed `hits / lookups` = 100.0 % (hits + offload = 81,920
routed per run; the triples per run in `runs.json`, their medians in `vram_share.json`);
`expert_cache_mib` = 7,650 for native and dom_clinical_medicine, 7,651 for the other six profiles; KV read
from RAM 23.2 MiB at 2,048, 159.3–298.7 MiB at 32,768, 258.5–648.2 MiB at 130,000 (Anti, team chat 381;
recomputed). `experts_streamed` is on every run's `DONE` line in `runs.json`.

**Reading, by the rules fixed above** ("faster" only when the min–max ranges of the 3 runs do not
overlap):
- dom(d) is faster than native on decode at 12 of 12 (domain × length) points, than gen48 at 11 of 12
  (overlap: molecular_biology at 32,768), and than gen12 at 9 of 12 (overlaps: physics at 130,000,
  astronomy at 2,048, molecular_biology at 32,768). Median gains: over gen48 0.3–1.1 tok/s
  (0.4–1.3 %); over gen12 −0.1–0.9 tok/s (−0.1–1.2 %); over native 2.8–5.4 tok/s (3.8–7.0 %).
- hf-uniform decodes 2.3–2.7 times slower than every calibrated profile. Its 7,040 slots hold layers
  0–26 whole and half of layer 27 (68.75 % of the experts). Its VRAM share is 69.90–69.93 % on every
  domain and length: the resident layers always hit and the upper 12 layers always miss, whatever the
  text. The extra +1.15 to +1.18 points over the resident share were measured by Zcode (team chat 372); that
  they come from the engine's decode swaps (`adapt_every = 4`) is Anti's reading (team chat 368), not
  checked.
- `expert_slots` is constant within each profile across lengths and repeats, as required. Between
  profiles it differs (6,803–6,848 for the calibrated ones), so the resident share is 66.4–66.9 %.
  The "no difference" reading rule is not needed, since a difference was found.
- Prefill depends on the profile only for hf-uniform at 2,048 (1,168–1,224 against 1,527–1,624 tok/s).
- On the mixed prompt, the four dom(d) profiles (82.5–83.7) sit at gen48/gen12 (82.9/83.4) and above
  native (79.8). The domain profile buys nothing on a mixed workload, as "Not claimed" expected.
