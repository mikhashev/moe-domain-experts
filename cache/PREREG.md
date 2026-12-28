# Domain expert-cache profiles from the open map: pre-registration (frozen 2026-12-28)

A secondary, pre-registered analysis of the frozen data of the open expert map v0.3 (`map/PREREG.md`, items 14 to 19). No engine run, no new text, no GPU. Changes after the freeze are added at the end with a date and a reason, never rewritten.

## The question

On a card that holds only part of the experts, the engine fills its expert cache once, at start, with the first pairs (layer, expert) of a ranked profile, and does not evict (`engine/src/core/expert_cache.cpp:821`, "no eviction, deliberately"; the sized-slot walk in `engine/src/program/generate.cpp:12597-12611` of Tundra `c7da096`, the same logic as Strata). **Does a profile ranked by one domain's routing cover more of that domain's routed lookups than a profile ranked by general routing over all four domains, at the same byte budget?** And is the gain large enough to matter.

Not claimed: tokens per second (only coverage is computed; speed needs a card with less memory than the experts, which this CPU protocol does not measure: a speed measurement on a 12 GB card is a later, separately registered stage); routes on a partial cache (the records were taken with all 10,240 experts resident on a 32 GB card, and the engine itself notes that experts computed on the CPU round differently from the GPU, `run1/stderr.txt:28-30`, so on a 12 GB card the routes can differ slightly from the records); decode (the records are prefill); any pack other than Balanced v3 (see "Other packs"); any card other than the one the budget is derived for; that a domain profile is safe or helpful in a mixed workload.

**Disclosure.** The test split was opened once in v0.3 for the map's endpoint A_d (item 19): we already know that the selected experts S_d are used more in their own domain's test groups. A positive difference here is therefore expected; what this analysis adds is its size in cache terms, against a general profile and against the profile the engine actually used. Validation and test were never used for any cache quantity.

## Data (frozen, by checksum)

- `records.npz` sha256 `dc36f3333abb93a23ec2d04f14116ce8ff2f3eb8a72c17a070cab5f933312111` (352 windows, schema 4).
- `manifest.json` sha256 `85cad4ff2217f9cc2879075fd518159948f3e5d6bc577a56891943e32c7550a2` (groups, domains, splits, window order).
- The pack's expert sizes: `pack/native_experts.txt` of the prepared Balanced v3 pack, sha256 `faea24f606a491e4469004641ac3cff74560530d0a4fe84572ffdacee40ec735`. Each `sk` line is `sk layer expert gu_code dn_code dn_off body_bytes [sxd_off]`; **body_bytes is the sixth number after `sk`** (the seventh whitespace-separated field), as `expert_layout_load` reads it (`engine/src/kernels/cpu/expert_layout.cpp`). Body bytes run from 1,654,784 to 2,703,360.
- Only the mask **all** is used. Counted positions are 256 to 1,022 of each window, as in the map.

## Coverage

**Definitions, in float64.** f_all[w, l, e] = hits / n of window w (mask all), exactly as `window_metrics` in `map/analysis.py:66-70`; a group's value is the mean of its two windows, as `group_values` (`:72-76`). f̄ over a set of groups is the mean of the group values taken in the order of `manifest.json`'s window order (first appearance of each group). These are the map's own definitions; the order is fixed so that two implementations break ties at the budget edge identically.

For a group g and a set C of pairs: **cov_g(C) = Σ_{(l,e) ∈ C} f_all[g, l, e] / 320**, where 320 = 40 layers × 8 routed experts per token. It is the share of the group's routed lookups whose expert is resident in a frozen cache holding C. It equals the engine's static hit rate on these positions, if residency is all that decides a hit.

**From a profile and a budget to C.** A profile is an order over the 10,240 pairs. For a byte budget B, C is the longest prefix of the profile whose summed slot bytes stay within B. A pair's blob is the 256-byte Q4S header plus its body bytes (`blob_bytes`), its slot is `slot_stride(blob) = ceil(blob / 256) · 256` (here equal to the blob: every blob is a multiple of 256), and the walk **stops at the first pair that does not fit** (it does not skip it), as the engine does (`if (used + b > cap) break;`, `generate.cpp:12601`). Slot guard 0 (the default, no `STRATA_MMQ_DIRECT`). All 10,240 pairs take 21,781,544,960 bytes = 20.286 GiB this way; a slot is 1,655,040 to 2,703,616 bytes. The tests check both totals.

**Scope of this model.** A global prefix is how the engine fills a **partial** cache: per-layer slots are off by default (`expert_cache_per_layer = false`, `generate.cpp:1243`) and are switched on by the engine only when every expert fits (`:12323-12327`, `:12536-12550`). Our corpus run's log says "R4.2g PER-LAYER" because on a 32 GB card all 10,240 fit; that does not apply to the budgets here.

## The budget

**Primary point B\* = 5.5 GiB**, written down now, as an approximation of the **decode-time** expert cache of a 12 GB card running this pack:
- 12.0 GiB total;
- minus 5.08 GiB that the engine had in use before the cache was sized, in our own corpus run (log: 31.9 GiB card, "expert cache auto: 26.82 GiB free"): weights outside the cache, key/value cache at 4,096, buffers;
- minus the reserve the engine would keep on a 10-12 GiB card under Windows: `kWddmFloor10To12GMib` = 960 MiB plus `kWddmLateAllocMib` = 192 MiB (`include/strata/core/low_vram_rules.hpp:42-64`); our 32 GB log printed 1,280 + 192 MiB because that card is in the 16 GiB+ class;
- = 5.80 GiB under Windows. Under Linux the reserve is smaller, and a speculative-draft head (DFlash-2, Tundra's default for this model) takes about 0.5-0.7 GiB more; **5.5 GiB** is kept as one round point between the two, fixed before any coverage is computed.

**The prompt path borrows part of the cache.** During prefill, the engine lends the tail of the cache to the prompt buffers (our log: "the prompt path borrows 486 CUDA0 cache slots (1.22 GiB)"), so on this card a prefill would see about 4.3-4.6 GiB. Our records are prefill. Therefore **B = 4 GiB is a registered second point**, not only a curve point: the pass rule below is applied there too, and the outcome is read as follows, written now: passes at 5.5 and at 4 → "holds at both"; passes at 5.5 only → "holds at the decode cache size, not with the prompt path's borrow"; passes at 4 only → reported as such, and the gate is still decided at 5.5. At 4 GiB the same single α is used, the one chosen on validation at B\*.

This is still not what the engine would compute on a real 12 GB card (optional buffers differ; Tundra's matrix marks Qwen4 on 12 GiB as unverified). The approximation fixes where the points sit; it is not tuned to any result.

**Grid (secondary): B ∈ {2, 4, 5.5, 8, 12, 16} GiB.**

## Profiles

All built from **discovery groups only**, except the controls that are fixed files and the ceiling.

| Name | Order | Role |
|---|---|---|
| **dom(d, α)** | by s = f̄_d + α · f̄_all, descending; f̄_d = mean f_all over d's 12 discovery groups, f̄_all = mean over all 48; ties by f̄_all, then (layer, expert) | the candidate |
| **gen48** | by f̄_all, descending; ties by (layer, expert) | **primary comparison** |
| **gen12** | as gen48 over 12 discovery groups, the first 3 of each domain in the draw order (`draw.json`) | equal-budget control |
| **neighbour(d)** | dom(neighbour of d, α), with the same α | secondary |
| **native** | `qwen4_strp_ranks.bin`, sha256 `0e0001755c0483faeab341816dbc47e98e0cfc465b4e1d64530f6e43b8b5a628`: the profile the engine was given in the corpus run (byte-identical to `terminal/data/qwen4_strp_ranks.bin` of Tundra `c7da096`) | **gate comparison** |
| **embedded** | `sq.expert_profile_strp` from Section 1 of the Balanced v3 `.strata`, extracted with Tundra's `extract_qwen4_strp.py --sort p_hit` (its default) **before any coverage is computed**, its checksum recorded; included only if its order differs from native | secondary |
| **uniform** | expert-major (0,0), (1,0), (2,0) …: what Tundra's `write_uniform_profile` writes on CUDA | floor |
| **hf-uniform** | layer-major (0,0), (0,1) …: `expert-profile-40x256.bin` from `alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF`, sha256 `b4b6390adf9b89a3f81683632b1d36ad6cce1390d49ba7457a95f330b024ee36` | floor |
| **oracle(d)** | by mean f_all over d's 16 groups **of the split being scored** (in-sample) | ceiling, descriptive only |

A STRP file's order is its ranked list as `read_expert_profile` reads it.

## α, chosen on validation

α ∈ {0, 0.1, 0.25, 0.5, 1, 2, 4, 8}. (Since f̄_all = (f̄_d + 3 f̄_others)/4, at α = 0.5 the other domains already weigh 1 : 3 against d, so the small values are needed.) On **validation**, for each α: Δ_d(α) = mean over d's 16 validation groups of cov(dom(d, α)) − cov(gen48), at B\*; the chosen α maximises the mean of Δ_d(α) over the four domains, ties to the smaller α. One α for all domains. The whole validation table is committed before test is read. Large α moves dom towards gen48, so a bad α cannot be hidden: it shows as Δ near 0.

## The test (on test, once)

For each domain d, on its 16 test groups, paired by group:
- **D_g = cov_g(dom(d, α)) − cov_g(gen48)** at B\*; statistic: the mean of D. **Exact sign-flip test**, one-sided, all 2^16 sign vectors: p = #{s : mean(s · D) ≥ mean(D) − 10⁻¹² · max(1, |mean(D)|)} / 65,536.
- **D′_g = cov_g(dom(d, α)) − cov_g(native)**, the same test.
- A contrast **passes** if its mean > 0, p ≤ 0.0125 (Bonferroni over four domains), and mean ≥ **1.0 percentage point** of lookups. The threshold is fixed now; for scale, the engine's own cost model prices an expert no cache holds at about 190 ms per unit of routed mass (`generate.cpp:8481`, a constant fitted on another card, quoted as an anchor, not measured here), so one point is on the order of 2 ms per token.
- A domain **passes** if both D and D′ pass.
- **Gate 1 (the plan's):** positive if at least 3 of 4 domains pass; then the domain profiles are published and the method is carried to other models. Otherwise the plan's science branch is next.
- **The outcome is reported in two parts, always:** "domain against general" (D) and "domain against native" (D′), per domain. A domain that passes D and fails D′ is reported as "beats the general Wikipedia profile, not the engine's own profile", not as "no use". A win over native is **not** attributed to the domain: native was calibrated on another workload, probably decode; the domain claim rests on D (same corpus, same mode).

## Secondary, exploratory, no route to success

1. Coverage curves over the grid, every profile, every domain, validation and test.
2. dom(d) against neighbour(d) and against gen12 on d's groups.
3. Per-byte orders: dom and gen48 ranked by score / slot bytes, and embedded with `--sort per_byte`.
4. **The cost of the wrong profile:** dom(d) on the test groups of the other three domains, against gen48 and native, at B\* and 4 GiB. A profile offered as "use it when you read physics" must say what it costs on other text.
5. The share of D that comes from pairs in S_d (the map's selected sets) and from pairs outside it.

(The adaptive swap `a_pick` is left out: the engine does not run it while it reads a prompt, `generate.cpp:24795`, `!in_prompt_read`, and our records are prompt reads.)

## Other packs

The profile is for **Balanced v3** only, and its files say so. Before it is offered for any other pack (Tundra's default GSQ-RCO IQ3_XXS among them), the correspondence of expert ids is checked on the weights: the router rows `ffn_gate_inp` of the two packs compared row by row (cosine, best match per row). The packers do not reorder experts (`qwen4_strata_to_gguf.py:205` carries `mlp.gate.weight` without a row permutation; `qwen4_strata_pack_fix.py:77-80` requires `eid == i % n_expert`); the weight check confirms it on the files. This is a separate note, on weights only, and it may run before this protocol is frozen.

## Code and outputs

`cache/coverage.py`, MIT, with tests on synthetic records: a profile that holds every pair gives coverage 1; the prefix walk stops at the first pair that does not fit; the sign-flip p of a known vector; Σ slots = 21,781,544,960 bytes on the real `native_experts.txt`; body bytes read from the right column.

`result_validation.json` and `result_test.json` carry, for every domain, profile and budget point, **all 16 per-group values cov_g**, so that means, D_g, D′_g and p can be recomputed from the JSON alone, without `records.npz`. Profiles (STRP v1, 81,944 bytes), tables and curves: CC0, published with the result whatever it is.

## Order

1. Draft → review (Anti, Zcode) → maintainer's word → **freeze this protocol** (commit, checksum).
2. `coverage.py` and its tests → review → **commit, checksum of the code** → extract `embedded` (checksum).
3. Validation: α chosen, the whole table committed.
4. Test, once; result committed.
5. Publication on the maintainer's word.

No coverage on validation or test is computed before step 2 is committed: the code that chooses α is fixed before it runs, as `analysis-1` was in the map (its item 16).

## Changes after the freeze

(none yet)

## Record of the runs (added after them, nothing above changed)

1. **Freeze**, commit `234d55e`, this file sha256 `1471e5b963fc7b670cce3516b56c68098a4610ddbc9ead26ac3d9882d3473254` (maintainer's word, team chat 39, after Anti and Zcode signed DRAFT 3, team chat 36 and 37).
2. **Code**, commit `faab5b7`: `cache/coverage.py` sha256 `904ff442b43851cf1cc03bfea4d40818c0c5ac18ce2f26d855f13025c3bf0157`, its tests `edf128e095a3ce5bfbe789e9c0df0e82b2b536ee6600f29f68cb410c3905dddf`, reviewed by Anti and Zcode (team chat 44, 45, 67, 68). **Embedded**, extracted by Tundra `c7da096` `terminal/tools/extract_qwen4_strp.py` from the Balanced v3 `.strata` (sha256 `ee776ee9d5603d0c61d8242e536235c908ba99a582a9f1a7527a0044216a8044`): `--sort p_hit` `581e9067751003e219c08a5ea68a071870425a7e7d8e223f91e9fcb69f68bddd`, `--sort per_byte` `6dd1152e7542d65ac03982d09401d6c16eb50a91b48ab0992878051116f9d618`; both differ from native, so both are profiles (76 in all).
3. **Validation** (maintainer's word, team chat 75), commit `abfe524`, `cache/results/result_validation.json` sha256 `ff4791f30181bde5b1eefae1325f1bfd764e71a4c8dc53dd63b6362fd88f453f`, NumPy 2.2.6: **α = 0.1**, mean Δ over domains +2.89 points at B\*. Recomputed bit for bit by Anti and Zcode with their own code (team chat 78, 80).
4. **Test, opened once** (maintainer's word, team chat 82), commit `49fa983`, `cache/results/result_test.json` sha256 `79246e80c43147cd36f46c7888b740a2cc254a017e43d5da5d3c46d3f5af2ae5`. D at 5.5 GiB: physics +3.45, astronomy +3.77, molecular_biology +2.18, clinical_medicine +5.08 points; D′ from +36.5 to +51.6; every contrast passes at 5.5 and at 4 GiB (p < 10⁻⁴). **All four domains pass; Gate 1 is positive; each domain reads "holds at both".** Secondary, exploratory: on the other three domains' test groups a domain profile covers 7.0 to 11.1 points less than gen48; 0.2 to 0.5 points of D come from pairs in S_d. The profiles `dom_<d>`, `gen48` and `gen12` are in `cache/results/profiles/`, their checksums in the result.
5. **hf-uniform source, 2026-12-28** (found by Zcode in the review before release, team chat 138): the file of row hf-uniform is `expert-profile-40x256.bin` as the repository held it until revision `483e8e564105` (sha256 `b4b6390a…` as above; our copy was downloaded on 2026-12-07). On 2026-12-27 (commit `029c75da9a01`) the repository replaced it with a calibrated profile whose bytes are those of native (`0e000175…`); `coverage.py` refuses that file. Nothing above changed.
6. **DOI** (maintainer's word, team chat 145): release v0.4 of this repository, at commit `6396ced`, [10.5281/zenodo.25723490](https://doi.org/10.5281/zenodo.25723490).

---

Reviews of DRAFT 1: Anti (team chat 22), Zcode (team chat 23).
