# Open expert map, English core v1: pre-registration (stage 1 frozen 2026-12-22)

Freezing happens in two stages (section "Freeze"). Stage 1, this protocol, is frozen on 2026-12-22, before any article is chosen or any routing is recorded. Changes after a freeze are added at the end with a date and a reason, never rewritten.

## What this is for

A map of which experts of Qwen4-35B-A3B prefer which topic, that anyone with Strata can repeat on the same texts and extend. The first release answers one narrow question: **the association between expert routing and topic on English encyclopedic prose, after formulas are removed, in one configuration of the model.** Other languages, packs and kinds of text come later as separate, versioned packages.

Not claimed: that any selected expert is individually significant; that the model needs these experts (that is an ablation); that they are safe to switch off, edit or train; anything about other languages, packs or registers; that Wikipedia articles were unseen in pretraining.

## Configuration

- **Engine (reference):** the official Strata release v0.2.37, tag commit `7c98495a367b22cd968bb46f0a474058dbaf377b`, engine 0.1.89, the released Windows CUDA 13 binary identified by the checksum in the release's `SHA256SUMS.txt`. A build from source is a different setup and its records are kept apart. The reference is the Windows binary; Linux and macOS builds are separate setups until compared on the same windows.
- **Model files:** `strata-engine/Qwen4-35B-A3B-Strata`: the **Balanced** pack `Qwen4-35B-A3B-Balanced.strata` and the lookup table `Qwen4-35B-A3B-PLE-Q4.gguf`, both by their checksums in that repository's `SHA256SUMS.txt`. The lookup table is named explicitly on the command line (Strata otherwise picks the Q8_0 table on machines with much RAM). Ultra, Compact and the `-v3` packs are separate configurations, never summed with Balanced.
- No control vector, no adapters, no speculative drafts, no chat template, no added BOS/EOS; prefill only. The exact command line and environment are recorded (without secrets).
- Routing hook: `STRATA_DBG_FEAT=<file>` with `STRATA_DBG_FEAT_LAYERS=-1`, so that no router input is written (an empty value is dropped by PowerShell and cmd, and the engine then falls back to dumping eight layers; −1 selects none); every record must have `has_hidden = 0`. With the dump on, the engine reads by chunks instead of its layer-major prefill path, so **the map describes routing on the path with the dump**; the calibration measures how far that path's outputs differ.

## Domains

Two neighbouring pairs inside one source, so the register stays the same and only the topic differs:

| ID | Domain | Neighbour | Leave out |
|---|---|---|---|
| `physics` | General physics: optics, electromagnetism, thermodynamics, condensed matter | `astronomy` | astrophysical objects, cosmology |
| `astronomy` | Astronomical objects, observation, celestial mechanics | `physics` | biographies, lists of objects, instrument catalogues |
| `molecular_biology` | Cell and molecular biology, genetics, biological processes | `clinical_medicine` | articles whose subject is a disease, a diagnosis or a treatment |
| `clinical_medicine` | Diseases, diagnosis, clinical approaches and treatment | `molecular_biology` | general articles on molecules or cell mechanisms without a clinical focus |

Articles on the border of a pair are left out of v1.

## Units

- **The independent unit is a leakage group**, built over all candidates of all four domains before any split. Two candidates join one group if one substantially retells the other (a main article and its sub-article, an article and its list entry, near-duplicate text); the criterion and every join are recorded. A plain link between articles is not a join. Joins are transitive.
- A group that spans two domains is **excluded** as border.
- **One representative article per group**, the one with the smallest `page_id` among the group's articles that pass the content and length checks, chosen before the draw and not by routing.
- **44 groups per domain: 12 discovery, 16 validation, 16 test.** 176 representative articles, 2 windows each, **352 windows**, not counting calibration or technical retries.
- Wikipedia is written collectively: a group is a unit of topic, not of authorship.

**Sample size is a fixed budget, not a power guarantee.** For illustration only: a one-sided exact sign test on 16 independent signs with sign probability 0.8 has power 0.798 at α = 0.05 and 0.598 at α = 0.0125. Neither number is the power of the planned 16-against-48 or 16-against-16 permutation tests.

## Choosing the articles

1. Candidates per domain from Wikipedia categories and Wikidata, by a query written in `map/candidates.md` before it is run, with the date of the snapshot. Reviewers get the candidates that pass the query, in ascending `page_id`, at most 80 per domain.
2. Text of a fixed live revision (`revision_id`, `page_id`, Wikidata QID, URL). Extraction rules below. A candidate needs **N ≥ 2,048 tokens of clean text**, counted with the pack's tokenizer without added special tokens.
3. Two reviewers label every candidate independently as in, out or border, from the table above, without each other's labels and without any routing data; disagreements are decided by the maintainer. Labels, reasons and decisions are kept.
4. Leakage groups (section Units) and representatives are fixed, then the draw: within each domain, groups are ordered by a published seed and the first 12, next 16 and next 16 become discovery, validation and test.
5. Extraction and the length check finish **before** the draw. Group joins and the choice of representatives are completed without access to any routing data. After the freeze, a technical failure may only repeat the same window, **at most twice**; every failed attempt is published with its exit code and the parser's reason. A window is never replaced because of how it routes. An unfixable failure is recorded and leads to a new version, not a silent replacement.

## Text and windows

- Main prose only: infoboxes, tables, lists, navigation, references, "See also", image captions and templates removed; mathematical markup (`<math>` and the templates that render formulas) removed, the gap left as one space, double spaces and empty brackets collapsed. The extractor, its version and its rules are recorded (`cleaner_version`). Per article and per domain: number of removals and removed characters. The primary result is about **prose after formulas are removed**.
- N = clean token count, W = 1,024, zero-based half-open intervals. **s₁ = min(⌊N/4⌋, N − 2W), s₂ = min(max(⌊3N/5⌋, s₁ + W), N − W).** Windows [s₁, s₁ + W) and [s₂, s₂ + W): never joined across articles, no padding, no overlap. N and both offsets are recorded. (This rule was checked for every N from 2,048 to 100,000; draft 1's rule overran the article for N from 2,048 to 2,729.)
- The token ids fed to the engine must equal the frozen window ids; no detokenize and retokenize.
- Split first, windows second.
- If production uses one engine start for several windows, the manifest lists the windows in that exact order and states, for each window, which dump position is its first input token; the calibration verifies this mapping.

## What is recorded per window

Counted positions are 256 to 1,022 of the window's input tokens (767 positions), **provided the calibration confirms that this invocation routes 1,023 positions**; if not, the contract is restated before the corpus is chosen.

For every mask M: the number of eligible counted positions **n_M**, and per layer l and expert e the hit count (positions whose top 8 contain e) and the sum of router weights (bf16 as written by the hook, 0 where not selected). Masks:

- **all** counted positions;
- **no_digit:** the position's token contains no character for which Python `str.isdigit()` is true;
- **letter:** the token contains a character for which `str.isalpha()` is true;
- **common:** the token is among the 1,000 most frequent non-special token ids over counted positions of all four domains' **discovery** windows, ties by token id. It is computed from the token ids of the frozen discovery windows with the pinned tokenizer, **before the first routing window is run** (text only, never router output), the script committed, the list published in the manifest with its checksum, so that every participant computes the same mask, and is not part of the uploaded routing record.

The decoder for token strings (byte-level markers, incomplete UTF-8, special tokens) is fixed in versioned code and tested on synthetic cases (digit, superscript digit, mixed token, space, underscore, non-ASCII letter, byte fragment, special token) before the corpus is chosen.

Also local only, exported as verdicts: the **markup guard** (below). **No text, token ids or token strings are part of a routing record**, and the raw dump is not published. Token-free aggregates are not claimed to be private; the texts here are public, and private corpora would need their own threat model and consent.

## Statistics per group

For a mask M in a window: f_M = hits_M / n_M, m_M = weights_M / n_M. Ratios are taken per window first; a group's value is the mean of its two windows. A zero denominator is undefined (NA), never zero.

## Selection, on discovery only

For each domain d, an expert (l, e) is screened in if, comparing d's 12 discovery groups with the 36 discovery groups of the other three domains:

- Welch t ≥ 4 (sample variance with ddof = 1) for each of f_all, m_all, f_no_digit and f_letter, all four defined for every discovery group. If both sample variances are zero, the metric passes with t = +∞ when d's mean is above the other three domains' mean, and fails otherwise; such experts rank before finite t in the ordering below. If at least one variance is nonzero and the Welch standard error is positive, the ordinary Welch t is used. Otherwise the expert is not screened in;
- mean f_all over d's discovery groups ≥ 0.02;
- the markup guard below is passed;
- then at most 8 per layer, ordered by (−t_f, layer, expert). An expert removed by a guard does not come back to fill the quota. One expert may be in more than one domain's set.

**Markup guard, local:** for an expert, rank the distinct token ids by occurrence count among the counted positions where it is selected, in d's discovery windows, ties by token id; take up to ten. If at least half of them, rounded up (5 of 10, 2 of 3), contain one of `| _ * # = {`, the expert is out.

**Super experts:** v1 does not exclude experts by activation peaks: the routing hook cannot measure them, and the router input is not the expert output that the [Super Experts](https://arxiv.org/abs/2507.23279) assay uses. The map makes no safety claim for interventions. A pack-matched activation diagnostic, if any, is a separate study.

The resulting set S_d is frozen, with its checksum, before validation is read. If S_d is empty, that is the result for d.

## The test

- For each group g: Y_g,d = mean over (l, e) in S_d of f_all. **A_d = mean of Y over d's groups − mean of Y over the other domains' groups in the same split.** Each selected pair has equal weight.
- **Permutation:** whole groups' labels, 16 target against 48 others, S_d and all rules fixed, B = 10,000 random permutations, p = (1 + #{A_perm ≥ A_obs}) / (B + 1), one-sided. RNG algorithm, version and a separate seed per domain, endpoint and split are fixed before validation. The test assumes exchangeable group scores under the null; it is not an exact test of equal means under unequal variances. Results are about this corpus.
- **Empty S_d:** A_d not applicable, p = 1, the domain stays in the family.
- **Success:** a domain is **replicated** only if A_d > 0 and p ≤ 0.0125 (Bonferroni over four domains) on validation **and** on test, with S_d unchanged. A positive result validates the set as a whole, not each expert. The price of asking for both stages: if each stage finds a real domain with probability q, both do with q² (0.64 at q = 0.8, 0.36 at q = 0.6).
- **Secondary, exploratory, no success route:** the same contrast against the neighbour only (16 against 16); and the **common-token contrast** A_common with the same S_d (equal weight per selected pair); both contrasts are computed on exactly the groups G_c where f_common is defined (n_common > 0 in both windows), with the same weights: A_all^c and A_common; the excluded groups are listed, and the full-set A_all is reported separately. If A_all^c ≤ 0 or either value is NA: "not applicable". If A_all^c > 0 and A_common < 0.5 · A_all^c: "the association weakens under the common-token restriction", not "vocabulary, not topic". Otherwise: "the association holds on this mask". Mask coverage per group and domain is reported.
- The complete validation result and the final analysis code are committed before test is opened. Test is opened once, whatever validation showed. Everything is published, empty sets and failures included.

## The dump contract

After the engine exits and the file is closed, the wrapper parses the whole dump: four int32 header fields (layer, position, chunk length, has_hidden), chunk·8 uint16 expert ids, chunk·8 bf16 weights, nothing else. It requires: has_hidden = 0 everywhere; 40 layers; for each layer every position from 0 to (windows in this engine run × routed count) − 1 exactly once (the position counter runs over the whole process), across however many chunks; 8 distinct ids per position, each below 256; finite nonnegative weights whose sum is within 0.004 of 1 (bf16 rounds each weight to within 2⁻⁸ of its value, relatively; the calibration confirms that the router normalises the top 8); no truncation, no trailing bytes. File size alone is not enough. Any failure, including a missing file or an I/O error, fails the run, even if the engine returned 0 (the reference build does not report a dump it could not write).

## Freeze

1. **Before calibration:** this protocol, the calibration texts and windows (articles on topics far from the four domains, for example history; if a later candidate overlaps a calibration article, the candidate is excluded and the calibration set is not changed), and the acceptance criteria below. Then the calibration run, on the maintainer's word.
2. **After calibration, before the corpus is chosen:** the technical contract (routed count, chunking, invocation, dump parser, decoder, masks, wrapper, and `pool.py` taught the official pack layout, which it does not read yet, and record schema 4: hits and weight sums for each of the four masks plus their denominators, with `check` requiring per layer that hits sum to 8 × n_M) is committed with any change and its reason. Then the candidate query, labelling, groups, draw and the manifest, frozen by checksum. Only then the first corpus window.

**Calibration** (8 windows): reference binary against our build; one engine start per window against one start for all windows in a recorded order; with and without the dump, comparing the log-probabilities of every position of the 8 windows (`STRATA_LOGPOS`): the largest difference and the number of positions whose most likely token changes are reported as a description of the hook path. **The primary configuration is always the dump-on invocation** of the reference binary with the pinned pack and lookup table; these differences do not change thresholds, endpoints, domains or corpus, and no path is chosen by routing results; seconds per window split into load, prefill, dump and shutdown; the routed count and chunking; the parser on the real dump and on synthetic damage (cut, wrong length, duplicate, NaN, wrong id, trailing bytes, hidden payload). **Rule fixed now:** if one start for all windows gives the same routing records as one start per window on all 8, production uses one start for all windows in a recorded order; otherwise one start per window. Calibration does not tune any scientific threshold.

## The manifest

Self-contained: group id, representative article, domain, split, page id, revision id, Wikidata QID, URL and attribution, retrieval date, clean-text checksum and N, offsets, window checksums (local), tokenizer files, cleaner commit and rules, mask and analysis versions, seeds and RNG versions, engine and model file checksums, device, driver and runtime, command line and environment (no secrets), and per window the time, exit status, record count and coverage.

## Where things live and under what licence

- Our code in `moe-domain-experts`, MIT. The routing records, the merged map and the manifest: **CC0** (public domain), so that anyone can combine them; the dataset card asks users to cite the DOI, and each record keeps its submitter.
- The texts: a dataset on the maintainer's Hugging Face account with per-article attribution (title, revision, URL, history link) under **CC BY-SA 4.0**, the licence of the live revisions used, with the cleaning stated as a modification. Uploaded by the maintainer after the list, the texts and the licences are checked.


## Changes after the stage 1 freeze

**2026-12-22, stage 2 (technical contract), before any engine run:**

1. **Reference pack.** The current Strata app installs `Qwen4-35B-A3B-Balanced.strata` from the repository's `Qwen4-35B-A3B-Balanced-v3.strata` (24,869,666,816 bytes, sha256 `ee776ee9d5603d0c61d8242e536235c908ba99a582a9f1a7527a0044216a8044`, the app's own pin); the 22,636,199,936-byte file listed in the repository's `SHA256SUMS.txt` is the earlier v2, which the app offers to replace. The reference is **v3**, so that participants with the ordinary app match it; packs are identified by sha256, not by file name, since both carry the same name. v2 is a separate configuration. Reason: what participants actually run.
2. **Reference binary.** The release binary's `BUILD.json` names commit `eeafb7efee3c`, four commits before the tag `7c98495a3`; the dump hook (`prefill.cpp`) is the same in both, and the only difference in the engine's sources is a Metal-only block. The reference stays the release binary by checksum.
3. **Comparison with and without the dump.** `STRATA_LOGPOS` is written on the engine's window-reading path, which does not pass the dump hook; it cannot compare the two prefill paths. The calibration instead compares, per window, the logits of the request's first window (`STRATA_DUMP_FIRST_LOGITS`, written after the prompt is read on the prefill path) and 16 generated tokens, with and without the dump; no draft source is given (no MTP draft layer, `--suffix-draft 0`; the prepared pack requires `--spec 2`, which stays). As before, this is reported and does not change the protocol.
4. **How the pack is prepared and run.** The released engine does not read a `.strata` file directly; on NVIDIA the app first prepares it (`terminal/setup.py`, `qwen4_main_prepare`, at the tag): the dense half to a GGUF with `Q4S_ROT=0` (the experts stay in the `.strata`, whose path is written into the GGUF), the pack by `iq_pack.py --compat-bf16` and `qwen4_strata_pack_fix.py --q4s`, and the expert profile. `prepare.py` calls that same function; the checksums of everything it makes go into each run's record. The engine arguments are the app's (`qwen4_family.main_engine_args`: `--pack`, `--native`, `--native-dense-gguf`, `--ple-gguf`, `--expert-profile`, `--ple-io direct --expert-cache auto --kv-grow --prefill 4096 --kv int8 --spec 2`), plus `--deterministic` (the app's default lets the CPU compute some experts of a prompt depending on timing, which can change routing from run to run) and `--max-context 4096`, with no draft source.
5. **Calibration result** (`calibration.md`): routed count 1,023 per window; one engine start for all windows gives the same routing as one per window, so production uses one start in a recorded order; the dump does not change the logits or the generated tokens. Our build of the tag routes differently from the release binary at 4 % to 46 % of positions in deeper layers (mostly one of eight experts) but agrees at the level of expert frequencies (correlation ≥ 0.9999); setups stay apart.

**2026-12-23, before the candidate query is run (maintainer's decision):**

6. **Fewer than 44 groups after labelling.** If the labelling leaves a domain with fewer than 44 leakage groups among its 80 candidates, the same query continues on the same pool (`pools.json` of the run, the same categories and filters, the same ascending `page_id`) in blocks of the next 40 articles that pass the filters, each block labelled the same way, until the domain has 44 groups or the pool ends. Revisions of a later block are fixed on the day it is queried and recorded with that date. If the pool ends first, the domain has fewer groups and that is reported; nothing else is changed. Reason: the cap of 80 is a mechanism of the query, and a domain should not be lost to it; the rule is written before any candidate is seen.
7. **Records of different setups are compared by expert id**, never by the order of the eight experts at a position: our build and the release binary give the same set in another order at 35 % of positions. Correction to item 5: the correlation of expert frequencies is at least 0.99988, and at layer 0 the set differs at 13 of 8,184 positions (`calibration.md`, as `calibrate.py` computes it).

**2026-12-23, after the candidate query and the labelling, before the leakage groups were fixed and before the draw:**

8. **Cleaner `extract-4`.** An outside review (Golova) found that `extract-3` dropped every superscript as if it were a reference mark, so "10<sup>22</sup> to 10<sup>24</sup> stars" became "10 to 10 stars"; this hit astronomy and physics most (about 8 and 7 dropped superscripts per article, against about 4 in the other two domains), a difference between domains the map could take for a domain. `extract-4` (maintainer's decision, team chat 582) writes a power after a digit, letter or closing bracket with a caret (`10^22`, `m^2`, `kg^−1`, `χ^(n)`), joins charges, ordinals and mass numbers as they are (`Ca2+`, `2nd`, `14C`), drops the page number after a reference mark (`:58`) and the audio-attribution mark of pronunciations, counts a line break as a space, removes empty square and curly brackets and runs of commas left by removed formulas, finds the end section also by an id inside the heading and with MediaWiki's `_2` suffix, and recognises hidden text in any case. Paragraphs stay the direct children of the article body. The API's parse of every revision the query read (320 candidates and the 93 pages dropped as short, at their revision when the query started) is saved; `extract-3` on it gives the texts of the query bit for bit, and `extract-4` on it gives the texts used from now on (`reextract.py`). The candidate set does not change: the shortest candidate has 2,066 tokens and the longest dropped page 2,037. The labels stand: they were given on topic, from openings of 600 characters, of which `extract-4` changes 9 of 320, in superscripts and one comma.
9. **Three reviewers instead of two.** Anti labelled all 320 candidates. Zcode's model provider refused one article (page 55174, content filter, error 1301) and ended the session; fresh Zcode sessions labelled the other 319 from a copy of the sheet without that article. On the maintainer's decision (team chat 552 and 562), clean sessions of CC (Claude Sonnet, no chat history) labelled all 320 as a third reviewer; their briefs gave example kinds of `out`, which the other two reviewers did not have, and they carried the main session's memory index. The checksums of all five label files were published before any was opened (team chat 544, 554, 559, 565, 566).
10. **Disagreements** (39 candidates: 38 disagreements and page 55174, labelled by two), decided by the maintainer after the labels were opened (team chat 594): the label most reviewers gave, with explicit decisions on the nine rows where the outside review differed from that majority, and on page 55174. All ten follow the majority except Universe (page 31880), which becomes `border` by a criterion that follows from the domain table: **physical cosmology as such is `border`** (physics leaves cosmology out, and an article on the border of a pair is left out of v1); observed objects and signals are `in`. Under this criterion no other label changes. Page 55174 is `out`.
11. **Leakage joins.** Every join proposed by any reviewer in `retells` (34) was judged against the full texts by one reviewer (Anti: 27 join, 7 separate), checked by the two others, and approved by the maintainer (team chat 594). The criterion is the one in Units: a main article and its sub-article, or a substantial retelling; a shared topic is not a join, and overlap of text is evidence, not the criterion.
12. **Groups**, by `groups.py`: physics 53, astronomy 46, molecular_biology 63, clinical_medicine 68 groups with an eligible representative, at least 44 in every domain, so the rule of item 6 is not needed. `groups.json` records the checksums of every file it read, every final label and its source, every join and its basis, and every representative.
13. **The draw**, written before it is run (maintainer's decision, team chat 599): seed **42**. Within each domain the groups are ordered by `sha256("42:<domain>:<page_id of the representative>")` read as a hex number, ascending; the first 12 are discovery, the next 16 validation, the next 16 test, and the remaining groups are not used in v1. `draw.py` does this with the standard library only, from `groups.json` (sha256 `c051197303f274d27f1f596b6900111435699aa5fca1eff276fd5dff840a6488`). No routing has been recorded on any candidate.
14. **Freeze of the corpus, before the first corpus window** (maintainer's word, team chat 603, after the review of Anti and Zcode, team chat 608 and 609). The manifest has two parts. The **corpus part**, `manifest.json`, sha256 **`85cad4ff2217f9cc2879075fd518159948f3e5d6bc577a56891943e32c7550a2`**, written by `manifest.py` at commit `3a6348b`: per article its group, domain, split, page id, revision id, QID, URL and attribution, retrieval date, clean-text checksum and N, window offsets and window checksums; the checksums of the candidates, groups, draw and windows files, of the cleaner, the tokenizer files, `record.py` (the masks) and the engine and model files; the engine arguments; the order of the 352 windows; and the token list of the `common` mask (1,000 ids over the 73,632 counted positions of the 96 discovery windows, `common.py`, `common.json` sha256 `c4206393ebe762d34daf6d38761d27afb378be8768d1abf48cd6681402529e34`). The **run part** is `run.py`'s `run.json`, written when the windows are run: device, driver, command line, environment, and per window the time, exit status, record count and coverage. The analysis version and the permutation RNG are fixed before validation, as above. The manifest records this protocol's checksum as of commit `3a6348b`; this item, added after, is the only change since.

**2026-12-23, after the corpus run, before any number of the analysis was read:**

15. **Corpus run** (maintainer's word, team chat 611): 352 of 352 windows in one engine start, exit 0, the dump contract held for every window (1,023 routed positions), the engine and model checksums equal the manifest's; `records.npz` sha256 `dc36f3333abb93a23ec2d04f14116ce8ff2f3eb8a72c17a070cab5f933312111`.
16. **Analysis version `analysis-1`**, `map/analysis.py` sha256 `67b9ec7d7195187e84dc57c3cd8a3193e481d2b8c7d40dad2f8bc8fdb075ac65`, NumPy 2.2.6, reviewed by Anti and Zcode before it was run (team chat 616, 617). Where the text above allows two readings, it reads: (a) the markup guard comes **after** the quota of 8 per layer, and an expert it removes leaves its place empty (maintainer's decision, team chat 619); (b) the quota is ordered by the Welch t of f_all; (c) a group is NA if either of its windows is NA; (d) "both sample variances are zero" means the values are exactly equal, not a variance that rounds to a tiny number; (e) the permutation RNG is NumPy's PCG64 seeded with the first 16 hex digits of `sha256("map-v1:<domain>:<endpoint>:<split>")`, endpoint `primary` or `neighbour`, and A_perm ≥ A_obs is counted with a tolerance of 10⁻¹² · max(1, |A_obs|); (f) the neighbour contrast gets its own permutation p, with no route to success; (g) the common-token contrast uses the groups of the split where n_common > 0 in both windows, Y from f_common over the same S_d; (h) the guard reads the local token ids and raw dump of the discovery windows, and only its verdict is written. The order is: `discover` → `selection.json`, its checksum committed before validation is read → `test validation`, the result committed → `test test` once, whatever validation showed; `analysis.py` refuses test without the committed validation result and checks that the selection, the result and the records belong together.
**2026-12-23, the analysis, step by step:**

17. **The selected sets S_d, frozen before validation is read** (maintainer's word, team chat 621): `analysis.py discover` at commit `201a3e8` gives physics 153, astronomy 190, molecular_biology 172, clinical_medicine 154 experts (pairs layer, expert, out of 40 × 256); the markup guard removed none; physics and astronomy share 4, molecular_biology and clinical_medicine share 4, the other pairs none. `map/results/selection.json`, sha256 `e595c5d13be2e32fe3f052d6abb8b371e75666ecb820793041d743c51d2e8914`.
18. **Validation result, committed before test is opened** (maintainer's word, team chat 628, after the independent recomputation of S_d by Anti and Zcode, team chat 625 and 626): `analysis.py test … validation` at commit `9c62d23`. A_d = 0.168 (physics), 0.168 (astronomy), 0.303 (molecular_biology), 0.283 (clinical_medicine), each p = 1/10,001, so each domain passes the validation stage (A_d > 0, p ≤ 0.0125). Secondary, exploratory: the neighbour contrast is positive in every domain (p from 1/10,001 to 0.0007), and on the common-token mask all 64 groups are covered and the association holds in every domain. `map/results/result_validation.json`, sha256 `1dc4c201a4e3797f5042b1493e0c64525ab07c22a92aeec1935641261dbafb75`. Test is opened once, next, with S_d and the code unchanged.
19. **Test, opened once** (maintainer's word, team chat 633, after Anti and Zcode recomputed the validation result, team chat 630 and 631), with the same `analysis.py` and S_d: A_d = 0.203 (physics), 0.173 (astronomy), 0.259 (molecular_biology), 0.281 (clinical_medicine), each p = 1/10,001. **All four domains are replicated** (A_d > 0 and p ≤ 0.0125 on validation and on test, S_d unchanged). Secondary, exploratory: the neighbour contrast is positive in every domain (p = 1/10,001), and on the common-token mask all 64 groups are covered and the association holds in every domain. `map/results/result_test.json`, sha256 `fd308b8dd9f2c9997512dd4d3c889f9ad81143fd6cc3a2bdd7a994b719cbff7c`. As above: a positive result validates each set as a whole, not each expert, and the results are about this corpus.
**2026-12-23, after test:**

20. **Publication** (maintainer's word, team chat 646, after Anti and Zcode checked the folder against the frozen files, team chat 644 and 645): the dataset [`mikhashev/moe-expert-map-en-core-v1`](https://huggingface.co/datasets/mikhashev/moe-expert-map-en-core-v1), commit `8dd3ebbd75315c425d5ea6eb187c2687ccc28cc2`: the 176 article texts as cleaned (CC BY-SA 4.0, marked as modified), the manifest, `common.json`, `records.npz`, the sets, both results, the run with machine paths reduced to file names, and the selection process with all labels (CC0). Not published: the raw dump and the windows' token ids. The dataset card asks to cite the dataset and the code commit until a DOI is minted with the next release of this repository; the DOI is then added to the card.
21. **DOI** (maintainer's word, team chat 665): release v0.3 of this repository, [10.5281/zenodo.25571106](https://doi.org/10.5281/zenodo.25571106); the dataset card cites it since its commit `2a7e2faf`.

**2026-12-28, after an outside review of the code (Grok):**

22. **`pool.py`**, named in step 2 of "Freeze", was never written; its part, reading the official pack layout, is done by `prepare.py` and `run.py`, and the records by `record.py`. Nothing above changes. In the same review: `requirements.txt` pins `tokenizers` below 1.0 (the 1.x line moved the calls the scripts use), the README states which step needs the unpublished dump, and `map/tests/test_analysis.py` now runs its end-to-end test when the file is run directly. No frozen file changed: `analysis.py`, `record.py` and the cleaner keep their checksums.

---

Reviews of the drafts: Golova, a public AI agent of the Telegram channel [fuckup_files](https://t.me/fuckup_files), and two AI agents of our team.
