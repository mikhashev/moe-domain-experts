# Training experts on the open map: pre-registration. Draft 7, 2027-01-02

**Frozen 2027-01-02 by Mike's word (research group chat 156), at this commit, before any GPU
run of protocol B.** Every GPU step still runs on his word. Code: `4ae0caf`. Engine: Tundra
`f0bd1e7f3`, G6-T's build. Backlog entry: `THE-TRAINING-CHAIN-HAS-ONLY-RUN-ON-PRIVATE-TEXTS` (its
first step is this protocol; Mike, team chat 45 and 72). Written after G6-T (README section
9), which showed the Tundra path this protocol measures through. Draft 2 takes Zcode's review
(team chat 77): check C0, the ablation ranked by domain minus contrast, no validation or test
text in any choice, and the smaller points; and Mike's answer on the trainer (team chat 78:
publish its parts, cleaned). Draft 3 takes Zcode's second review (team chat 87): where
the ablation's candidates, BUSY's contrast share and the MMLU log-probabilities come from;
and a correction found while writing the code: the published sha256 of the unused texts is
of `extract-3`, not `extract-4` (below). Draft 4 takes Zcode's third review (team chat 97):
the commit and sha256 of `extract-3`, the window count, and the rebuilt texts published.
Draft 5 takes Anti's review (team chat 101, checked by Zcode, 102): MMLU in one pass per
question from the logits after the prompt, and "better" first where the rule's two verdicts
meet. Draft 6 takes CC_windows's review of the pre-freeze code (research group chat 138):
log-scale weight distance in `BUSY`, stopping when no KL weight passes, the four held-out
domain prompts for repetition across 50-step adapter snapshots scored in Tundra with top-k 20,
temperature chosen over all four domains' validation windows, 3-seed majority vote for MMLU
McNemar, and the exact null and inclusive-endpoint wording of the reading. Draft 7 takes
Zcode's pre-freeze review (research group chat 149) and Mike's removal of the search time
limit (150–151): no time limit on the search (at most 7 runs), C0's two steps with the
second measured and step-0 PyTorch-against-Tundra served-loss check plus run-time estimates
restated from C0, C1's fallback re-selecting all four domains' sets on this pack, `BUSY`'s
busiest-first greedy order, the rate scan at KL weight 0, Tundra's generation flags for
repetition, and "repetitive" pooled across all 28 test prompts with the domain and other
means beside.

## The question

Section 5 trained 68 domain-selected experts and a control group of 68 busy experts of the
same layers, on private texts, and the two gained the same. On open texts that anyone can
repeat: **does choosing the experts to train by the open map give more gain on the domain,
at an equal budget, than choosing them by routing weight alone, at random, or by the measured
harm of removing each one from the domain rather than from other text?** And, beside the
loss: do the trained models repeat themselves, and do they answer domain questions better?

## What is known already (read, not run)

- **The sets.** The open map (README section 6; dataset
  `mikhashev/moe-expert-map-en-core-v1` at `8dd3ebbd`, `selection.json`) has per domain a set
  of at most 8 experts per layer: physics 153, astronomy 190, molecular biology 172,
  clinical medicine 154 (in 39 layers, at most 7 in one). They were selected on the
  discovery windows routed by the Balanced v3 pack of Strata 0.2.37, not by the pack trained
  and served here.
- **The texts.** Per domain the dataset has 12 discovery, 16 validation and 16 test groups,
  one article each, two windows of 1,024 tokens per article (`manifest.json`). The draw
  (`selection_process/draw.json`) also lists groups that passed the labelling but were not
  drawn (`unused`): physics 9, astronomy 2, molecular biology 19, clinical medicine 24. Their
  texts are not in the dataset, but each has its revision id and the sha256 of its cleaned
  text (`candidates.jsonl`). That sha256 is of the `extract-3` text (the query's cleaner): for
  20 of the 54 unused groups `extract-4` gives another text (checked 2027-01-02 on the saved
  parses). `extract-3` is `map/extract.py` at commit `7bbea6eb474bed2b`, file sha256
  `cc96f8792a621ce8…` (the two values of `train/settings.json`). So the rebuild is: the API's
  parse of the revision; `extract-3` of it must give
  `candidates.jsonl`'s sha256 (the revision is the one the map read); `extract-4` of the same
  parse is the text trained on, as the map's windows are `extract-4` (map PREREG, change 8);
  both sha256 are recorded.
- **Tokens** (`extract-4`, representative articles only; discovery, validation and test from
  the manifest, unused from the re-cleaning of the saved parses):

  | Domain | discovery | unused | validation | test |
  |---|---|---|---|---|
  | physics | 68,760 | 41,341 | 98,271 | 74,987 |
  | astronomy | 96,408 | 13,746 | 92,932 | 113,508 |
  | molecular biology | 70,292 | 100,669 | 67,511 | 70,822 |
  | clinical medicine | 72,655 | 153,067 | 97,203 | 102,728 |

  Section 5 trained on 1,304 domain windows; a step read one domain window and one other
  window (the KL term), so 300 steps read 300 domain windows.
- **Records.** `records.npz` holds, for each of the 352 windows and 4 masks, the hits and the
  summed routing weight of every expert of every layer, on the Balanced v3 pack.
- **The trainer** (G6, `experiments/qwen4_pilot/g6/train.py`, a private repository today):
  LoRA of rank 8 on gate, up and down of the trained experts on their original BF16 weights,
  every other expert decoded from the served file's own bytes; a KL term to the start on other
  text; 27.9 GB at the peak and 20 s a step with 68 experts on the RTX PRO 4500 (32 GB). Its
  arms are S68 and control, its data the private windows: both need to change (below).
- **The way in:** G6-T (README section 9): the adapter added at run time in Tundra
  `f0bd1e7f3` to the served GSQ-RCO IQ3_XXS experts gives the gain of the re-encoded model
  (Q2 as good), checked bit for bit at scale 0 and against a torch pass (T1a, T1b). A window
  takes about 0.3 s and a process about 10 to 15 s to start (G6-T T1 logs).

## Set-up

- **Domain: clinical medicine**, by a rule written before any number and blind to the map's
  results: the domain with the most training text (discovery + unused, 225,722 tokens, 202
  windows: 164 trained on, 38 held out). Said plainly: it wins mainly by its 24 unused groups (153,067 of the 225,722
  tokens), and its set (154) is the smallest of the four. The rule "the largest A_d" was not
  taken: it would pick the domain where the map is strongest, a choice in favour of the
  hypothesis. Molecular biology is the adjacent text, physics and astronomy the contrast.
- **Base, engine and measurement:** the GSQ-RCO IQ3_XXS pack of G6-T, trained by the G6
  trainer, measured in Tundra `f0bd1e7f3` with the adapter at scale 1 through G6-T's scoring
  path (the same build, files and sha256). No re-encoding: G6-T showed the adapter as good.
- **Texts and their roles.** No validation or test group of any domain is read by training or
  by any choice below; they are read only by the measurement.
  - Training, domain: the discovery and unused groups of clinical medicine, cut into
    consecutive windows of 1,024 tokens, **except** the held-out ones: the 5 unused groups
    first in the draw's key order.
  - Training, KL: the discovery and unused groups of the other three domains, **except**
    their held-out ones: the 3 discovery groups of each, first in the draw's key order.
  - Choosing the rate, the steps and the KL weight: those held-out groups only.
  - Checks C1 and the ablation: the discovery windows (two per article, the map's windows).
- **Check C0 before anything else (GPU, minutes):** two training steps with the 154 experts,
  the second measured (`max_memory_reserved` peak memory and step seconds recorded, from which
  the search and suite run-time estimates below are restated), plus the served model's step-0
  loss from PyTorch checked beside Tundra's loss on the first three held-out domain windows
  against G6-T's T1b tolerance (`|mean difference| <= 0.01` nats and every window's
  `|difference| <= 0.033` nats, `3 x 0.011`; if this parity check fails, C0 fails and the search
  does not begin). Above 30 GB at the
  peak (G6's own limit), every arm takes per layer the largest share f of the set's count in
  {3/4, 1/2} (rounded up, per layer) at which the measured step fits; `MAP` keeps, per layer,
  its experts with the largest discovery routing weight on this pack.
- **Check C1 (GPU, minutes):** does the map's set still go with the domain on this pack? The
  set's A_d (README section 6) on the discovery windows of all four domains routed by this
  pack, with the map's own test (10,000 permutations of the groups' labels, p <= 0.0125).
  These are the windows the set was chosen on, but on another pack: C1 asks whether the set
  carries over, not whether it generalises (that was shown on the Balanced pack).
  - **C1 passes:** the arms below, `MAP` = the map's set.
  - **C1 fails:** the object changes to "the map's method on this pack": the sets of all four
    domains are selected again with `analysis.screen` and `analysis.quota` on this pack's
    discovery routing (`MAP` is the re-selected clinical set, the four-domain union that `BUSY`
    and `RANDOM` stay outside is the union of those four re-selected sets, and `BUSY` and
    `ABLATION` are built from this pack's discovery routing too). If that clinical set fails
    C1's test as well, the protocol stops there, with the result "the map does not carry over
    to this pack" (because re-selection screens on the same discovery groups, this second test
    fails only when no set passes the screen and quota on this pack).
- **Arms**, each with the same number of experts in every layer as `MAP`:
  1. `MAP`: the map's clinical set (or C1's fallback).
  2. `BUSY`: section 5's control rule on this domain: within each layer, taking the busiest
     expert of `MAP` first and matching without replacement, for each expert of `MAP` the
     expert of its layer outside the union of the four domains' sets whose summed routing
     weight on the domain's discovery windows is nearest (log scale, floor 10⁻¹²), among those
     whose share of domain tokens is at most twice their share of contrast tokens (the
     discovery windows of physics and astronomy); ties to the smaller expert index; from
     `records.npz`, mask `all` (from this pack's routing and four-domain union if C1 failed).
  3. `RANDOM`: in every layer, as many experts outside the union as `MAP` has there; one draw
     per seed (seeds 0, 1, 2 with the draw seed 20270102 + seed), so that the spread between
     draws is in the spread between seeds.
  4. `ABLATION`: per layer, the 24 experts with the largest summed routing weight on the
     domain's discovery windows, routed by this pack (as in C1: the ablation runs on it), are removed one at a time (the router picks replacements, as
     in section 2; Strata's expert mask with the routing dump kept on in every pass so base and removals run through the same engine path, one process per removal). Each is ranked by the rise
     of the loss on the domain minus the rise on contrast text, per unit of routing weight
     removed, which separates "needed for the domain" from "needed for any text" (section 2:
     the 68 cost +0.074 on the domain and +0.001 on contrast). Stage 1: 8 domain and 8
     contrast discovery windows (one window of each of the first 8 domain groups in key order;
     one window of each of the first 4 groups of physics and of astronomy); stage
     2: the best 12 per layer again on all 24 domain discovery windows and 24 contrast ones
     (the two windows of the first 6 groups in key order of physics and of astronomy); the best of stage 2 are taken, as many
     per layer as `MAP` has. Overlap with `MAP` is allowed and reported.
  Beside, not in the rule: `MAP` without the KL term, one seed.
- **Rate, steps and KL weight**, chosen with `MAP` (seed 0) only on the held-out groups by G6's
  rule without a time limit — the search is at most 7 runs (at most 3 rate runs and at most 4
  nonzero KL runs; Mike, research group chat 150–151): first, a rate scan with KL weight 0 over
  rates 0.001 and 0.0003, running 0.0001 only while the last rate improved on step 0 and was
  the best, each on a schedule of at most 300 steps of one domain window and one KL window
  (about 1.8 passes over the 164 domain windows) with the held-out loss measured every 50
  steps; if no rate improves on step 0, the search stops and the suite does not run. Then, at
  the chosen rate and best improving step, the KL weight is the smallest of 0 (taken from the
  rate scan), 0.1, 0.3, 1 and 3 at which every other domain's held-out loss stays within 0.01
  of step 0; if none of the five keeps the other domains within 0.01, the search stops there
  and the suite does not run. The chosen rate, step and KL weight are then taken by every arm.
- **Seeds:** 3 per arm (CUDA atomic reductions such as `index_add_` are not bit-deterministic;
  reproducibility is across the three seeds, not bit-for-bit).
- **Logged per step** (new): for every trained expert, the tokens routed to it and their
  summed routing weight, so that the updates each arm actually received are known; equal
  steps are not equal updates.

## Measured

On the map's published windows (two per article): the 16 validation and the 16 test groups of
all four domains, families of texts as the units, as in sections 5 and 6.

1. **Loss** in nats per scored token. The temperature of each model is chosen on validation
   to minimise mean loss over all validation windows of the four domains (G6's grid) and
   applied to test as it is; raw numbers (T = 1) beside.
2. **Harm elsewhere:** the same on physics, astronomy and molecular biology.
3. **Repetition:** the share of 4-grams already seen in the same continuation, greedy and
   sampled (temperature 0.7, top-k 20, seed 0), 128 new tokens in Tundra with its generation
   flags (`--expert-cache auto --prefill auto --kv int8 --prompt-cache 0 --suffix-draft 0
   --short-read 0`, no `--pcie-frac` and no control vector, rather than the loss-scoring flags):
   at the end (under `--open-test`, once validation is complete) from the first 256 tokens of
   each of the 16 test articles of the domain and of the first 4 test articles (key order) of
   each other domain (28 prompts in all); and across the 50-step adapter snapshots of the suite
   runs from the first 256 tokens of the first 4 held-out domain articles in key order (scored
   through Tundra's KV cache so training and the search pay no uncached generation overhead).
4. **Domain questions with checkable answers:** MMLU (`cais/mmlu` at `c30699e8`, MIT),
   `clinical_knowledge` (265) and `college_medicine` (173), their test splits, all 438
   questions; the question is the unit. Prompt, fixed: the question, then the four options
   as lines `A. …` to `D. …`, then `Answer:`; no examples before it, no chat template; the
   answer is the letter among ` A`, ` B`, ` C`, ` D` with the highest log-probability. Each
   letter is one token of the pack's tokenizer (357, 417, 351, 414) and does not change how
   `Answer:` is cut, so the four log-probabilities are all in the logits after the prompt's
   last token: one pass per question, the engine's `STRATA_DUMP_FIRST_LOGITS` (the logits
   after the prompt, F32), with the engine's settings of the loss scoring. The scorer checks
   for every question that the prompt's tokens followed by the letter's token are the
   tokens of the prompt and the letter together, and stops if one is not. (G6-T's scoring
   path does not fit: it scores positions 256 to 1021 of 1,024-token windows, and most of
   these questions are shorter than 256 tokens. Anti, team chat 101; Zcode, 102.)
5. The tokens each arm's experts received (above), and the gain per routed token beside.

## The reading (fixed before the numbers)

L(X) is the mean loss of model X; every difference is in losses, with its sign. For each
group, the difference is the mean over the three seeds (the seeds one by one beside). Groups as
units, exact one-sided sign-flip, each on validation **and** on test; a statement holds only
where both agree.

1. **Training works on open text:** L(MAP) - L(served) <= -0.02 on the domain, with the exact
   one-sided sign-flip test of L(served) - L(MAP) > 0 giving p <= 0.05.
2. **The question**, for each X in BUSY, RANDOM, ABLATION: g(A) = L(served) - L(A), and
   d = g(MAP) - g(X). **MAP is better** if mean d >= 0.01 and the exact one-sided sign-flip
   test of d > 0 gives p <= 0.05 / 3; **as good** if the two-sided 90 % t-interval of d lies
   within [-0.01, +0.01], ends included (two one-sided tests); otherwise **undecided**. Where
   both hold (a zero spread and mean d = 0.01), **better**.
3. **No harm elsewhere:** for every arm, the upper end of the one-sided 95 % t-interval of
   L(A) - L(served) on each other domain <= 0.01 (end included); reported per arm, in the rule
   for MAP.
4. **Repetition and questions** are reported beside the rule: an arm whose 3-seed mean greedy
   share of repeated 4-grams pooled across all 28 test prompts (16 domain and 12 other, with
   the domain and other means reported beside) rises more than 5 points over the served model
   is called repetitive;
   MMLU accuracy per arm against served, paired per question (exact two-sided McNemar on the
   3-seed majority vote; each seed and the 3-seed mean log-probability choice beside). With
   438 questions this sees only large changes; it is a description, not a test of the
   question.

**Not claimed:** other domains, languages, packs or ranks; that an expert "holds" the domain;
anything about generation quality beyond the two counts above.

## Before the freeze

- **Code** (CPU): rebuild the unused texts (`extract-3` checked against `candidates.jsonl`,
  `extract-4` trained on and checked against `train/unused_sha256.json`); the
  windows and the held-out split; the arms `BUSY` and `RANDOM`; the trainer's arms from an
  expert list and its data from these windows; the per-expert token log; check C0 and C1; the
  ablation run; the MMLU and repetition scorers; the rule, with a test on made-up numbers and
  a Lean 4 specification of its discrete decision table (`spec/`).
- **The rebuilt texts published** with the results (Zcode, team chat 97): the `extract-4`
  texts of the unused groups with their revision ids and both sha256 (`roles.json`), so that
  a repetition does not depend on Wikipedia rendering the same revision the same way later.
  They are CC BY-SA 4.0, as the dataset's texts.
- **The trainer published** (Mike, team chat 78): the parts this protocol runs (the trainer,
  the arm builders, the scoring, with their Python dependency versions in
  `train/requirements.txt`: `numpy` 2.2+, `tokenizers` 0.22–0.23, `torch` 2.9.1+cu128, `gguf`
  0.19.0, `transformers` 5.5+, `pyarrow` 23.0.1), cleaned of private paths and data (the 68 and
  the private texts stay held back, ADR-003), under this repository's licence, so that the
  result can be repeated from outside. The cleaned code is reviewed before it is pushed.
- **Time** (G6's 68-expert pace was 20-25 s a step; with 154 experts more routed tokens pass
  through the trainable path, so C0 measures a step s_C0 and restates the search and suite
  hours before the search begins): search has no time limit and runs at most 7 runs (at most
  3 x 300 steps for rates plus at most 4 x <=300 steps for KL, at most 2,100 steps, i.e.
  <= 2,100 * s_C0, about 4-15 h at G6's pace and scaled by s_C0 / 20 s); the suite of 4 arms x
  3 seeds x <=300 steps is <= 3,600 * s_C0 (about 20-25 h at G6's pace, restated from C0);
  `MAP` without KL is <= 300 * s_C0 (about 2 h at G6's pace, restated from C0); ablation:
  about 960 processes of 16 windows and 480 of 48, at 10-15 s a start and 0.3 s a window, about
  8-10 h; scoring and questions about 2 h (total restated from C0 before the search runs). If
  that is too much, the ablation arm is the one to cut first, and saying so here is part of the
  protocol.
- **The ablation arm is kept** (Zcode, team chat 87: the only arm with causal information; if
  MAP is as good as BUSY, a difference is more likely to show against ABLATION). If the time
  must come down, stage 2 runs on 16 + 16 windows instead of 24 + 24 (about 1.5 h less), not
  stage 1.

## Changes after the freeze

**2027-01-02, after C0, C1 and the hyperparameter search, before the first masked ablation pass (maintainer's decision, research group chat 186–192):**

1. **Isolated `STRATA_DBG_EXPERT_MASK` port for the ablation arm** (`train/engine/tundra_f0bd1e7f3_expert_mask.patch`).
   - **Why needed:** Upstream Tundra `f0bd1e7f3` (`strata.exe` sha256 `37b4d4309ff7d0ef5cc35b3eaecbc6c2e93e428fd9dbba18ef5737d203a2d372`, G6-T's unmodified build) ships `STRATA_DBG_FEAT`, `STRATA_DBG_ROUTE_OVERRIDE`, `STRATA_PREFILL_DUMP_R_ALL` and `STRATA_DUMP_FIRST_LOGITS`, whereas our opt-in single-expert ban hook `STRATA_DBG_EXPERT_MASK` (`STRATA_DBG_EXPERT_MASK_MODE=ban|match`, `STRATA_DBG_FEAT_AFTER`) lived on the earlier local research branch (`eb458fd99`) and had not been merged upstream. On candidate 1 of Stage 1 (`L00_E106`), `ablation.py`'s layer-check guard (`40 * windows` lines of `expert mask: layer …`) stopped the run immediately before any removal score was read.
   - **Port and stream-ordering fix:** Rather than modifying any frozen `train/` Python file or overwriting G6-T's binary, `STRATA_DBG_EXPERT_MASK` was ported onto `f0bd1e7f3` (`train/engine/tundra_f0bd1e7f3_expert_mask.patch`, 3 files: `route_hooks.hpp`, `generate.cpp`, `prefill.cpp`) and compiled into a separate build directory (`strata.exe` sha256 `8f7c96729c2deb0ccda90388409d6c6c2fa049027a56985b79d79cdd8403a05a`). Because `f0bd1e7f3`'s prefill compute stream `m.cs` is created with `cudaStreamNonBlocking`, the earlier `eb458fd99` default-stream `cudaMemcpy` upload of the ~1 MB masked-logits buffer raced with `route(..., m.cs)` (most likely past CUDA's 64 KB pageable-staging threshold; caught immediately on request 0 by the hook's `wrong != 0` assertion and eliminated once queued on `m.cs`); all device-to-host and host-to-device copies inside `STRATA_DBG_EXPERT_MASK` are therefore queued with `cudaMemcpyAsync` on `m.cs` and synchronized with `cudaStreamSynchronize((cudaStream_t) m.cs)`.
   - **Pre-run verification (all three checks passed before Stage 1 resumed):** (a) **Unmasked bit-for-bit regression:** with `STRATA_DBG_EXPERT_MASK` unset, the isolated `8f7c9672…` binary produced `states.bin` (`sha256: a4087b6df2dbb1f3be18040229a6ac1cd836a2b4934f5c018c96b1cf333a45eb`) and `feat.bin` (`sha256: dba41a54981576bcecde0386646ce64953c0e8e63988a2fe7eff68b7d46c1001`) bit-for-bit identical to the untouched `37b4d430…` binary across all 16 Stage-1 windows. (b) **Masked structural check:** across three active candidates (`L00_E106`, `L19_E139`, `L38_E179`), stderr logged `640 / 640` layer checks with `banned still chosen 0`, `STRATA_DBG_FEAT_AFTER` recorded `0` selections of the banned expert (down from `5,556`, `5,678` and `6,629` pre-mask selections), and all upstream layers `< L` matched the unmasked base dump bit-for-bit in both expert IDs and raw BF16 weights. (c) **Independent `ΔL` cross-check:** against `train/model.py` (`Model("cuda").served()`) masking the router pre-softmax logit on the same 16 Stage-1 windows, unmasked parity held at `mean_diff = -0.00233` nats (`max_abs_diff = 0.01686`). On `L38_E179`, domain `ΔL` (`+0.00679` vs `+0.00709`, diff `0.00030` nats), contrast `ΔL` (`-0.00001` vs `-0.00005`, diff `0.00004` nats) and score (`+0.0524` vs `+0.0551`) agreed closely; on `L19_E139`, domain `ΔL` agreed within `0.00040` nats (`+0.00716` vs `+0.00676`), whereas contrast `ΔL` differed by `0.00223` nats across 20 downstream quantized vs FP32 layers (`+0.00147` vs `-0.00076`, score `+0.0607` vs `+0.0802`); on `L00_E106`, `ΔL` was near zero and opposite in sign (`-0.00253` vs `+0.00253` on domain, `+0.00397` vs `-0.00341` on contrast), reflecting an inter-engine noise floor across 39 downstream discrete top-8 / sparse-attention layers of the same magnitude (`~0.002–0.005` nats) as single-expert removal effects in layers `0–2`.
   - **Which binary runs each stage:** Only the two-stage causal ablation (`ablation.py run --stage 1` and `ablation.py run --stage 2`; `Stage 1` `base` is identical across both binaries) runs on `8f7c9672…`. Every other stage of protocol B — `C0`, `C1`, hyperparameter `search`, `suite` training and held-out checks, and all `evaluate.py` loss, repetition and MMLU runs — runs on the unmodified `37b4d430…` binary (`local.json` is restored automatically in a `finally` block immediately after `ablation.py select`). No frozen `train/*.py`, `train/settings.json` or `spec/` file changed; this document's pre-run freeze text at commit `04f8c9a` (`sha256: 9f37b329ec957605b0bd814fbd43517f10d1859f71bcbece98570ac7b8961bb9`) stands unchanged above this section.
