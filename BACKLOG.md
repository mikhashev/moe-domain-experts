---
project: moe-domain-experts
entry_level: h3
status_machine: v1
language_cutoff: 2026-12-30
---

# Backlog

What is broken or wanted, and the first step. The format is DPC Messenger's [backlog format](https://github.com/mikhashev/dpc-messenger/blob/main/docs/BACKLOG_FORMAT.md): one `###` entry per problem, named as a claim, with `(PRIORITY, STATUS, date — origin)` at the end of its heading. *Observed* is what was seen, with its source; *Inferred* is what that is taken to mean. An entry leaves for good only with the evidence that closed it. Why the work exists: [VISION.md](VISION.md); where it sits: [ROADMAP.md](ROADMAP.md); what was decided: [docs/decisions/](docs/decisions/).

## OPEN

### THE-COLLECTOR-IS-TIED-TO-ONE-MODEL-AND-ONE-ENGINE: the scripts in map/ read only Strata's routing dump and assume one model's shape, so nobody can point them at their own model or engine and get a record the analysis accepts (HIGH, open, 2026-12-24 — team chat 170, 2026-12-24)

- **Observed.** `map/run.py` has `LAYERS = 40`; `map/record.py` counts the top 8 of 256 experts per layer (`hits [4, layers, 256]`); record schema 4 and a manifest with checksums exist (`map/manifest.py`), but no command decides whether two record files may be joined. Checked 2026-12-24 and again 2026-12-30.
- **Inferred.** The test of being ready: another person installs the package, names their model and a folder of texts, and gets a checked record file the analysis accepts with no hand edits. The pieces: the model's shape (MoE layers, experts, top-k, which physical layers are MoE) from an engine adapter, refusing architectures it does not support; collection (texts → windows → engine adapter → checked records) split from analysis; the two record levels of [ADR-001](docs/decisions/001-the-record-format-collector-and-merge-check-live-here.md); a merge check over checkpoint, quantization, tokenizer, window rule, masks and weight meaning, with engines compared on the same windows first and quantizations kept apart until shown to agree. Checks each adapter needs: the model's outputs unchanged with collection on, every position counted exactly once, the same counts at different chunk sizes, the cost of collection measured. Prefix caching and speculative decoding can count a position twice or count rejected draft tokens.
- **First step:** package the current Strata collector with the shape taken from the adapter (one architecture supported, the rest refused) and a merge-check command, with small test records in the repository.
- **Depends on:** [ADR-001](docs/decisions/001-the-record-format-collector-and-merge-check-live-here.md).
- **filed:** team · 2026-12-30

### NO-SECOND-ENGINE-TURNS-ITS-ROUTING-INTO-MAP-RECORDS: the map has records from one engine only, so its format has never been tested anywhere else (MEDIUM, open, 2026-12-24 — team chat 170, 2026-12-24)

- **Observed.** vLLM's documentation (`docs/training/rollout_artifacts/routed_experts.md`, read 2026-12-24, not re-read for this entry): `--enable-return-routed-experts` returns the routed expert IDs of every MoE layer for every token of a request; no router weights; it needs prefix caching on (the default) and refuses adaptive speculative verification, PP > 1 and PCP > 1.
- **Inferred.** The shortest way to a second engine. Its records can only be the counts-only level. With prefix caching on, check that cached prefix positions are counted exactly once before any record is trusted.
- **First step:** once the counts-only level exists, write the adapter for one small MoE model that both engines run, and compare its counts with Strata's on the same windows.
- **Depends on:** `THE-COLLECTOR-IS-TIED-TO-ONE-MODEL-AND-ONE-ENGINE`.
- **filed:** team · 2026-12-30

## BACKLOG

### SPEED-IS-MEASURED-ON-ONE-CARD-ONLY: the speed of the cache profiles is known for one RTX 3060 with one old CPU and one pack, and for nothing else (RESEARCH, open, 2026-12-29 — README section 8)

- **Observed.** README section 8 and `cache/SPEED-PREREG.md`: RTX 3060 12 GB, a 4-core CPU without AVX2, 32 GB RAM, the Balanced GSQ-RCO IQ3_XXS pack, each run a fresh process; no other card, CPU or pack is claimed. README, "What is next", lists speed on other cards and CPUs, and on decode with a partly filled cache, as open. The sha256 of each run's generated ids and each run's time were not kept ("Changes after the freeze").
- **Inferred.** Whether a few points of covered lookups give measurable speed depends on the card, the CPU and the link between them (README section 7, "Not claimed"), so the 0.4 to 1.3 % of section 8 cannot be carried to another machine.
- **First step:** a pre-registration for a second machine, written from `cache/SPEED-PREREG.md` with its three changes after the freeze fixed in advance (keeping the witness and the run times), frozen before any run ([ADR-002](docs/decisions/002-every-claim-under-a-protocol-frozen-before-its-numbers.md)).
- **filed:** team · 2026-12-30

### THE-TRAINING-CHAIN-HAS-ONLY-RUN-ON-PRIVATE-TEXTS: sections 1 to 5 cannot be repeated from outside, because their texts are private (RESEARCH, open, 2026-12-21 — README, What is next)

- **Observed.** README, "What is next": the training chain of sections 2 to 5 on the open corpus of section 6 is not done; the list of the 68 experts is held back ([ADR-003](docs/decisions/003-hold-back-the-68-publish-the-open-maps-sets.md)). Also listed there: training with a term that holds the model in place on other text, or fewer steps, with a measure of repetition at every evaluation, and sampled generation.
- **Inferred.** On the open corpus the expert list can be published and the control-group comparison of section 5 repeated by anyone.
- **First step:** a pre-registration for training on one domain of the open map, frozen before any run, with: the control arm of section 5 (equally many busy experts of the same layers); an arm of random experts with the same number per layer, and one chosen by the measured effect of removing each expert; the tokens each trained expert actually received, logged per arm, since equal steps are not equal updates; a holding term on other text, with the share of repeated 4-grams and a set of domain tasks with checkable answers beside the loss ([note](docs/expert-training-next-step.md)). After TRAINED-EXPERTS-ARE-NOT-MEASURED-THROUGH-TUNDRA-LORA.
- **filed:** team · 2026-12-30

### SEVERAL-DOMAIN-ADAPTERS-ON-ONE-BASE-ARE-UNTESTED: whether adapters of several domains, trained on the same base experts, can be served together by weighting them per request is untested; for one linear head on a shared representation a theorem says that sum is exactly the ensemble of the outputs, and in the SwiGLU experts it holds only to first order in the adapters (RESEARCH, open, 2026-12-31 — team chat 869-882)

- **Observed.** Tundra `585194c3a` (2026-12-31) takes LoRA scales per HTTP request, with a separate prefix cache per adapter setting; `bfecf603e` loads LoRA on the routed experts. aimbit-ni/math `f869d61`, `entries/platonic-representations` (Lean 4, standard axioms, exact models only): `ThetaWeightSpace.hive_single_backbone_merge` — linear heads on one backbone in one frame merge into exactly the weighted ensemble of their outputs; `relu_neuron_swap_merge_nogo` — averaging the weights of two networks that compute the same function in different neuron orders can give zero.
- **Inferred.** Adapters trained from the same base experts share that base's frame, so weighting them per request avoids the averaging failure. Our adapters sit on gate, up and down of nonlinear SwiGLU experts in 40 layers, so the sum equals the ensemble only to first order in the adapters, with cross terms between the three matrices and between layers; that is what the scales 0.5 and 1 measure. Adapters on different bases, or experts merged by plain weight averaging, would need an alignment first. Nothing here is measured on our models.
- **First step:** after TRAINED-EXPERTS-ARE-NOT-MEASURED-THROUGH-TUNDRA-LORA, train a second domain's adapter on the same base and score both domains with each adapter alone, both at scale 0.5, and both at scale 1, on the same windows.
- **filed:** team · 2026-12-31

### THE-COST-OF-AN-EXPERT-ADAPTER-AT-RUN-TIME-IS-UNMEASURED: nobody has measured what a LoRA on the routed experts costs in speed, memory and load time in Tundra, so its advantage over re-encoded experts is not known (RESEARCH, open, 2027-01-01 — docs/expert-training-next-step.md)

- **Observed.** The protocol prepared for TRAINED-EXPERTS-ARE-NOT-MEASURED-THROUGH-TUNDRA-LORA scores loss only. The note asks also for prefill, decode, peak VRAM, RAM and load time.
- **Inferred.** Re-encoded experts run through the engine's ordinary kernels, while an adapter adds its own products for every routed expert it touches, so the two ways in may cost differently even at equal loss.
- **First step:** after that loss measurement, a pre-registration for the same pack with no adapter, with the adapter at scale 1, and with the re-encoded experts, each with the drafter off and on.
- **Depends on:** TRAINED-EXPERTS-ARE-NOT-MEASURED-THROUGH-TUNDRA-LORA.
- **filed:** team · 2027-01-01

### FORMAL-SPECS-COVER-ONLY-PROTOCOL-B-DECISION-RULE: Lean 4 specifications, answer tables, CI checks and Orbit call-graph links cover Protocol B's reading rule in spec/, but not yet map/, cache/ or a GitHub Actions workflow (MEDIUM, open, 2027-01-02 — research group chat 121, 126, 133-134)

- **Observed.** `spec/RuleSpec.lean`, `spec/Graph.lean`, `spec/rules.json` and `train/tests/test_rule_spec.py` check Protocol B's decision logic, Lean kernel dependency graph (`spec/lean_graph.jsonl`) and Orbit Python definitions locally before freezing `train/PREREG.md` (Mike, research group chat 126 and 134). `map/` (quota, screening and record schema 4), `cache/` (STRP v1 header/budget arithmetic) and `.github/workflows/` have no Lean specification or automated CI gate yet.
- **Inferred.** Extending the same no-Mathlib `lean --run` table + `Graph.lean` + `rules.json` + Orbit DuckDB check across `map/` and `cache/` and running `lean` + `unittest` in GitHub Actions will keep every protocol's discrete invariants machine-checked on push without slowing down Protocol B's freeze.
- **First step:** after `train/PREREG.md` is frozen, add `.github/workflows/ci.yml` running `lean --run spec/RuleSpec.lean`, `lean spec/Graph.lean` and `python -m unittest`, then add `spec/MapSpec.lean` and `spec/CacheSpec.lean` linked through `spec/rules.json`.
- **Also not in spec/ yet (research group chat 176-180, 2027-01-02):** Protocol B's hyperparameter search, `train/trainer.py` `choose_hyperparameters` and `max_other_harm`. `spec/RuleSpec.lean` covers the reading rule (`rule.py`; `noHarmDomain` is one-sided, harm at most +0.01) and `apply_c0_share`, not the search. To add in `spec/` without touching the frozen `trainer.py` or `PREREG.md`: the search is at most 7 runs; rate 0.0001 runs only while the last rate improved on step 0 and was the best; the other-domain check is one-sided (harm at most +0.01, improvement allowed), the same as `noHarmDomain`, which is how the PREREG phrase "stays within 0.01 of step 0" is read. The search of 2027-01-02 chose rate 0.001, stop 150 and KL weight 0, with every other domain improved by 0.022-0.048 nats.
- **filed:** team · 2027-01-02

## BLOCKED ON DECISION

### STRATA-HAS-NO-COMMAND-TO-ADD-DOMAINS-TO-THE-MAP: no command in Strata lets a user map their own domains on open texts and share token-free records, so the shared pool cannot start inside the engine (HIGH, open, 2026-12-23 — README, What is next; waits for Strata's maintainers)

- **Observed.** Proposal issue [Niko1221/Strata#11197](https://github.com/Niko1221/Strata/issues/11197), opened 2026-12-23, closed 2026-12-31 in the clean-up after Strata v0.2.48, with a general note to update and no answer on the proposal itself. A related pull request, Strata#9920 (an opt-in expert tap, `STRATA_EXPERT_TAP`), was closed the same day in the same clean-up, with a request to rebase and open a fresh one if it is still needed.
- **Inferred.** Collection outside the engine ([ADR-001](docs/decisions/001-the-record-format-collector-and-merge-check-live-here.md)) does not wait for this; a command in the engine would make adding a domain easy for people who do not run scripts.
- **First step:** build the external collector first (ADR-001, entry THE-COLLECTOR-IS-TIED-TO-ONE-MODEL-AND-ONE-ENGINE); then, if a command inside Strata is still wanted, open a fresh issue with the working tool, an example run and test records. A pull request only after the scope is agreed there.
- **Depends on:** THE-COLLECTOR-IS-TIED-TO-ONE-MODEL-AND-ONE-ENGINE, then Strata's maintainers.
- **filed:** team · 2026-12-30

### STRATA-ROUTING-HOOKS-STAY-SILENT-ON-A-FILE-THEY-CANNOT-USE: the official Strata's research hooks do not report a dump they could not write, until the fix offered in #10753 is merged (MEDIUM, open, 2026-12-22 — README, Set-up; waits for Strata's maintainers)

- **Observed.** README, "Set-up": a port of our fix to the current Strata is offered upstream, [Niko1221/Strata#10753](https://github.com/Niko1221/Strata/pull/10753): open, last updated 2026-12-22, checked 2026-12-30. `map/PREREG.md`, "The dump contract": "the reference build does not report a dump it could not write".
- **Inferred.** Until it is merged, every collector on the official build must check the dump itself, as `map/run.py` and `map/dump.py` do under the dump contract.
- **First step:** answer review when it comes; rebase on Strata's current main if asked.
- **Depends on:** Strata's maintainers.
- **filed:** team · 2026-12-30
