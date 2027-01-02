# Roadmap

> **Last updated:** 2027-01-02 · **Current release:** v0.4 ([10.5281/zenodo.25723490](https://doi.org/10.5281/zenodo.25723490)) · Why the project exists: [VISION.md](VISION.md)

## Status

| Phase | Status | Where | Decision / backlog entry |
|---|---|---|---|
| 1. Training a few experts, private texts | done, v0.2 (answer: half yes) | [README §1–5](README.md#results) | [ADR-002](docs/decisions/002-every-claim-under-a-protocol-frozen-before-its-numbers.md), [ADR-003](docs/decisions/003-hold-back-the-68-publish-the-open-maps-sets.md) |
| 2. The open expert map | done, v0.3 | [README §6](README.md#6-the-open-expert-map-on-wikipedia-2026-12-23), [`map/PREREG.md`](map/PREREG.md) | [ADR-002](docs/decisions/002-every-claim-under-a-protocol-frozen-before-its-numbers.md) |
| 3. Cache profiles: coverage | done, v0.4 | [README §7](README.md#7-domain-cache-profiles-from-the-open-map-2026-12-28), [`cache/PREREG.md`](cache/PREREG.md) | [ADR-004](docs/decisions/004-cache-profiles-as-strp-v1-under-cc0-code-under-mit.md) |
| 4. Cache profiles: speed on a 12 GB card | done, not yet in a release | [README §8](README.md#8-speed-of-the-cache-profiles-on-a-12-gb-card-2026-12-29), [`cache/SPEED-PREREG.md`](cache/SPEED-PREREG.md) | [`SPEED-IS-MEASURED-ON-ONE-CARD-ONLY`](BACKLOG.md) |
| 5. Loading trained experts into an engine | done for Tundra's LoRA: loss and run-time cost | [README §9](README.md#9-the-trained-experts-as-a-lora-in-tundra-2027-01-01), [§10](README.md#10-what-the-lora-costs-at-run-time-in-tundra-2027-01-02) | [Tundra#121](https://github.com/alesha-pro/Tundra/issues/121) (prompt reading with a LoRA) |
| 6. Portable collector, record format, merge check | open | [README, Taking it to another engine](README.md#taking-it-to-another-engine) | [ADR-001](docs/decisions/001-the-record-format-collector-and-merge-check-live-here.md), [`THE-COLLECTOR-IS-TIED-TO-ONE-MODEL-AND-ONE-ENGINE`](BACKLOG.md) |
| 7. A second engine | open | — | [`NO-SECOND-ENGINE-TURNS-ITS-ROUTING-INTO-MAP-RECORDS`](BACKLOG.md) |
| 8. A shared pool of records from many people and models | open | [README, What is next](README.md#what-is-next) | [ADR-001](docs/decisions/001-the-record-format-collector-and-merge-check-live-here.md), [`STRATA-HAS-NO-COMMAND-TO-ADD-DOMAINS-TO-THE-MAP`](BACKLOG.md) |

"Done" means: the protocol was frozen, the runs were made, the result is in the README with its data. It does not mean that the question is closed for other models, packs, cards or languages.

## Phases

### 1. Training a few experts (v0.1–v0.2, done)

Find the experts of one domain, show that the model needs them, train only them on one 32 GB card and put them back into the compressed model. Answer at one budget: training works and survives the way back, but is not specific to the selected experts. Private texts, so not repeatable from outside; the list of the 68 trained experts is held back ([ADR-003](docs/decisions/003-hold-back-the-68-publish-the-open-maps-sets.md)). Follow-ups on the open corpus: [`THE-TRAINING-CHAIN-HAS-ONLY-RUN-ON-PRIVATE-TEXTS`](BACKLOG.md).

### 2. The open expert map (v0.3, done)

The question of section 1, asked again on public Wikipedia texts with the official Strata release: all four domains replicated on validation and on a test set opened once. Sets, token-free records, manifest and texts are on Hugging Face ([`moe-expert-map-en-core-v1`](https://huggingface.co/datasets/mikhashev/moe-expert-map-en-core-v1)).

### 3. Cache profiles, coverage (v0.4, done)

A secondary analysis of the map's frozen data: a domain profile covers 2.2 to 5.1 points more of its domain's expert lookups than a general one, and 7 to 11 points less on other domains. Profiles shipped as STRP v1 files ([ADR-004](docs/decisions/004-cache-profiles-as-strp-v1-under-cc0-code-under-mit.md)).

### 4. Cache profiles, speed on a 12 GB card (done, README section 8)

One RTX 3060, one pack, 204 runs: a domain profile decodes its own text 0.4 to 1.3 % faster than the general one and 3.8 to 7.0 % faster than the engine's own. Other cards and CPUs are open.

### 5. Loading trained experts into an engine (done for Tundra's LoRA: loss and run-time cost)

Strata reads changed experts from a second file (README section 3). Tundra (`f0bd1e7f3`) adds our adapter at run time as a LoRA on the served 2- to 3-bit experts: on 2027-01-01, under a protocol frozen in advance, the trained 68 kept their gain there (0.135 nats on the domain), as good as the re-encoded model, with no harm elsewhere (README section 9). On 2027-01-02 its run-time cost was measured (README section 10): about 150 MiB of VRAM and a few seconds of load, but prompt reading at 0.41-0.49 of the served speed with every expert in VRAM and 0.14-0.24 with a third of them, by the engine's source because it switches its fast prefill paths off around a routed LoRA ([Tundra#121](https://github.com/alesha-pro/Tundra/issues/121)); the re-encoded copy keeps full speed. FROST packs refuse a routed-expert LoRA since Tundra `ff5faeda8` ([Tundra#94](https://github.com/alesha-pro/Tundra/issues/94)). Why this came first and what follows it: [docs/expert-training-next-step.md](docs/expert-training-next-step.md).

### 6. Portable collector, record format, merge check (open)

Today the collector reads only Strata's routing dump and assumes one model's shape. The next step is a collector that takes the model's shape from an engine adapter, two record levels (counts only; counts and weights), and a command that says whether two record files may be joined ([ADR-001](docs/decisions/001-the-record-format-collector-and-merge-check-live-here.md)).

### 7. A second engine (open)

An adapter for an engine that already reports routed expert IDs, for example vLLM, to test that the format holds outside Strata. Its records would be counts only.

### 8. A shared pool of records (open)

Many people adding their own domains, models and engines, with records joined only where the merge check allows. Needs phase 6 and an easy way to collect inside an engine: proposed to Strata in [Niko1221/Strata#11197](https://github.com/Niko1221/Strata/issues/11197), closed 2026-12-31 in a release clean-up without an answer on the proposal. Records are shared only by their owner's choice.
