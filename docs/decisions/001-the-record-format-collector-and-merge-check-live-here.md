---
adr: 001
title: "Keep the record format, the collector and the merge check in this repository; give engines only small hooks"
status: accepted
date: 2026-12-30
deciders: [Mike Shevchenko]
consulted: []
related: [ADR-002, ADR-003]
session: "team chat 620-622, 2026-12-30"
---

# ADR-001 — The record format, the collector and the merge check live in this repository

> **Accepted, 2026-12-30 (maintainer, team chat 620–622).** Nothing of it is built yet beyond what the map of v0.3 already uses; the work is in [BACKLOG.md](../../BACKLOG.md).

## Context and Problem Statement

The open expert map (README section 6) was collected with scripts that read one engine's routing dump (Strata's `STRATA_DBG_FEAT`) and assume one model's shape: `map/run.py` has `LAYERS = 40`, `map/record.py` counts the top 8 of 256 experts per layer, and the records are schema 4 with a manifest of checksums. Nobody can point these scripts at another model or engine, and no command decides whether two record files may be joined. A shared map of many models and engines needs one format that every engine can fill, and one place that says what may be joined.

## Decision

**The record format, the collector and the check that two record files may be joined live here, in this repository. An engine gets only small, independent hooks**, each useful on its own and offered upstream as its own change. These are the three of the README section "Taking it to another engine":

1. a record of the routing: for every token and layer, which experts were chosen and, where the engine has them, with what weight;
2. a mask that removes given experts from the choice before the top k are taken (only for tests of need);
3. a way to load changed experts.

**Records carry no text and no token IDs.** A record holds, per layer and expert, how often the expert was chosen and, at the second level, the sum of its router weights; it identifies each window only by a checksum. **A record leaves a machine only by its owner's explicit choice.**

**Two levels:**

- **counts only**: hit counts per layer and expert, with their denominators. Enough for selection and for cache profiles. An engine that reports only expert IDs (for example vLLM's routed-expert output) can fill this level.
- **counts and weights**: the same plus the sum of router weights per layer and expert, as schema 4 already holds. A missing weight is marked in the record, never filled in.

### Rationale

- Engines change fast and have their own maintainers; a format kept inside one engine would tie the map to it. A small hook is easier to accept upstream than a whole tool, and the same collector can then read every engine that has the hook.
- Records joined from different engines, quantizations or window rules can disagree for reasons that have nothing to do with the text (README section 6 and `map/PREREG.md` item 7: our build and the release binary choose the same set in another order at 35 % of positions). The check that decides what may be joined must sit with the format, not with each engine.
- Routing is less than text, but not nothing: README "What is next" explains why the list of the 68 experts is held back ([ADR-003](003-hold-back-the-68-publish-the-open-maps-sets.md)). `map/PREREG.md` already says that token-free aggregates are not claimed to be private. Hence the owner's explicit choice for every record that leaves a machine.

## Consequences

- **Positive:** one format and one check for every engine; engine changes stay small and independent.
- **Negative:** this repository has to keep adapters in step with engines it does not control.
- **Neutral:** records of the existing map (schema 4) are the counts-and-weights level as they stand.

## Confirmation

- A record file contains no text, no token IDs and no token strings. Schema 4 is written that way by `map/record.py`; a test of the collector that refuses a record carrying any of them is still to be written.
- The merge check refuses two files that differ in model checkpoint, quantization, tokenizer, window rule, masks or weight meaning, unless a comparison on the same windows has shown that they agree.

## Open Questions

- Whether a window's checksum may stay in a record taken on private text: it does not carry the text, but it can confirm a guessed one. The owner of the texts decides; the format should let it be left out.

## References

- README, "Taking it to another engine" and "What is next"
- `map/PREREG.md`, "What is recorded per window" and "Where things live and under what licence"
- `map/record.py` (record schema 4), `map/manifest.py`
- [Niko1221/Strata#11197](https://github.com/Niko1221/Strata/issues/11197), the proposal of a mapping tool to Strata
