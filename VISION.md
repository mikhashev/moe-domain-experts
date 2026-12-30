# Vision

> An open map, across models and engines, of which experts of a mixture-of-experts model go with which kind of text: measured under frozen protocols, shared as records that carry no text.

## Why this exists

A model with many experts sends each token to a few of them. Some experts are used mostly for one kind of text. Knowing which is useful in three ways (below), but today each person who wants to know has to build their own instrument, on their own model and engine, and their numbers cannot be put next to anyone else's.

This project measures that association in the open: on public texts, with code anyone can run, under a protocol written before the numbers, and in a record format that lets records from different people, models and engines be checked and joined. The first map, for one model on one engine, is in [section 6 of the README](README.md#6-the-open-expert-map-on-wikipedia-2026-12-23).

## What the map is for

1. **Train only the experts a domain needs, on one card, and load them back** into the compressed model that is served. Sections 1 to 5 of the README did this on private texts. At the one budget tested, training the map's experts was no better than training equally many busy experts of the same layers ([section 5](README.md#5-training-the-68-against-a-control-group)), so whether the map tells you *where* to train is still an open question, not a promise.
2. **Run a large model on a small card.** An engine that keeps only part of the experts in video memory can keep the ones a kind of text uses. Measured for coverage ([section 7](README.md#7-domain-cache-profiles-from-the-open-map-2026-12-28)) and for speed on one 12 GB card ([section 8](README.md#8-speed-of-the-cache-profiles-on-a-12-gb-card-2026-12-29)).
3. **A profile of one's own workload, kept on one's own machine.** The same tools, run on your own texts, give a cache profile for what you actually do. It stays with you unless you choose to share it.

## Principles

- **Nothing is claimed beyond what was measured.** Every claim comes from a protocol frozen before its numbers; the held-out test is opened once; what a result does not show is written next to it ([ADR-002](docs/decisions/002-every-claim-under-a-protocol-frozen-before-its-numbers.md)).
- **Records carry no text and no token IDs.** A routing record holds counts (and, where the engine gives them, router weights) per layer and expert. Even so, a routing profile can say something about the texts behind it, so **a record leaves a machine only by its owner's explicit choice** ([ADR-001](docs/decisions/001-the-record-format-collector-and-merge-check-live-here.md), [ADR-003](docs/decisions/003-hold-back-the-68-publish-the-open-maps-sets.md)).
- **Reproducible.** Inputs are named by checksum, code is committed before it is run, and the published numbers can be recomputed from the published files.
- **Not tied to one engine.** The format, the collector and the check that two record files may be joined live here; an engine needs only small hooks ([ADR-001](docs/decisions/001-the-record-format-collector-and-merge-check-live-here.md)).
- **Open.** Code under MIT; records, maps and profiles under CC0 so anyone can combine them ([ADR-004](docs/decisions/004-cache-profiles-as-strp-v1-under-cc0-code-under-mit.md)).

## What this is not

- Not a collection of texts. Texts stay with whoever owns them; only token-free records are shared, and only by choice.
- Not a claim that an expert "holds the knowledge" of a domain. The map is an association between routing and text; what follows from it is measured separately or not claimed.
- Not a fork of any engine. Engine changes are small, independent hooks offered upstream.
