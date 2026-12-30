---
adr: 004
title: "Ship cache profiles as STRP v1 files under CC0, the code under MIT"
status: accepted
date: 2026-12-28
deciders: [Mike Shevchenko]
consulted: []
related: [ADR-002]
session: "release v0.4, 2026-12-28 (cache/PREREG.md, record of the runs, item 6: commit 6396ced, DOI 10.5281/zenodo.25723490)"
---

# ADR-004 — Cache profiles are STRP v1 files under CC0; the code is MIT

> **Accepted; built and shipped in v0.4** ([10.5281/zenodo.25723490](https://doi.org/10.5281/zenodo.25723490)).

## Context and Problem Statement

The cache analysis of README section 7 ranks the pairs (layer, expert) of a pack for an engine that fills its expert cache once from a ranked profile. To be useful the result has to be a file an engine reads as it is, and free to combine with other people's.

## Decision

1. **Profiles are written as STRP v1 files** (81,944 bytes for 40 × 256 experts), the format of `read_expert_profile` in Strata and Tundra, read with `--expert-profile`. `cache/coverage.py` writes them; their checksums are in `cache/results/result_test.json`.
2. **The profiles are CC0 1.0**, as the map's records and sets are (`map/PREREG.md`, "Where things live and under what licence"). **The code is MIT** (`LICENSE`).
3. Each profile names the one pack it was ranked for (Balanced v3, by sha256) and is not claimed for any other.

### Rationale

An existing engine format needs no new loader. CC0 lets anyone combine profiles and records without tracking licences; MIT keeps the code reusable.

## References

- [`cache/results/profiles/README.md`](../../cache/results/profiles/README.md)
- README section 7, "Data and code"; "Credits and licence"
- [`cache/PREREG.md`](../../cache/PREREG.md), record of the runs, items 4 and 6
