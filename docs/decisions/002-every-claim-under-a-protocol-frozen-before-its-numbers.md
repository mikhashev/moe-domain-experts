---
adr: 002
title: "Make every claim under a protocol frozen before its numbers, and open the test once"
status: accepted
date: 2026-12-22
deciders: [Mike Shevchenko]
consulted: []
related: [ADR-001, ADR-004]
session: "the repository's own history: map/PREREG.md (stage 1 frozen 2026-12-22), cache/PREREG.md (frozen 2026-12-28, commit 234d55e), cache/SPEED-PREREG.md (frozen 2026-12-29, commit 426520e)"
---

# ADR-002 — Every claim under a protocol frozen before its numbers; the test is opened once

> **Accepted as recorded practice.** No separate decision was written for this rule; it is what the repository has done since its first results (README "Set-up": "Every rule was written down before its run"), and each protocol below was frozen on the maintainer's word, as the protocol itself records. This record writes the practice down on 2026-12-30; the date above is the first frozen protocol file in the repository.

## Context and Problem Statement

A result about which experts go with which text is easy to fit to the data after the fact: choose the threshold, the domains, the windows or the split after seeing the numbers, and almost any association can be made to look real. A shared map is only worth joining if each part of it was measured the same honest way.

## Decision

**Every claim of this project comes from a protocol that was written and frozen before any of its numbers were read.** In particular:

1. The question, the data (by checksum), the method, the thresholds and what counts as success are fixed in a `PREREG.md` file and committed before the run.
2. Selection is done on one split only (discovery); a second split (validation) is read once, and its result is committed before a third (test) is opened, **once**, with nothing changed in between.
3. A change after the freeze is added at the end of the protocol with its date and reason, never rewritten into the text above. A step the protocol asked for and that was not done is said there too.
4. Each result says what it does **not** show, next to the result.
5. Code is committed, and where possible reviewed and recomputed by someone else, before its output is read.

### Rationale

It is the only way a reader can tell a finding from a fitted story, and the only way records and results from different people can be put side by side.

## Confirmation

The three protocols of the repository, each with its record of the runs:

- [`map/PREREG.md`](../../map/PREREG.md): stage 1 frozen 2026-12-22; items 17 to 19 freeze the selected sets before validation and open the test once.
- [`cache/PREREG.md`](../../cache/PREREG.md): frozen 2026-12-28 (commit `234d55e`); validation (`abfe524`) before test, opened once (`49fa983`).
- [`cache/SPEED-PREREG.md`](../../cache/SPEED-PREREG.md): frozen 2026-12-29 (commit `426520e`) before any engine run; three changes after the freeze written in its "Changes after the freeze".

## Consequences

- **Positive:** results can be checked and joined; failures are reported as plainly as successes (README section 5, criterion 3 not passed).
- **Negative:** slower: a good idea found after the freeze waits for its own protocol.
