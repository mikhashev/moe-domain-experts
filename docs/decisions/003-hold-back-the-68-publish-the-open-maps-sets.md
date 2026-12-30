---
adr: 003
title: "Hold back the list of the 68 trained experts; publish the open map's sets"
status: accepted
date: 2026-12-21
deciders: [Mike Shevchenko]
consulted: []
related: [ADR-001]
session: "README, What is next (since commit a3586f1, 2026-12-21); the open map's sets published with v0.3, 2026-12-23"
---

# ADR-003 — The list of the 68 trained experts is held back; the open map's sets are published

> **Accepted.** Stated in the README since 2026-12-21 (commit `a3586f1`) and followed in every release since.

## Context and Problem Statement

Sections 1 to 5 of the README selected and trained 68 experts on private texts, which cannot be published. The list of those experts is a product of those texts.

## Decision

**The list of the 68 experts is not published.** The sets of the open expert map (README section 6), selected on public Wikipedia texts, are published with the records they come from.

### Rationale

From the README, "What is next": "by running other texts through the model, anyone could work out from it what the private texts are about." A list of experts tied to a domain is a fingerprint of that domain. On public texts there is nothing to protect, so there everything is published.

## Consequences

- **Negative:** the numbers of sections 1 to 5 cannot be repeated from outside.
- **Positive:** the training chain is to be repeated on the open corpus, where its expert list can be published (backlog: `THE-TRAINING-CHAIN-HAS-ONLY-RUN-ON-PRIVATE-TEXTS`).
- The same reasoning is why, under [ADR-001](001-the-record-format-collector-and-merge-check-live-here.md), a record leaves a machine only by its owner's explicit choice.

## References

- README, "What is next" and section 6, "Data and code"
- [huggingface.co/datasets/mikhashev/moe-expert-map-en-core-v1](https://huggingface.co/datasets/mikhashev/moe-expert-map-en-core-v1)
