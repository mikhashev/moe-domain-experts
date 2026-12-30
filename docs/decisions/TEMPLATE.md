# Decision record template

One file per decision, named `NNN-kebab-title.md`. A record is added to, not rewritten: a later change goes into a dated amendment at its end, or into a new record that supersedes it.

Adapted from the template of [DPC Messenger](https://github.com/mikhashev/dpc-messenger) (itself built on [MADR 4.0](https://github.com/adr/madr) and RFC 3's minimum: context, decision, rationale).

## Front matter

Always present.

```yaml
---
adr: NNN
title: "Title in imperative mood"
status: proposed | rejected | accepted | implemented | deprecated | superseded-by-NNN
date: YYYY-MM-DD          # the day the decision was made
deciders: []              # who makes the final call
consulted: []             # who gave input
related: [ADR-NNN]        # cross-references
session: ""               # where it was decided: "team chat N, YYYY-MM-DD", a commit, a file
---
```

**Status is only what is true.** `accepted` needs a cited decision in `session` (a dated chat message, a commit, a release). Without one the record is `proposed`. `implemented` means it is also built, with the commit named. Keep the field to one word; a qualification goes in the body.

**Public repository.** Write nothing a reader outside the team should not see: no texts or subjects of private corpora, no personal data, no machine paths. Cite a chat by its number and date only.

## Sections

### Context and Problem Statement (required)

Why the decision is needed. One paragraph at least.

### Decision (required)

What was decided, one line first, then the details.

#### Rationale (required)

Why this option over the others.

### Considered Options (optional)

The alternatives, one line each, with what speaks for and against them.

### Prior art (optional)

How others solve the same problem, one line per finding with its address, and what we take from it or why not. "Nothing found" names where it was searched and when.

### Consequences (optional)

What changes because of the decision: good, bad, neutral.

### Confirmation (optional)

How to check that the decision is followed: a test, a command, a file to look at.

### Open Questions (optional)

What is not decided yet, and who decides it.

### References (optional)

Files, commits, releases and links.
