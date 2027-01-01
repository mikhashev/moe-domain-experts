# Training MoE experts: why, and what to check next

Note from a discussion on 2027-01-01, translated from Russian. Status: a proposed experiment. No new training, GPU run or check of an implementation was made for this note. The open work it touches is tracked in [BACKLOG.md](../BACKLOG.md), mainly `TRAINED-EXPERTS-ARE-NOT-MEASURED-THROUGH-TUNDRA-LORA`, `THE-TRAINING-CHAIN-HAS-ONLY-RUN-ON-PRIVATE-TEXTS` and `SEVERAL-DOMAIN-ADAPTERS-ON-ONE-BASE-ARE-UNTESTED`.

## Goal

Improve a model on a chosen domain by training a limited set of expert parameters with the rest of the base frozen. Ship the result as a separate adapter or as changed expert tensors, and check it directly in the engine and quantization that will be used.

Expected practical value:

- Fewer trained parameters and less optimizer state than full fine-tuning.
- One stored base with several domain adaptations.
- Specialization that can be updated and rolled back in a controlled way.
- A measurable check of which changes survive quantization and hold in real inference.

Training memory also includes the base weights, activations, temporary dequantization and work buffers. Selective training needs its own measurement of peak memory and time.

## Results already described

Source: this repository's [README](../README.md), as read during the discussion.

- 68 experts of Qwen4-35B-A3B were trained on one 32 GB card.
- A gain of about 0.14 nats of next-token loss on new domain texts survived re-encoding into the compressed format in use.
- A control group of equally many busy but non-specialized experts in the same layers gave a comparable gain.
- Tundra supports LoRA on the 3D tensors of Qwen4's routed experts on sm_86, and its loader accepted the adapter file in a check on the CPU.
- Whether this adapter keeps its gain when run in Tundra is marked in the README as not measured yet. Training used the original BF16 experts, while in Tundra the adapter is added to a low-bit base.

*Added 2027-01-01:* measured since. The adapter keeps its gain in Tundra, as good as the re-encoded model, with no harm elsewhere; speed and memory are not measured yet ([README section 9](../README.md#9-the-trained-experts-as-a-lora-in-tundra-2027-01-01)). Step 1 of the plan below is done for the loss.

The next priority follows: reproduce the value of the adaptation in the target inference, and find out separately whether the way experts are selected gives an advantage at an equal budget.

## The smallest next experiment

### Question

Does the already trained expert adapter keep its improvement on new domain data when loaded on top of a specific quantized base in Tundra?

### Fix before the run

- The Tundra revision, the model, the exact base files and their checksums.
- The adapter, the base it was trained on, the list of tensors, shapes, layer and expert indices, and the scales applied.
- The tokenizer, the template, how text is cut into windows, the mask of scored tokens and the aggregation rules.
- Separate sets: target domain, neighbouring domain, general control.
- The primary metric, the allowed degradation, and the latency and memory budget.

The held-out set stays closed until the final evaluation. If the adapter's scale is tuned, use a separate validation set.

### Compare

1. The target quantized base without an adapter.
2. The same base with the domain expert adapter.
3. The same base with a control adapter trained on busy non-specialized experts, if a compatible artifact is available.
4. The adapter at scale zero, to check that it switches off correctly, if the loader supports this.

Start with one fixed profile per request, without a new router, steering or a drafter. Context and cache settings must be the same in all conditions.

### Measure

- Mean next-token loss in nats on the same tokens.
- The paired difference in loss over independent units of data: documents, authors or groups, as the protocol defines them.
- The uncertainty over those units, without treating dependent windows as independent observations.
- Checkable domain tasks: for code, running tests; for other fields, an answer criterion chosen in advance.
- Regressions on the neighbouring and general domains.
- Prefill, decode, peak VRAM, RAM and load time.
- Changes in the outputs when the adapter is applied, and the absence of NaN and Inf.

If the engine does not output the probabilities needed, set up a reproducible scoring run separately. The exact commands and the availability of a scoring API must be checked at the chosen revision; this note does not assume them.

### When to continue

The adapter keeps a reproducible gain on data held out in advance, and stays within the agreed resource budget and allowed regressions. The numeric thresholds are set before the final evaluation.

If the result differs from the training stack, first check the match of tensors and indices, the LoRA scale, tokenization, how the adapter is applied to the quantized base, and numerical execution. Compare implementations on the same inputs and, where available, the same intermediate results.

## The next question: which experts to train

Domain activity helps to build candidates. The project's experiment already calls for comparison with a strong control: busy non-specialized experts in the same layers.

Proposed conditions:

- Selection by domain routing.
- Selection by activity, without requiring domain specialization.
- Random selection with a matched distribution over layers and a matched budget.
- Where measurements exist, selection by the causal effect of ablation.

Match the number of trained parameters, training tokens, optimizer, tuning budget and evaluation procedure across all conditions. Record the updates actually received and the time as well: different sets of experts may be activated at different rates.

Check stability across seeds and on new data. Causal importance under ablation and usefulness of training are different measured properties, so each needs its own check.

## Link to a bank of specialists

Once several useful adaptations exist, one shared backbone can be stored and a profile chosen per request. The first reference point is a static choice by known domain.

Next stages:

1. Evaluate each profile alone and on mixed requests.
2. Add a simple automatic choice of profile.
3. Check whether finer routing improves quality over the static choice once its overhead is counted.
4. For mixing adapters, evaluate interactions and regressions separately.

Training a domain LoRA on the model's own MoE experts and adding new FFN branches have different interfaces and costs. The first stage keeps the existing architecture and uses a compatible expert adapter.

## Where the other ideas fit

### PlatonicRep

[The library](https://github.com/aimbit-ni/math/tree/main/entries/platonic-representations) formalizes conditions for aligning representations and transferring adapters. It is useful for later work with donor experts from other bases: choosing input and output transforms, coverage of calibration examples, error bounds.

For training experts of the model's own frozen base, the first experiment needs only the model's existing coordinates. Transfer between models is a separate study.

### Latent Space Programming

[The CMU project](https://latent-space-programming.github.io/) shows programmable intervention in a generator's internal states with fixed weights. Here it is a source of ideas for a controller: choose the profile, the strength of the intervention and the allowed operations, then evaluate the result.

### Thought DSL

[ViperLLM's Thought DSL](https://github.com/srose69/ViperLLM/blob/main/docs/dsl.md) is an example of an internal trained tensor controller with bounded queries, carried answers and edits of internal states.

Adding such a controller needs its own training and a separate comparison with a simple router. A fixed profile is enough for the first test of experts that are already trained.

ViperLLM is published under AGPLv3. Its code is not carried into Tundra, which is MIT; discussing the architectural principles and writing an independent implementation must respect the licences that apply.

## Plan, by priority

1. Check the existing expert adapter in Tundra on a specific quantization.
2. Compare domain selection of experts with the busy non-specialized control at an equal budget.
3. Get several domain profiles that are reproducibly useful.
4. Measure the value of automatic selection and of mixing.
5. After that, study donors from other models and a programmable controller.

## Summary

The nearest goal: "selected experts → trained them → loaded them in Tundra → kept the gain on new data". This chain is what turns the experiment into a domain adaptation people can use.

An earlier general sketch of the architecture (programmable specialists in Tundra) is not in this repository. This note narrows it to the motivation and the first checkable step for training existing MoE experts.
