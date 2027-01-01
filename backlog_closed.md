# Closed entries

> The archive of `BACKLOG.md`: entries leave the working file for this one with a closure line, per DPC Messenger's
> [backlog format](https://github.com/mikhashev/dpc-messenger/blob/main/docs/BACKLOG_FORMAT.md) §3.

## 2027-01-01 — closed by CC

### TRAINED-EXPERTS-ARE-NOT-MEASURED-THROUGH-TUNDRA-LORA: Tundra's --lora now takes LoRA on the routed experts, but nobody has measured our trained adapter there against the re-encoded model (MEDIUM, closed, 2026-12-31 — team chat 730-743)

**Closed:** S-2027-01-01 · 2027-01-01 · fixed · README section 9: run 2027-01-01 on one RTX PRO 4500 with Tundra `f0bd1e7f3` under a protocol frozen before any LoRA run; scale 0 bit-identical to the served model on all 699 windows, Tundra within 0.006 nats of a PyTorch pass; at the best temperature the LoRA lowers the domain loss by 0.135 nats (p = 0.0039, 8 of 8 groups), is as good as the re-encoded model (−0.001, upper end +0.0005 against a margin of 0.015) and lowers the loss on contrast and adjacent text (upper ends −0.069); recomputed by a second script to 1e-17 · closed by CC

- **Observed.** Tundra `bfecf603e` (2026-12-30) adds LoRA on the routed experts' 3D tensors (`blk.L.ffn_{gate,up,down}_exps`) for Qwen4 and Flash-Next on sm_86. The claim this entry replaced, that `--lora` (`2eec4b9`) refuses them, held for about an hour of that day. The adapter of section 5, written as such a file, loads in Tundra's own loader with alpha equal to its rank (scale 1, as in training) and the trained experts as its only non-zero slices (a check of the file on the CPU, 2026-12-31). The file itself is not published, for the reason of ADR-003.
- **Inferred.** The adapter was trained on the original BF16 experts; Tundra adds it to the 2- to 3-bit experts of the served pack, another base, so the gain of section 5 may hold or shrink. The re-encoding of README section 3 stays the other way in. Tundra applies such a LoRA only to native expert layers without Hadamard folding, asymmetric or nibble formats, so not to the `.strata` Q4S pack of sections 6 and 7 (`engine/src/prefill/prefill.cpp:7960` at Tundra `0922909`); the GSQ-RCO IQ3_XXS pack of sections 1 to 5 qualifies. Tundra's FROST packs are accepted but, by reading the code at v0.3.1, the adapter is applied wrongly there with no error ([Tundra#94](https://github.com/alesha-pro/Tundra/issues/94), not run): not a base for this until that is settled.
- **First step:** the 509 windows through Tundra with the adapter, against the re-encoded model and the untrained one, on one card, with the adapter's kernels checked against a reference pass first.
- **filed:** team · 2026-12-31 (replaces TUNDRA-CANNOT-LOAD-LORA-ON-THE-ROUTED-EXPERTS, filed 2026-12-30)
