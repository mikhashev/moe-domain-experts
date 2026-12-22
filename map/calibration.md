# Calibration of the English core v1 (stage 2 of map/PREREG.md; run 2026-12-22)

Eight windows from four English Wikipedia articles on history, far from the four domains. They never enter discovery, validation or test; a later candidate that overlaps one of them is excluded.

## Texts and windows

Extracted with `extract.py` (cleaner `extract-3`), cut with `windows.py` and the pack's `tokenizer/tokenizer.json` (sha256 `acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e`). Retrieved 2026-12-22.

| Article | page_id | revision | N tokens | window | offset | ids sha256 |
|---|---|---|---|---|---|---|
| Hanseatic League | 14105 | 1392647215 | 10948 | 0 | 2737 | `74829b3dd16668a2` |
| Hanseatic League | 14105 | 1392647215 | 10948 | 1 | 6568 | `03f3a762c237df1d` |
| Magna Carta | 20958 | 1391695984 | 14203 | 0 | 3550 | `0d14615592b738d4` |
| Magna Carta | 20958 | 1391695984 | 14203 | 1 | 8521 | `c33fb89566f7ec2d` |
| Ottoman Empire | 22278 | 1392794486 | 20808 | 0 | 5202 | `07de0b667dc121c3` |
| Ottoman Empire | 22278 | 1392794486 | 20808 | 1 | 12484 | `5fba78bbeeab4a85` |
| Silk Road | 54253 | 1392650112 | 11057 | 0 | 2764 | `7df6617f43d1e226` |
| Silk Road | 54253 | 1392650112 | 11057 | 1 | 6634 | `e2f3a958a0bd7b36` |

## Runs (all on the reference configuration, `run.py`: the release binary and the Balanced v3 pack, see PREREG "Changes after the stage 1 freeze")

1. All 8 windows, one engine start, dump on.
2. The same 8 windows, one engine start per window, dump on.
3. All 8 windows, one start, dump on, `--first-logits --gen 16`.
4. All 8 windows, one start, dump off, `--first-logits --gen 16`.
5. Run 1 again on our build from source of the release tag `7c98495a3` (without any change of ours), for the comparison of setups.

## Acceptance, fixed before the run

- Every request answers DONE, every engine exits 0, every dump passes `dump.parse` with 40 layers and the routed count per window equal to the window length minus one (1,023). If the routed count or the chunking differs, the technical contract is restated before the corpus is chosen.
- Run 1 against run 2: identical expert ids and identical weights at every layer and position. If so, production uses one engine start for all windows in a recorded order; otherwise one start per window.
- Run 3 against run 1: the dump files are byte-identical (the first-window logits and the 16 generated tokens do not change the routing that the map uses).
- Run 3 against run 4: per window, the largest difference of the logits of the request's first window (`STRATA_DUMP_FIRST_LOGITS`), whether their most likely token is the same, and whether the 16 generated tokens are the same. Reported; they do not change the protocol: the dump-on path is primary.
- Run 1 against run 5: reported as the difference between the two setups.
- `record.py` on run 1: per layer and mask, hits sum to 8 × n.
- Seconds: load, per window, shutdown, with and without the dump.

## Not done by calibration

No threshold, mask or selection rule is tuned on these windows. No candidate text is read by the engine.

## Result, 2026-12-22

Reference configuration: the release binary (sha256 in `run.json`), the Balanced v3 pack prepared for the main engine by the app's own `qwen4_main_prepare` (`prepare.py`), the app's engine arguments plus `--deterministic --max-context 4096`, no draft source. Raw output of `calibrate.py`:

```
run 1: ok True, starts 1, load 14.3 s, per window 0.271 s, exit [0]
run 2: ok True, starts 8, load 94.8 s, per window 0.257 s, exit [0, 0, 0, 0, 0, 0, 0, 0]
run 3: ok True, starts 1, load 14.8 s, per window 0.338 s, exit [0]
run 4: ok True, starts 1, load 13.3 s, per window 0.324 s, exit [0]
run 5: ok True, starts 1, load 12.9 s, per window 0.235 s, exit [0]
run 1: dump parses, 40 layers x 1023 positions x 8 windows, weight sums 0.997437..1.002686
run 1 against run 2 (one start for all against one per window): identical ids and weights -> production uses one start for all windows
run 3 against run 1 (dump with --gen 16 and first logits): byte-identical
window 0: with against without the dump: logits max |diff| 0, same argmax True, 16 tokens same True
window 1: with against without the dump: logits max |diff| 0, same argmax True, 16 tokens same True
window 2: with against without the dump: logits max |diff| 0, same argmax True, 16 tokens same True
window 3: with against without the dump: logits max |diff| 0, same argmax True, 16 tokens same True
window 4: with against without the dump: logits max |diff| 0, same argmax True, 16 tokens same True
window 5: with against without the dump: logits max |diff| 0, same argmax True, 16 tokens same True
window 6: with against without the dump: logits max |diff| 0, same argmax True, 16 tokens same True
window 7: with against without the dump: logits max |diff| 0, same argmax True, 16 tokens same True
run 1 against run 5 (release binary against our build of the tag): ids differ, weights differ; share of positions whose set of 8 differs, by layer: max 0.4649, mean 0.2697, min past layer 0 0.0389
run 1 against run 5: layer 0, positions whose set differs 13 of 8184; same set in another order 0.3475 of all positions; experts shared per position, by layer: min mean 7.467
run 1 against run 5, expert frequency (share of positions that route to it) per layer: correlation min 0.99988, largest difference 0.0067, top 20 shared mean 19.88 min 19
record.py on run 1: hits sum to 8 x n in every layer and mask, all 8 windows; n of window 0 per mask (all, no_digit, letter): [767, 693, 600]
```

Acceptance:
- All runs answered DONE, exit 0, dumps complete: **routed count 1,023 per window, one record set per window as expected.**
- **One engine start for all windows gives the same routing as one start per window** (bit for bit): production uses one start for all windows in a recorded order.
- **The dump changes nothing** in this configuration: the logits of the first window and the 16 generated tokens are bit-identical with and without it, and the dump is byte-identical with and without `--gen 16`.
- `record.py`: hits sum to 8 × n in every layer and mask.
- **Release binary against our build of the same tag:** at layer 0 the set of eight differs at 13 of 8,184 positions (0.2 %); deeper layers swap mostly one of the eight experts at 4 % to 46 % of positions (on average 7.5 to 8 of 8 shared); at 35 % of all positions the set is the same and only the order differs. At the level of the map the two agree: per-layer correlation of expert frequencies at least 0.99988, largest frequency difference 0.0067, on average 19.9 of the top 20 experts per layer shared (at least 19). Records of different builds are kept apart, as the protocol already says, and records of different setups are compared by expert id, never by the order of the eight.
- Seconds: engine start about 14 s; about 0.25 to 0.34 s per window; 352 windows in one start about 2 minutes.

Correction, 2026-12-22, after the stage 2 freeze, found by a reviewer: the first wording said "layer 0 routes identically" and gave the frequency figures from a one-off computation (0.9999, 0.0062). `calibrate.py` now computes the layer-0 count, the reordered share and the frequency comparison itself; the output block above and the bullet are its numbers. No run was repeated and no rule changed.
