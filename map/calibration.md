# Calibration of the English core v1 (stage 2 of map/PREREG.md; DRAFT, not yet run)

Eight windows from four English Wikipedia articles on history, far from the four domains. They never enter discovery, validation or test; a later candidate that overlaps one of them is excluded.

## Texts and windows

Extracted with `extract.py` (cleaner `extract-2`), cut with `windows.py` and the pack's `tokenizer/tokenizer.json` (sha256 `acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e`). Retrieved 2026-12-22.

| Article | page_id | revision | N tokens | window | offset | ids sha256 |
|---|---|---|---|---|---|---|
| Hanseatic League | 14105 | 1392647215 | 10948 | 0 | 2737 | `74829b3dd16668a2` |
| Hanseatic League | 14105 | 1392647215 | 10948 | 1 | 6568 | `03f3a762c237df1d` |
| Magna Carta | 20958 | 1391695984 | 14610 | 0 | 3652 | `219d8ef446a3fed6` |
| Magna Carta | 20958 | 1391695984 | 14610 | 1 | 8766 | `c15955f3893ca904` |
| Ottoman Empire | 22278 | 1392794486 | 20808 | 0 | 5202 | `07de0b667dc121c3` |
| Ottoman Empire | 22278 | 1392794486 | 20808 | 1 | 12484 | `5fba78bbeeab4a85` |
| Silk Road | 54253 | 1392650112 | 11333 | 0 | 2833 | `c82ddba0e53babfd` |
| Silk Road | 54253 | 1392650112 | 11333 | 1 | 6799 | `0e77a51121a14a4b` |

## Runs (all on the reference configuration, `run.py`)

1. All 8 windows, one engine start, dump on.
2. The same 8 windows, one engine start per window, dump on.
3. All 8 windows, one start, dump on, with `--logpos`.
4. All 8 windows, one start, dump off, with `--logpos`.
5. Run 1 again on our build from source of the same release, for the comparison of setups.

## Acceptance, fixed before the run

- Every request answers DONE, every engine exits 0, every dump passes `dump.parse` with 40 layers and the routed count per window equal to the window length minus one (1,023). If the routed count or the chunking differs, the technical contract is restated before the corpus is chosen.
- Run 1 against run 2: identical expert ids and identical weights at every layer and position. If so, production uses one engine start for all windows in a recorded order; otherwise one start per window.
- Run 3 against run 4: the largest log-probability difference and the number of positions whose most likely token changes are reported. They do not change the protocol: the dump-on path is primary.
- Run 1 against run 5: reported as the difference between the two setups.
- `record.py` on run 1: per layer and mask, hits sum to 8 × n.
- Seconds: load, per window, shutdown, with and without the dump.

## Not done by calibration

No threshold, mask or selection rule is tuned on these windows. No candidate text is read by the engine.
