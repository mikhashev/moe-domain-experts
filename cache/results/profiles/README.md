# Expert-cache profiles for Qwen4-35B-A3B, Balanced v3 pack

STRP v1 files (81,944 bytes), the format of `read_expert_profile` in Strata and Tundra, for `--expert-profile`. Made by `cache/coverage.py test` (see `cache/PREREG.md` and section 7 of the main README); checksums in `cache/results/result_test.json` under `profiles_written`.

| File | Ranked by (on the 48 discovery groups of the open map) |
|---|---|
| `dom_physics.bin`, `dom_astronomy.bin`, `dom_molecular_biology.bin`, `dom_clinical_medicine.bin` | the domain's routing frequency + 0.1 × the general one |
| `gen48.bin` | the general routing frequency over all four domains |
| `gen12.bin` | the same over 12 groups, 3 per domain |

**Only for the Balanced v3 pack** (`Qwen4-35B-A3B-Balanced-v3.strata`, sha256 `ee776ee9d5603d0c61d8242e536235c908ba99a582a9f1a7527a0044216a8044`): the order assumes its expert sizes, and the expert ids of another pack have not been checked against it on the weights (by a reading of the packers' code they are not renumbered; the expert sizes differ). Measured as coverage of prefill routing on English Wikipedia, not as speed. A domain profile covers less than `gen48.bin` on text of other domains; for mixed text use `gen48.bin`.

Licence: CC0 1.0 (public domain dedication).
