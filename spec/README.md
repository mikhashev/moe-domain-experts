# Proved decision rules, Lean proof graph and Orbit call-graph bridge

- [RuleSpec.lean](RuleSpec.lean) states the pre-registered decision rules of
  `train/PREREG.md` ("Set-up" C0 share reduction and "The reading" statements 1–3),
  proves that Draft 4's two separate tests overlap at `(se = 0, mean d = 0.01)` while
  Draft 5's single verdict gives `better` priority and never overlaps `as good`, proves
  cross-split agreement and C0 layer-count bounds, and prints the answer table. It
  needs only Lean 4 itself (`lean-toolchain`), no Mathlib.
- [rule_table.csv](rule_table.csv) is that generated answer table over 16-group
  vectors (`sym8x8` across `se = 0` and `d = ±0.01` / `±0.02`, plus `radix16` right
  on the exact `2^16` sign-flip thresholds `1092/65536` vs `1093/65536` for `0.05/3`
  and `3276/65536` vs `3277/65536` for `0.05`).
- [Graph.lean](Graph.lean) elaborates `RuleSpec.lean` in Lean's kernel and writes
  [lean_graph.jsonl](lean_graph.jsonl): every constant's kind, the `RuleSpec`
  definitions its proof term actually references (`uses`), and its transitive kernel
  axioms (`axioms`, where `sorry` would appear as `sorryAx`).
- [rules.json](rules.json) links every protocol invariant to its Python function,
  its Lean theorems (where discrete) and its unit test.
- [bridge.sql](bridge.sql) joins Orbit's local DuckDB Python graph (`gl_definition`,
  `gl_edge`) with `rules.json` and `lean_graph.jsonl` in one read-only SQL query,
  checking that every guarded Python function still has callers and every linked Lean
  theorem is proved without `sorryAx`.

`train/tests/test_rule_spec.py` constructs 16-group float64 vectors for every row of
`rule_table.csv`, calls the real `train/rule.py` functions, checks all cross-split
agreement pairs and `train/arms.py` C0 reductions, verifies `lean_graph.jsonl` and
`rules.json`, and — where Lean and Orbit are installed — re-runs `RuleSpec.lean`,
`Graph.lean` and `bridge.sql`.

After changing a rule before freeze: edit `RuleSpec.lean`, regenerate, run the tests.

    lean --run spec/RuleSpec.lean > spec/rule_table.csv
    lean spec/Graph.lean > spec/lean_graph.jsonl
    python -m unittest discover -s train/tests

**Scope of the proofs.** The Lean proofs are about the discrete logic of the rules as
written in `RuleSpec.lean` (verdict ordering, split agreement, integer threshold
comparisons and C0 ceiling bounds). They do not prove Python's floating-point
Student-t quantiles (`t_ppf_pure`), confidence-interval arithmetic or float64 `2^16`
sign-flip sums; that `train/rule.py` and `train/arms.py` follow the specification on
float64 16-group inputs is shown by comparing their outputs against `rule_table.csv`,
not by a proof.
