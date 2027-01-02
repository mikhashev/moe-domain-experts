-- Unified DuckDB check across Orbit's Python graph (`gl_definition`, `gl_edge`),
-- `spec/rules.json` and Lean's elaborated proof graph (`spec/lean_graph.jsonl`):
--
--     orbit workspace sql --repo . -F table -f spec/bridge.sql
WITH rules AS (
  SELECT
    rule,
    split_part(engine, ':', 1) AS py_mod,
    split_part(split_part(engine, ':', 2), '.', -1) AS py_fn,
    theorems
  FROM read_json_auto('spec/rules.json')
),
lean AS (
  SELECT name, kind, uses, axioms
  FROM read_json_auto('spec/lean_graph.jsonl')
)
SELECT
  r.rule,
  r.py_mod || ':' || r.py_fn AS python_target,
  COUNT(DISTINCT e.source_id) AS orbit_callers,
  (
    SELECT COUNT(*)
    FROM lean l
    WHERE list_contains(r.theorems, l.name)
      AND l.kind = 'theorem'
      AND len(l.uses) > 0
      AND NOT list_contains(l.axioms, 'sorryAx')
  ) AS verified_theorems,
  len(r.theorems) AS expected_theorems
FROM rules r
JOIN gl_definition d
  ON d.name = r.py_fn
 AND replace(replace(d.file_path, '.py', ''), '/', '.') = r.py_mod
LEFT JOIN gl_edge e
  ON e.target_id = d.id
 AND e.relationship_kind = 'CALLS'
GROUP BY 1, 2, 4, 5, r.theorems
ORDER BY 2, 1;
