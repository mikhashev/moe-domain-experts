import Lean

/-! Extract the kernel-level definition, theorem, dependency and axiom graph of
`spec/RuleSpec.lean` as deterministic JSON Lines:

    lean spec/Graph.lean > spec/lean_graph.jsonl

Uses Lean's elaborated `Environment` directly (not syntax / tree-sitter), so `uses` lists
the `RuleSpec.*` constants each theorem's proof term actually references, and `axioms`
collects all transitive kernel axioms (`sorry` shows up as `sorryAx`). -/

open Lean Elab Command

private def jsonStr (s : String) : String :=
  "\"" ++ (s.replace "\\" "\\\\").replace "\"" "\\\"" ++ "\""

private def jsonArr (xs : List String) : String :=
  "[" ++ ", ".intercalate (xs.map jsonStr) ++ "]"

private def shortRuleName (n : Name) : String :=
  let s := n.toString
  if s.startsWith "RuleSpec." then (s.drop 9).toString else s

private partial def collectAxiomsOf (env : Environment) (start : Name) : List String := Id.run do
  let mut visited : NameSet := {}
  let mut queue : Array Name := #[start]
  let mut axs : Array String := #[]
  while !queue.isEmpty do
    let cur := queue.back!
    queue := queue.pop
    if !visited.contains cur then
      visited := visited.insert cur
      if let some ci := env.find? cur then
        match ci with
        | .axiomInfo _ => axs := axs.push cur.toString
        | _ =>
          for u in ci.getUsedConstantsAsSet do
            if !visited.contains u then
              queue := queue.push u
  return (axs.toList).mergeSort (· < ·)

elab "#emit_rule_graph" : command => do
  let specPath := "spec/RuleSpec.lean"
  let input ← IO.FS.readFile specPath
  let baseEnv ← getEnv
  let (env, msgs) ← liftIO <| Elab.process input baseEnv {} specPath
  if msgs.hasErrors then
    for msg in msgs.toList do
      if msg.severity == .error then
        throwError (← msg.toString)
  let mut rows : Array (String × String) := #[]
  for (n, ci) in env.constants.map₂.toList do
    let full := n.toString
    if full.startsWith "RuleSpec." && !n.isInternal && !n.isImplementationDetail then
      let short := shortRuleName n
      let kind? : Option String := match ci with
        | .thmInfo _ => some "theorem"
        | .defnInfo _ => some "def"
        | .inductInfo _ => some "inductive"
        | .axiomInfo _ => some "axiom"
        | _ => none
      if let some kind := kind? then
        if !short.contains '.' || short == "Verdict.label" then
          let usedNames := ci.getUsedConstantsAsSet.toList.filter fun c =>
            let cs := c.toString
            env.constants.map₂.contains c && cs.startsWith "RuleSpec." && !c.isInternal && c != n
          let usedSorted := (usedNames.map shortRuleName).mergeSort (· < ·)
          let axSorted := collectAxiomsOf env n
          let line :=
            "{\"name\": " ++ jsonStr short ++
            ", \"full_name\": " ++ jsonStr full ++
            ", \"kind\": " ++ jsonStr kind ++
            ", \"uses\": " ++ jsonArr usedSorted ++
            ", \"axioms\": " ++ jsonArr axSorted ++ "}"
          rows := rows.push (short, line)

  let sorted := rows.qsort (fun a b => a.1 < b.1)
  for (_, line) in sorted do
    IO.println line

#emit_rule_graph
