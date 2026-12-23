# memory-rules.yaml: write-time settlement (prototype)

Basis: BeliefGraph, arXiv:2612.36217v1 §3. Status: prototype, implemented in `settlement.py`, wired into `_add`
after `write_check`. Off unless the file exists: with no `${HERMES_HOME:-$HOME/.hermes}/memory-rules.yaml`
`settlement.load_rules` returns `None` and a write is exactly what it was before (advisory `possible_conflicts`).

## What the file holds

- `contract`: `winner: newest`, `action: end_loser`, `new_origin_in: [said, confirmed]`, `note` (a template with
  `{rule} {winner} {loser} {winner_quote} {month} {subject}`).
- `subjects`: the governed vocabulary. A subject is either a value kind (`money`, `percent`, `date`, `number`, with
  an optional `pattern` whose first group is the value) or an `enum` with a closed map of canonical token ->
  regexes. A claim that states no value, or names two different values, extracts nothing and is left to the agent.

## How a fact opts in

Through its own tags (the same `tags` string `fact_store add` already takes):

- `month:YYYY-MM` — the reporting month the claim is about (required);
- `subject:<slug>` — the governed slot in `subjects` (required);
- `topic:<slug>` — the page the note came from (free; the two facts of a pair usually differ here).

## When a write settles

On `add`, for the new fact `N`: the file exists and governs `N`'s subject; `N`'s origin is in
`new_origin_in` (an inferred or unattributed write retires nothing); `N` states a value; and an older current
fact `O` shares an entity, the same `month:` and the same `subject:` with a different value. Then `N` wins:

- `store.end_fact(O)` — the version is closed as `ended` with `valid_to`; history stays (`fact_store history O`);
- one row in `memory_settlements` (loser, winner, rule, month, subject, both values, the winner's words, the note);
- the tool result carries `settled: [...]`, and the ended fact is removed from `possible_conflicts`.

Nothing else changes: no table of `facts` or `fact_versions` is altered, no other action (`change`, `correct`,
`merge`) reads the file. Removing the file is the off switch and takes effect on the next write.

## Known limits

- Same entity + month + subject is the identity test, so two distinct things that share one entity name and month
  need distinct entity names.
- `number`/`percent` subjects depend on their patterns; a claim worded outside the pattern does not settle.
- Wrongful retirement is not possible from an older write: only a fact with a smaller `fact_id` is retired.
