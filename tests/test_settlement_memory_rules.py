"""Write-time conflict settlement under ${HERMES_HOME}/memory-rules.yaml (arXiv:2612.36217v1 §3).

Without the rule file a contradicting write is advisory only (`possible_conflicts` + hint), exactly as before.
With it, a same-entity / same-month / same-subject write whose value differs ends the older fact at write time
(history kept) with a note quoting the winner; an inferred write never retires anything.
"""
import json
import os
from pathlib import Path

import pytest

from hermes_plugin_holographic import HolographicMemoryProvider

RULES_YAML = r"""version: 1
contract:
  name: test-newest-wins
  winner: newest
  action: end_loser
  new_origin_in: [said, confirmed]
  note: "retired by '{rule}': superseded by #{winner} \"{winner_quote}\" ({month} {subject})"
subjects:
  hosting-spend:
    kind: money
  launch-status:
    kind: enum
    values:
      on-track: ['\bon[ -]track\b', '\bon schedule\b']
      off-track: ['\bblocked\b', '\bslipped\b']
"""


def _home() -> Path:
    return Path(os.environ["HERMES_HOME"])


@pytest.fixture
def provider(tmp_path):
    def make(name="facts.db", rules=None):
        if rules is not None:
            (_home() / "memory-rules.yaml").write_text(rules, encoding="utf-8")
        p = HolographicMemoryProvider({"db_path": str(tmp_path / name)})
        p.initialize(session_id="s", platform="cli")
        return p

    return make


def _add(p, content, *, month="2026-11", subject="hosting-spend", origin="said", entities=("Acme Corp",),
         category="project"):
    args = {"action": "add", "content": content, "category": category,
            "tags": f"month:{month},subject:{subject}", "entities": list(entities)}
    if origin is not None:
        args["origin"] = origin
    return json.loads(p.handle_tool_call("fact_store", args))


def _current(p):
    return {int(r["fact_id"]) for r in p._store.read("SELECT fact_id FROM facts")}


def _settlement_rows(p):
    if not p._store.read("SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_settlements'"):
        return []  # nothing ever settled in this store
    return [dict(r) for r in p._store.read("SELECT * FROM memory_settlements ORDER BY settlement_id")]


def _versions(p, fact_id):
    return [dict(r) for r in p._store.read(
        "SELECT status, valid_to, src_origin, content FROM fact_versions WHERE fact_id = ? ORDER BY rowid", (fact_id,))]


def test_without_rule_file_a_contradiction_stays_advisory(provider, tmp_path):
    p = provider(rules=None)
    try:
        old = _add(p, "Acme Corp's 2026-11 hosting spend is $48,000.")
        new = _add(p, "Acme Corp's 2026-11 hosting spend is $61,500.")
        assert old["status"] == "added" and new["status"] == "added"
        assert "settled" not in new
        assert old["fact_id"] in _current(p) and new["fact_id"] in _current(p)
        assert not _settlement_rows(p)
        assert (_home() / "memory-rules.yaml").exists() is False
    finally:
        p.shutdown()


def test_rule_file_ends_older_fact_with_winner_note_and_keeps_history(provider):
    p = provider(rules=RULES_YAML)
    try:
        old = _add(p, "Acme Corp's 2026-11 hosting spend is $48,000.")
        new = _add(p, "Acme Corp's 2026-11 hosting spend is $61,500 after the rebate cleared.")
        assert old["status"] == "added" and new["status"] == "added"
        settled = new["settled"]
        assert len(settled) == 1
        entry = settled[0]
        assert entry["loser_fact_id"] == old["fact_id"] and entry["winner_fact_id"] == new["fact_id"]
        assert entry["status"] == "ended"
        assert f"#{new['fact_id']}" in entry["note"] and "61,500" in entry["note"]
        assert "hosting-spend" in entry["note"] and "2026-11" in entry["note"]
        now = _current(p)
        assert old["fact_id"] not in now and new["fact_id"] in now
        # the settled loser is no longer offered back to the agent as an open conflict
        assert old["fact_id"] not in [c.get("fact_id") for c in new.get("possible_conflicts", [])]
        # history kept: the old claim is closed as ended and its words remain
        vers = _versions(p, old["fact_id"])
        assert [v["status"] for v in vers] == ["ended"]
        assert "$48,000" in vers[0]["content"] and vers[0]["src_origin"] == "said"
        rows = _settlement_rows(p)
        assert len(rows) == 1 and rows[0]["loser_fact_id"] == old["fact_id"] and rows[0]["note"] == entry["note"]
    finally:
        p.shutdown()


def test_newest_wins_means_a_later_reassertion_retires_the_current_claim(provider):
    p = provider(rules=RULES_YAML)
    try:
        first = _add(p, "Acme Corp's 2026-11 hosting spend is $48,000.")
        second = _add(p, "Acme Corp's 2026-11 hosting spend is $61,500.")
        third = _add(p, "Acme Corp's 2026-11 hosting spend is $48,000 again after the credit.")
        assert second["settled"][0]["loser_fact_id"] == first["fact_id"]
        assert third["settled"][0]["loser_fact_id"] == second["fact_id"]
        now = _current(p)
        assert second["fact_id"] not in now and third["fact_id"] in now
    finally:
        p.shutdown()


def test_inferred_write_never_retires_a_fact(provider):
    p = provider(rules=RULES_YAML)
    try:
        old = _add(p, "Acme Corp's 2026-11 launch is on track.", subject="launch-status")
        new = _add(p, "Acme Corp's 2026-11 launch is blocked after the load test.", subject="launch-status",
                   origin="inferred")
        assert "settled" not in new
        now = _current(p)
        assert old["fact_id"] in now and new["fact_id"] in now
        assert not _settlement_rows(p)
    finally:
        p.shutdown()


def test_write_without_origin_never_retires_a_fact(provider):
    p = provider(rules=RULES_YAML)
    try:
        old = _add(p, "Acme Corp's 2026-11 hosting spend is $48,000.")
        new = _add(p, "Acme Corp's 2026-11 hosting spend is $61,500.", origin=None)
        assert "settled" not in new
        assert old["fact_id"] in _current(p) and new["fact_id"] in _current(p)
    finally:
        p.shutdown()


def test_different_month_or_subject_or_same_value_keeps_both(provider):
    p = provider(rules=RULES_YAML)
    try:
        # different reporting month: 2026-10 on-track, 2026-11 blocked
        a = _add(p, "Acme Corp's 2026-10 launch is on track.", month="2026-10", subject="launch-status")
        b = _add(p, "Acme Corp's 2026-11 launch is blocked after the soak test.", month="2026-11",
                 subject="launch-status")
        assert "settled" not in b and {a["fact_id"], b["fact_id"]} <= _current(p)
        # same entity and month, another governed subject (launch-status vs hosting-spend)
        c = _add(p, "BetaSite's 2026-11 launch is on track.", subject="launch-status", entities=("BetaSite",))
        d = _add(p, "BetaSite's 2026-11 hosting spend is $2,400.", subject="hosting-spend", entities=("BetaSite",))
        assert "settled" not in d and {c["fact_id"], d["fact_id"]} <= _current(p)
        # same value in other words: nothing is contradicted
        e = _add(p, "BetaSite's 2026-11 launch is on schedule.", subject="launch-status", entities=("BetaSite",))
        assert "settled" not in e and c["fact_id"] in _current(p) and e["fact_id"] in _current(p)
        assert not _settlement_rows(p)
    finally:
        p.shutdown()


def test_unrelated_entity_not_settled_by_shared_subject_and_month(provider):
    p = provider(rules=RULES_YAML)
    try:
        a = _add(p, "BetaSite's 2026-11 hosting spend is $2,400.", entities=("BetaSite",))
        b = _add(p, "Lakeview Dental's 2026-11 hosting spend is $3,150.", entities=("Lakeview Dental",))
        assert a["fact_id"] in _current(p) and b["fact_id"] in _current(p)
        assert "settled" not in b and not _settlement_rows(p)
    finally:
        p.shutdown()


def test_broken_rule_file_settles_nothing_and_the_add_still_answers(provider):
    p = provider(rules="- not\n- a mapping\n")
    try:
        old = _add(p, "Acme Corp's 2026-11 hosting spend is $48,000.")
        new = _add(p, "Acme Corp's 2026-11 hosting spend is $61,500.")
        assert new["status"] == "added" and "settled" not in new
        assert old["fact_id"] in _current(p) and new["fact_id"] in _current(p)
        assert not _settlement_rows(p)
    finally:
        p.shutdown()


def test_removing_the_rule_file_turns_settlement_off_without_a_restart(provider):
    p = provider(rules=RULES_YAML)
    try:
        old = _add(p, "Acme Corp's 2026-11 hosting spend is $48,000.")
        new = _add(p, "Acme Corp's 2026-11 hosting spend is $61,500.")
        assert new["settled"][0]["loser_fact_id"] == old["fact_id"]
        (_home() / "memory-rules.yaml").unlink()
        later_old = _add(p, "BetaSite's 2026-11 hosting spend is $2,400.", entities=("BetaSite",))
        later_new = _add(p, "BetaSite's 2026-11 hosting spend is $3,150.", entities=("BetaSite",))
        assert "settled" not in later_new
        assert later_old["fact_id"] in _current(p) and later_new["fact_id"] in _current(p)
    finally:
        p.shutdown()
