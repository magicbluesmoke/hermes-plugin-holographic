"""The recall-composition log: off unless asked, one JSON line per block, counts and ids only — never fact text.

The plugin's prefetch path calls ``log_block`` on every delivered block, so a bug here can reach a live turn; the
contract is that it never raises, and that switching it off is the default. The log exists to measure the share of
delivered slots that are wiki pointers on live traffic, so it has to count a pointer exactly when the cap does
(entities.is_wiki_pointer on the fact's content, not a substring of the rendered line).
"""

import json
import os

import pytest

pytest.importorskip("numpy")

from hermes_plugin_holographic import HolographicMemoryProvider, recall_log

POINTER_A = "[WIKI HINT - consult when relevant] Wiki page: ai-agents/entities/llama-cpp.md | type: entity"
POINTER_B = "[WIKI HINT - consult when relevant] Wiki page: ai-agents/concepts/graph.md | type: concept"
HINT_A = "- #7 [0.4] " + POINTER_A
HINT_B = "- #11 [0.4] " + POINTER_B
CLAIM = "- #9 [0.7] User prefers bullets"
FACTS = [{"fact_id": 7, "category": "wiki", "content": POINTER_A},
         {"fact_id": 9, "category": "user_pref", "content": "User prefers bullets"},
         {"fact_id": 11, "category": "wiki", "content": POINTER_B}]


def test_off_by_default_and_by_words(monkeypatch):
    monkeypatch.delenv(recall_log.ENV, raising=False)
    assert recall_log.log_path() is None
    for off in ("0", "false", " OFF ", "no"):
        monkeypatch.setenv(recall_log.ENV, off)
        assert recall_log.log_path() is None


def test_on_means_the_profile_log_dir(monkeypatch, tmp_path):
    monkeypatch.setenv(recall_log.ENV, "1")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert recall_log.log_path() == os.path.join(str(tmp_path), "logs", recall_log._DEFAULT_NAME)
    monkeypatch.setenv(recall_log.ENV, "~/elsewhere/blocks.jsonl")
    assert recall_log.log_path() == os.path.expanduser("~/elsewhere/blocks.jsonl")


def test_config_key_is_the_switch_and_the_env_stands_in_only_when_unset(monkeypatch, tmp_path):
    """recall_log in config.yaml is the durable switch; the env var is a one-session stand-in for an unset key."""
    monkeypatch.delenv(recall_log.ENV, raising=False)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert recall_log.log_path("on") == os.path.join(str(tmp_path), "logs", recall_log._DEFAULT_NAME)
    assert recall_log.log_path(str(tmp_path / "c.jsonl")) == str(tmp_path / "c.jsonl")
    assert recall_log.log_path("off") is None and recall_log.log_path("") is None

    monkeypatch.setenv(recall_log.ENV, "off")
    assert recall_log.log_path("on"), "a written setting must not be overridden by an exported variable"

    monkeypatch.setenv(recall_log.ENV, "1")
    assert recall_log.log_path("") == os.path.join(str(tmp_path), "logs", recall_log._DEFAULT_NAME), \
        "the variable stands in only when the config says nothing"


def test_summarize_counts_hints_namespaces_and_keeps_ids_only():
    record = recall_log.summarize(FACTS, [HINT_A, CLAIM, HINT_B], refresh=True, budget={"kept": 3})

    assert record["facts"] == 3 and record["hints"] == 2 and record["hint_share"] == 0.667
    assert record["namespaces"] == {"ai-agents": 2}
    assert record["refresh"] is True and record["budget"] == {"kept": 3}
    assert record["ids"] == [{"id": 7, "cat": "wiki"}, {"id": 9, "cat": "user_pref"},
                             {"id": 11, "cat": "wiki"}]


def test_a_fact_quoting_the_marker_is_not_counted():
    """The log counts what the cap counts: a fact that shows the format is a claim, and so is a backticked path."""
    quoted_text = "Example: `[WIKI HINT] Wiki page: gaming/openmw.md` marks a page"
    backticked_text = "[WIKI HINT - consult when relevant] Wiki page: `ai-agents/llama-cpp.md` | type: entity"
    quoted = "- #9 [0.6] " + quoted_text
    backticked = "- #12 [0.5] " + backticked_text
    facts = [{"fact_id": 9, "category": "general", "content": quoted_text},
             {"fact_id": 12, "category": "wiki", "content": backticked_text}]

    record = recall_log.summarize(facts, [quoted, backticked])

    assert record["hints"] == 0 and record["hint_share"] == 0.0
    assert recall_log.is_hint(HINT_A, FACTS[0]["content"])


def test_log_block_writes_one_line_and_no_fact_text(monkeypatch, tmp_path):
    path = tmp_path / "blocks.jsonl"
    monkeypatch.setenv(recall_log.ENV, str(path))

    assert recall_log.log_block(FACTS, [HINT_A, CLAIM, HINT_B]) is not None
    assert recall_log.log_block([], []) is None  # a quiet turn writes nothing

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["hints"] == 2
    assert "Wiki page" not in lines[0] and "bullets" not in lines[0]


def test_a_broken_path_never_raises(monkeypatch, tmp_path):
    blocker = tmp_path / "file_not_dir"
    blocker.write_text("")
    monkeypatch.setenv(recall_log.ENV, str(blocker / "blocks.jsonl"))

    assert recall_log.log_block(FACTS, [CLAIM]) is None


def _block(tmp_path, cap: int, log) -> str:
    provider = HolographicMemoryProvider({
        "db_path": str(tmp_path / f"facts-{cap}.db"), "prefetch_max_hints": cap,
        "prefetch_min_coverage": 0, "prefetch_repeat_turns": 0, "recall_log": str(log),
    })
    provider.initialize(session_id="logcap")
    try:
        for text in ("[WIKI HINT - consult when relevant] Wiki page: alpha/one.md | type: concept | zebracorn note one",
                     "[WIKI HINT - consult when relevant] Wiki page: alpha/two.md | type: concept | zebracorn note two",
                     "[WIKI HINT - consult when relevant] Wiki page: beta/three.md | type: entity | zebracorn note three"):
            provider._store.add_fact_status(text, category="wiki", trust=0.9)
        provider._store.add_fact_status("zebracorn is a test animal", category="general", trust=0.3)
        return provider.prefetch("zebracorn", session_id="logcap")
    finally:
        provider.shutdown()


def test_the_delivered_block_is_measured_with_the_cap_in_force(tmp_path):
    """Not only the helper: the block prefetch hands the model is what gets written, so the logged share is the real one.

    Exercised through the call site inside the long prefetch branch: a log wired nowhere reads as "no pointers seen".
    """
    log = tmp_path / "blocks.jsonl"

    uncapped, capped = _block(tmp_path, 0, log), _block(tmp_path, 1, log)

    assert sum("Wiki page:" in line for line in uncapped.splitlines()) == 3
    assert sum("Wiki page:" in line for line in capped.splitlines()) == 1
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [r["hints"] for r in records] == [3, 1]
    assert [r["hint_share"] for r in records] == [0.75, 0.5]
    assert sum(records[-1]["namespaces"].values()) == 1 and set(records[-1]["namespaces"]) <= {"alpha", "beta"}
