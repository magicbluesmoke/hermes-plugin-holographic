"""The recall-composition log: off unless asked, one JSON line per block, counts and ids only — never fact text.

The plugin's prefetch path calls ``log_block`` on every delivered block, so a bug here can reach a live turn; the
contract is that it never raises, and that switching it off is the default.
"""
import json
import os
import types

from hermes_plugin_holographic import HolographicMemoryProvider, recall_log

HINT_A = "- #7 [0.4] [WIKI HINT - consult when relevant] Wiki page: ai-agents/entities/llama-cpp.md | type: entity"
HINT_B = "- #11 [0.4] [WIKI HINT - consult when relevant] Wiki page: ai-agents/concepts/graph.md | type: concept"
CLAIM = "- #9 [0.7] User prefers bullets"
FACTS = [{"fact_id": 7, "category": "wiki"}, {"fact_id": 9, "category": "user_pref"},
         {"fact_id": 11, "category": "wiki"}]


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


def test_config_key_is_the_switch_and_the_env_overrides_it(monkeypatch, tmp_path):
    """recall_log in config.yaml is the durable switch; the env var is a one-session override."""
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


def test_yaml_booleans_are_understood(monkeypatch, tmp_path):
    """`hermes config set ... on` stores a YAML boolean, not the word."""
    monkeypatch.delenv(recall_log.ENV, raising=False)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert recall_log.log_path(True) == os.path.join(str(tmp_path), "logs", recall_log._DEFAULT_NAME)
    assert recall_log.log_path(False) is None


def test_summarize_counts_hints_namespaces_and_keeps_ids_only():
    record = recall_log.summarize(FACTS, [HINT_A, CLAIM, HINT_B], refresh=True, budget={"kept": 3})

    assert record["facts"] == 3 and record["hints"] == 2 and record["hint_share"] == 0.667
    assert record["namespaces"] == {"ai-agents": 2}
    assert record["refresh"] is True and record["budget"] == {"kept": 3}
    assert record["ids"] == [{"id": 7, "cat": "wiki"}, {"id": 9, "cat": "user_pref"},
                             {"id": 11, "cat": "wiki"}]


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


def test_hint_cap_drops_the_lowest_ranked_pointers_only():
    """A pointer is a page stub and the block holds five lines: past the cap the last-ranked ones go, and a claim
    is never dropped to make room. 0 = off, including when the helper is called directly."""
    facts = [{"fact_id": 1}, {"fact_id": 2}, {"fact_id": 3}]
    lines = [HINT_A, CLAIM, HINT_B]

    capped = HolographicMemoryProvider._capped_hints(types.SimpleNamespace(_max_hints=1), facts, lines)
    assert [f["fact_id"] for f in capped[0]] == [1, 2] and capped[1] == [HINT_A, CLAIM]

    off = HolographicMemoryProvider._capped_hints(types.SimpleNamespace(_max_hints=0), facts, lines)
    assert off == (facts, lines)


def test_only_the_pointer_shape_counts_not_a_fact_quoting_it():
    """The plugin's own tests store facts that quote the marker as ordinary general facts. A substring test would
    count them as pointers and the cap could drop a claim to make room for nothing."""
    quoted = "- #9 [0.6] Example: `[WIKI HINT] Wiki page: gaming/openmw.md` marks a page"
    prose = "- #11 [0.7] Only a line starting with [WIKI HINT before Wiki page: is read as a pointer"
    fenced = "- #12 [0.5] ```\n[WIKI HINT] Wiki page: gaming/morrowind.md\n```"

    assert recall_log.is_hint(HINT_A) and recall_log.is_hint(HINT_B)
    for line in (quoted, prose, fenced, CLAIM):
        assert not recall_log.is_hint(line), line


def test_the_cap_is_wired_into_a_delivered_block(tmp_path):
    """Not only the helper: the block prefetch hands the model is capped, and the log reports the capped share.

    A cap exercised only through the helper can be dead wiring — the call site is one line inside a long branch —
    so this drives the provider end to end on a store whose slots are all page stubs plus one claim."""
    pointers = [
        "[WIKI HINT - consult when relevant] Wiki page: alpha/one.md | type: concept | zebracorn note one",
        "[WIKI HINT - consult when relevant] Wiki page: alpha/two.md | type: concept | zebracorn note two",
        "[WIKI HINT - consult when relevant] Wiki page: beta/three.md | type: entity | zebracorn note three",
    ]
    log = tmp_path / "blocks.jsonl"

    def block(limit: int) -> str:
        provider = HolographicMemoryProvider({
            "db_path": str(tmp_path / f"facts-{limit}.db"), "prefetch_max_hints": limit,
            "prefetch_min_coverage": 0, "prefetch_repeat_turns": 0, "recall_log": str(log),
        })
        provider.initialize(session_id="cap")
        try:
            for text in pointers:
                provider._store.add_fact_status(text, category="wiki", entities=["zebracorn"])
            provider._store.add_fact_status("zebracorn is a test animal", category="general",
                                            entities=["zebracorn"])
            return provider.prefetch("zebracorn", session_id="cap")
        finally:
            provider.shutdown()

    uncapped = block(0)
    capped = block(1)

    assert sum("WIKI HINT" in line for line in uncapped.splitlines()) == 3
    assert sum("WIKI HINT" in line for line in capped.splitlines()) == 1, "the delivered block ignored the cap"
    assert sum(line.startswith("- #") for line in capped.splitlines()) == 2, "a claim was dropped for a pointer"
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert records[-1]["hints"] == 1 and records[-1]["hint_share"] == 0.5
