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
