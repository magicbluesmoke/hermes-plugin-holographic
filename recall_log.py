"""Optional per-turn log of what the recall block actually carried.

Off unless ``recall_log`` in config.yaml says "on" (the profile's logs dir) or
names a path; ``HERMES_HOLO_RECALL_LOG`` stands in for it when the key is unset,
and never overrides a written value. One JSON line per delivered block: how many
facts it held, how many of them were wiki pointers, which namespaces those came
from, and the block's approximate size.

It exists to answer one question with live traffic instead of an eval corpus:
what share of the slots the model actually sees are page stubs? Recall delivers
at most _PREFETCH_FACTS lines, so the answer is about precision, not bloat.

Text is never written: ids, categories and counts only.
"""

from __future__ import annotations

import json
import os
import re
import time

from .entities import _RE_WIKI_PAGE, is_wiki_pointer

ENV = "HERMES_HOLO_RECALL_LOG"
_NAMESPACE = re.compile(r"Wiki page:\s*([^/\s|]+)/")
# A rendered recall line is "- #<id> [<trust>] <fact text>"; the pointer shape itself is matched by entities.py,
# so a fact that quotes or mentions the marker is not counted as a pointer (its text does not start with it).
_LINE_PREFIX = re.compile(r"^\s*-\s*#\d+\s*\[[^\]\n]*\]\s*")
_DEFAULT_NAME = "holographic_recall.jsonl"


def log_path(config: str = "") -> str | None:
    """The file to append to, or None when the log is off.

    ``recall_log`` in config.yaml is the switch ("on" -> the profile's logs dir, or a path;
    off/unset -> nothing). ``HERMES_HOLO_RECALL_LOG`` stands in for it only when the config
    says nothing: an exported variable must not silently override a written setting.
    """
    raw = str(config or "").strip() or (os.environ.get(ENV) or "").strip()
    if not raw or raw.lower() in {"0", "false", "off", "no"}:
        return None
    if raw.lower() in {"1", "true", "on", "yes"}:
        home = os.environ.get("HERMES_HOME") or os.path.expanduser("~/.hermes")
        return os.path.join(home, "logs", _DEFAULT_NAME)
    return os.path.expanduser(raw)


def is_hint(line: str, content: str = "") -> bool:
    """True for a delivered line that is a wiki pointer.

    The fact's *content* is the authority when given: entities.is_wiki_pointer is the plugin's one definition of a
    pointer (code blanked out, path checks the linker also applies), so the log cannot count a line the cap would
    not, or miss one it would. Without content the rendered line is read instead, with its "- #<id> [<trust>] "
    prefix removed.
    """
    if content:
        return is_wiki_pointer(content)
    return bool(_RE_WIKI_PAGE.match(_LINE_PREFIX.sub("", line, count=1)))


def summarize(facts, lines, *, refresh: bool = False, budget: dict | None = None) -> dict:
    """Composition of one delivered block. Facts and lines are positionally paired."""
    hints = 0
    namespaces: dict[str, int] = {}
    for fact, line in zip(facts, lines):
        if not is_hint(line, (fact or {}).get("content") or ""):
            continue
        hints += 1
        match = _NAMESPACE.search(line)
        if match:
            namespaces[match.group(1)] = namespaces.get(match.group(1), 0) + 1
    total = len(lines)
    return {
        "ts": round(time.time(), 3),
        "facts": total,
        "hints": hints,
        "hint_share": round(hints / total, 3) if total else 0.0,
        "tokens_est": sum(len(line) for line in lines) // 4,
        "namespaces": namespaces,
        "refresh": bool(refresh),
        "budget": budget or {},
        "ids": [{"id": f.get("fact_id"), "cat": f.get("category") or ""} for f in facts],
    }


def log_block(facts, lines, *, refresh: bool = False, budget: dict | None = None,
              config: str = "") -> dict | None:
    """Append one line; never raises into the recall path."""
    path = log_path(config)
    if not path or not lines:
        return None
    record = summarize(facts, lines, refresh=refresh, budget=budget)
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:  # noqa: BLE001 - a log never takes a turn down
        return None
    return record
