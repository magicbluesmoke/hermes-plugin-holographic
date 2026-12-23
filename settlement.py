"""Write-time settlement of contradicted facts under a governed rule file.

BeliefGraph (arXiv:2612.36217v1 §3) replaces "the model notices a conflict and decides" with a written
contract. The rule file declares, for each governed subject, what a claim about that subject looks
like and which of two same-month, same-entity incompatible claims wins; what may never be retired
(an inferred write settles nothing); and the note that retires the loser. A fact carries its
governed placement in its own tags (`month:YYYY-MM`, `subject:<slug>`, `topic:<slug>`), so detection
is deterministic and no model call is made here.

The file is ${HERMES_HOME:-$HOME/.hermes}/memory-rules.yaml. With no file every function here is a
no-op: removing memory-rules.yaml turns settlement off without touching the database.
"""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path

from .history import NotFound
from .memory_map import _load_yaml
from .text import _split_tags

logger = logging.getLogger(__name__)

RULES_FILENAME = "memory-rules.yaml"
_TAG_KEYS = ("month", "subject", "topic")
_MONTH_RE = re.compile(r"^\d{4}-(?:0[1-9]|1[0-2])$")

# Default value patterns by kind; a subject may override with its own `pattern` (one capture group).
DEFAULT_PATTERNS = {
    "money": r"(?:\$|USD\s?|€|£)\s?(\d[\d,]*(?:\.\d+)?)",
    "percent": r"(\d+(?:\.\d+)?)\s?%",
    "date": r"\b(\d{4}-\d{2}-\d{2})\b",
    "number": r"(?<![\w.-])(-?\d[\d,]*(?:\.\d+)?)\b",
}

_AUDIT_TABLE = (
    "CREATE TABLE IF NOT EXISTS memory_settlements ("
    " settlement_id INTEGER PRIMARY KEY AUTOINCREMENT,"
    " loser_fact_id INTEGER NOT NULL,"
    " winner_fact_id INTEGER NOT NULL,"
    " rule TEXT NOT NULL,"
    " month TEXT,"
    " subject TEXT,"
    " loser_value TEXT,"
    " winner_value TEXT,"
    " winner_quote TEXT,"
    " note TEXT NOT NULL,"
    " settled_at TEXT DEFAULT CURRENT_TIMESTAMP)"
)
_AUDIT_INSERT = (
    "INSERT INTO memory_settlements (loser_fact_id, winner_fact_id, rule, month, subject, loser_value,"
    " winner_value, winner_quote, note) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
)


def default_home() -> Path:
    """${HERMES_HOME:-$HOME/.hermes}."""
    value = os.environ.get("HERMES_HOME", "").strip()
    return Path(value).expanduser() if value else Path.home() / ".hermes"


def rules_path(home=None) -> Path:
    """Where the rule file lives: <home>/memory-rules.yaml (no `home`: $HERMES_HOME or ~/.hermes)."""
    return Path(home if home is not None else default_home()).expanduser() / RULES_FILENAME


def load_rules(home=None) -> dict | None:
    """The parsed rule file, or None when there is none (the off switch).

    Raises ValueError when the file exists but is not a rule file: a broken contract must settle
    nothing, and the caller says so in a warning instead of guessing at it.
    """
    path = rules_path(home)
    if not path.is_file():
        return None
    data = _load_yaml(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a mapping of contract rules")
    subjects = data.get("subjects")
    if not isinstance(subjects, dict) or not subjects:
        raise ValueError(f"{path} declares no subjects")
    contract = data.get("contract") or {}
    if not isinstance(contract, dict):
        raise ValueError(f"{path}: contract must be a mapping")
    return data


def parse_governed_tags(tags: str | None) -> dict:
    """{'month', 'subject', 'topic'} from a stored facts.tags value (keywords are not tags)."""
    out: dict = {}
    head = _split_tags(tags or "")[0]
    for raw in head.split(","):
        key, sep, value = raw.strip().partition(":")
        key, value = key.strip().lower(), value.strip().lower()
        if sep and key in _TAG_KEYS and value:
            out[key] = value
    return out


def _normalise(value: str, kind: str) -> str:
    v = value.strip().casefold()
    if kind in ("money", "number"):
        v = re.sub(r"[,\s]", "", v).lstrip("$€£")
        try:  # 48000 and 48000.0 are the same value
            return f"{float(v):.6f}".rstrip("0").rstrip(".")
        except ValueError:
            return v
    return v


def extract_value(content: str, spec: dict) -> str | None:
    """The value *content* claims for the governed subject *spec*, normalised; None when it claims
    none, or more than one different value (prose naming both sides is left to the agent: keep both)."""
    kind = str(spec.get("kind") or "enum").lower()
    if kind == "enum":
        found = set()
        for canonical, patterns in (spec.get("values") or {}).items():
            for pattern in (patterns if isinstance(patterns, list) else [patterns]):
                if re.search(str(pattern), content, re.IGNORECASE):
                    found.add(str(canonical))
                    break
        return found.pop() if len(found) == 1 else None
    pattern = spec.get("pattern") or DEFAULT_PATTERNS.get(kind)
    if not pattern:
        return None
    found = set()
    for m in re.finditer(str(pattern), content, re.IGNORECASE):
        raw = m.group(1) if m.groups() else m.group(0)
        found.add(_normalise(str(raw), kind))
    return found.pop() if len(found) == 1 else None


def _current_origin(store, fact_id: int) -> str:
    """The origin the current version of *fact_id* was written with ('' when unknown/older)."""
    try:
        src = store.current_sources([fact_id]).get(fact_id) or {}
    except Exception as exc:  # noqa: BLE001 - a store without history settles nothing below
        logger.warning("holographic settlement: could not read origin of #%s (%s)", fact_id, type(exc).__name__)
        return ""
    return str(src.get("origin") or "")


def _note(contract: dict, **fields) -> str:
    template = str(contract.get("note") or "superseded by #{winner} \"{winner_quote}\" (rule {rule}, {month} {subject})")
    try:
        return template.format(**fields)
    except (KeyError, IndexError, ValueError):
        return (f"superseded by #{fields.get('winner')} (rule {fields.get('rule')}, "
                f"{fields.get('month')} {fields.get('subject')})")


def _record_audit(store, entry: dict) -> None:
    """One row in memory_settlements: who retired whom, under which rule, with the winner's words."""
    with store._tx():
        store._write(_AUDIT_TABLE, "")
        store._write(_AUDIT_INSERT, (
            entry["loser_fact_id"], entry["winner_fact_id"], entry["rule"], entry["month"], entry["subject"],
            entry["loser_value"], entry["winner_value"], entry["winner_quote"], entry["note"]))


def settle_write(store, home, fact_id: int) -> list[dict]:
    """Settle the conflict a just-written fact creates, per the rule file (arXiv:2612.36217v1 §3).

    A pair settles only when: the file exists and governs the fact's `subject:` tag; both facts are
    current, carry the same `month:` and `subject:` tags, and are linked to a shared entity; both
    state a value for the subject and the values are incompatible; and the deciding write's origin
    is in `contract.new_origin_in` (an inferred write never retires anything). The older fact is
    ended with `store.end_fact` (history is kept) and the note naming the winner is recorded in
    `memory_settlements`. Returns the settlements ([] when nothing was settled).
    """
    rules = load_rules(home)
    if not rules:
        return []
    contract = rules.get("contract") or {}
    subjects = rules.get("subjects") or {}
    if str(contract.get("winner") or "newest").lower() != "newest":
        return []  # only the newest-wins contract is implemented; anything else keeps both
    rows = store.read("SELECT fact_id, content, tags FROM facts WHERE fact_id = ?", (fact_id,))
    if not rows:
        return []
    winner = rows[0]
    wtags = parse_governed_tags(winner["tags"])
    month, subject = wtags.get("month", ""), wtags.get("subject", "")
    if not _MONTH_RE.match(month) or not subject:
        return []
    spec = subjects.get(subject)
    if not isinstance(spec, dict):
        return []  # not a governed subject: keep both
    wvalue = extract_value(winner["content"], spec)
    if wvalue is None:
        return []
    allowed = tuple(contract.get("new_origin_in") or ("said", "confirmed"))
    origin = _current_origin(store, fact_id)
    if origin not in allowed:
        return []  # an inferred (or unattributed) write never retires a fact: keep both
    own_entities = [r[0] for r in store.read("SELECT entity_id FROM fact_entities WHERE fact_id = ?", (fact_id,))]
    if not own_entities:
        return []  # no shared entity: nothing to bridge on
    marks = ",".join("?" * len(own_entities))
    candidates = store.read(
        f"SELECT DISTINCT f.fact_id, f.content, f.tags FROM facts f JOIN fact_entities fe ON fe.fact_id = f.fact_id "
        f"WHERE fe.entity_id IN ({marks}) AND f.fact_id != ? ORDER BY f.fact_id DESC", [*own_entities, fact_id])
    rule_name = str(contract.get("name") or "memory-rules")
    settled: list[dict] = []
    for cand in candidates:
        if int(cand["fact_id"]) > int(fact_id):  # newest wins: only a fact written before this one is retired
            continue
        ctags = parse_governed_tags(cand["tags"])
        if ctags.get("month") != month or ctags.get("subject") != subject:
            continue
        cvalue = extract_value(cand["content"], spec)
        if cvalue is None or cvalue == wvalue:
            continue  # no value extracted, or the same value said again: keep both
        quote = " ".join(str(winner["content"]).split())
        quote = quote if len(quote) <= 160 else quote[:157] + "..."
        note = _note(contract, rule=rule_name, winner=int(fact_id), loser=int(cand["fact_id"]), winner_quote=quote,
                     month=month, subject=subject)
        try:
            ended = store.end_fact(int(cand["fact_id"]))
        except (ValueError, NotFound) as exc:  # already ended, or another window settled it first
            logger.info("holographic settlement: #%s not retired for #%s (%s)", cand["fact_id"], fact_id, exc)
            continue
        entry = {"loser_fact_id": int(cand["fact_id"]), "winner_fact_id": int(fact_id), "rule": rule_name,
                 "month": month, "subject": subject, "loser_value": cvalue, "winner_value": wvalue,
                 "winner_quote": quote, "note": note, "status": "ended", "valid_to": ended.get("valid_to")}
        _record_audit(store, entry)
        settled.append(entry)
    return settled


def settlements_for(store, fact_id: int) -> list[dict]:
    """The audit rows of the settlements in which *fact_id* won (oldest first); [] when the table is absent."""
    try:
        rows = store.read("SELECT * FROM memory_settlements WHERE winner_fact_id = ? ORDER BY settlement_id",
                          (int(fact_id),))
    except Exception:  # noqa: BLE001 - a store that never settled anything has no table
        return []
    return [dict(r) for r in rows]
