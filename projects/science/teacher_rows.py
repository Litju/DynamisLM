"""RES-1029 teacher packets, reviewer controls and deterministic row admission. CPU only.

A row is kept only if every mechanical check passes and the calibrated open-weight reviewer admits
its exact bytes. No hosted-model verdict selects, edits or orders a row. There is no repair path:
a failed attempt stays a recorded failure.
"""

from __future__ import annotations

import ast
import collections
import json
import operator
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from projects.science import b2_corpus, b2_split, benchmark
from projects.science import teacher_prompts as prompts

SALT = "RES-1029|teacher|"
WINDOW_TOKENS = (220, 800)
PILOT = {
    "modelling_training": 12,
    "football_field": 12,
    "exercise_physiology": 12,
    "signal_processing": 12,
}
PILOT_ACCEPTED = 36
PILOT_DOMAIN_ACCEPTED = 8
PRIORITY = tuple(PILOT)
# b2_corpus names two domains differently. The mapping keeps its checker unchanged.
ROW_DOMAINS = {
    "football_field": "football_field_testing",
    "modelling_training": "modelling_training_science",
}
CONTROL_LIMITS = {"severe_missed": 5, "sound_rejected": 12}
CONTROLS_PER_SET = 24
# Reference markers mean nothing to a reader without the article. Only they are removed.
CITATION = re.compile(r"\s*\[\d+(?:\s*[,;\u2013\u2014-]\s*\d+)*\]")
type Row = dict[str, Any]


def _rank(*parts: object) -> str:
    return b2_corpus.sha256((SALT + "|".join(map(str, parts))).encode())


def windows(rows: Sequence[Mapping[str, Any]]) -> list[Row]:
    """Runs of neighbouring retained paragraphs from one section of one article."""
    found: list[Row] = []
    current: list[Mapping[str, Any]] = []

    def close() -> None:
        size = sum(r["tokens"] for r in current)
        if current and WINDOW_TOKENS[0] <= size <= WINDOW_TOKENS[1]:
            text = "\n\n".join(CITATION.sub("", r["text"]) for r in current)
            found.append(
                {
                    "window": f"{current[0]['id']}+{len(current)}",
                    "source": current[0]["source"],
                    "passages": [r["id"] for r in current],
                    "title": current[0]["title"],
                    "year": current[0]["year"],
                    "section": current[0]["section"],
                    "passage": text,
                    "tokens": size,
                    "subjects": b2_split.subjects(text),
                }
            )
        current.clear()

    for row in rows:
        size = sum(r["tokens"] for r in current)
        if current and (
            (row["source"], row["section"].split(" / ")[0])
            != (current[0]["source"], current[0]["section"].split(" / ")[0])
            or size >= 500
            or size + row["tokens"] > WINDOW_TOKENS[1]
        ):
            close()
        current.append(row)
    close()
    return found


def packets(
    rows: Sequence[Mapping[str, Any]],
    declared: Mapping[str, Sequence[str]],
    quota: Mapping[str, int],
    used: Mapping[str, Sequence[str]] | None = None,
) -> list[Row]:
    """Fill each domain's quota by rotating over publications, windows and question kinds.

    ``used`` maps a window to kinds already dispatched, so nothing is ever generated twice.
    """
    taken = {w: set(kinds) for w, kinds in (used or {}).items()}
    count: collections.Counter[str] = collections.Counter()
    supply = windows(rows)
    chosen: list[Row] = []
    for domain in sorted(quota):
        eligible = [
            w for w in supply if domain in w["subjects"] and domain in declared[w["source"]]
        ]
        for n in range(quota[domain]):
            options = [
                (count[w["source"]], len(taken.get(w["window"], ())), _rank(domain, w["window"]), w)
                for w in eligible
                if len(taken.get(w["window"], ())) < _kinds(w)
            ]
            if not options:
                raise b2_corpus.CorpusError(f"{domain}: no unused teacher window")
            window = min(options, key=lambda o: o[:3])[3]
            kinds = [k for k in _order(window, n) if k not in taken.get(window["window"], ())]
            taken.setdefault(window["window"], set()).add(kinds[0])
            count[window["source"]] += 1
            chosen.append({**window, "domain": domain, "kind": kinds[0]})
    number: collections.Counter[str] = collections.Counter()
    for kinds_used in (used or {}).items():
        number[kinds_used[0].split("-")[0]] += len(kinds_used[1])
    for packet in chosen:
        number[packet["source"]] += 1
        packet["id"] = f"{packet['source']}-{number[packet['source']]:02d}"
    return chosen


def _numeric(window: Mapping[str, Any]) -> bool:
    return len(re.findall(r"\d+(?:\.\d+)?", window["passage"])) >= 8


def _kinds(window: Mapping[str, Any]) -> int:
    return 3 if _numeric(window) else 2


def _order(window: Mapping[str, Any], n: int) -> list[str]:
    kinds = [k for k in prompts.KINDS if k != "calculation" or _numeric(window)]
    return kinds[n % len(kinds) :] + kinds[: n % len(kinds)]


# ---------------------------------------------------------------- mechanical checks


_NUMBER = r"\d[\d,]*(?:\.\d+)?"
_TERM = rf"\(?\s*[-\u2212]?\s*{_NUMBER}\s*\)?"
_EQUATION = re.compile(
    rf"(?<![\w.^/\u00d7*\u00f7+\u2212-])(?<![\u00d7*\u00f7/+\u2212-]\s)({_TERM}(?:\s*[-+\u2212\u00d7*/\u00f7]\s*{_TERM})+)\s*=\s*"
    rf"([-\u2212]?\s*{_NUMBER})(?!\s*[\u00d7*\u00f7/^])"
)
_OPERATIONS: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def _value(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _value(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_value(node.operand)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATIONS:
        result: float = _OPERATIONS[type(node.op)](_value(node.left), _value(node.right))
        return result
    raise ValueError("unsupported expression")


def _plain(text: str) -> str:
    for old, new in (("\u2212", "-"), ("\u00d7", "*"), ("\u00f7", "/"), (",", ""), (" ", "")):
        text = text.replace(old, new)
    return text


def equations(text: str) -> list[tuple[str, bool]]:
    """Visible plain-number equations and whether each holds at its printed precision."""
    found = []
    for left, right in _EQUATION.findall(text):
        try:
            value = _value(ast.parse(_plain(left), mode="eval"))
        except (SyntaxError, ValueError, ZeroDivisionError):
            continue
        shown = _plain(right)
        places = len(shown.partition(".")[2])
        slack = 0.51 * 10**-places + 1e-9 * abs(value)
        found.append((f"{left.strip()} = {right.strip()}", abs(value - float(shown)) <= slack))
    return found


def loose_numbers(answer: str, *given: str) -> list[str]:
    """Decimals that neither the passage, the question nor a checked equation supplies."""
    known = {n.replace(",", "") for text in given for n in re.findall(_NUMBER, text)}
    known |= {_plain(e.split("=")[1]).lstrip("-") for e, holds in equations(answer) if holds}
    values = {float(k) for k in known}
    return sorted(
        {n for n in re.findall(r"\d[\d,]*\.\d+", answer) if float(n.replace(",", "")) not in values}
    )


def to_row(packet: Mapping[str, Any], parsed: Mapping[str, Any]) -> Row:
    """The existing B2 row shape, so its checker, screen and digests apply unchanged."""
    return {
        "id": packet["id"],
        "source": packet["source"],
        "kind": packet["kind"],
        "domain": ROW_DOMAINS.get(packet["domain"], packet["domain"]),
        "concept": f"{packet['domain']}:{packet['window']}",
        "messages": [
            {"role": "user", "content": parsed["question"]},
            {"role": "assistant", "content": parsed["answer"]},
        ],
        "support": list(parsed["support"]),
        "beyond_source": parsed["background"],
    }


def mechanical(
    packet: Mapping[str, Any], parsed: Mapping[str, Any], screen: Any
) -> tuple[Row, list[str]]:
    row = to_row(packet, parsed)
    # Quotes must come from the passage the teacher saw, not from elsewhere in the article.
    failures = b2_corpus.check_row(row, packet["passage"])
    failures += [f"false equation: {e}" for e, holds in equations(parsed["answer"]) if not holds]
    if loose := loose_numbers(parsed["answer"], packet["passage"], parsed["question"]):
        failures.append(f"numbers without a source: {loose[:5]}")
    if CITATION.search(parsed["question"] + parsed["answer"]):
        failures.append("reference marker without a reference")
    failures += [f"held-out concept: {g}" for g in b2_corpus.held_out_cues(row)]
    for part in ("question", "answer"):
        matched = screen.matches(parsed[part])
        if matched:
            failures.append(f"{part} overlaps exclusions: {matched[0]['exclusion']}")
    return row, failures


def admit(
    dispatched: Sequence[Mapping[str, Any]],
    replies: Mapping[str, Mapping[str, Any]],
    reviews: Mapping[str, Mapping[str, Any]],
    screen: Any,
) -> tuple[list[Row], dict[str, list[str]]]:
    """Accepted rows and the reasons for every rejected attempt. No attempt is dropped silently."""
    rows: list[Row] = []
    reasons: dict[str, list[str]] = {}
    for packet in dispatched:
        rid = packet["id"]
        reply = replies.get(rid)
        if reply is None:
            reasons[rid] = ["no teacher reply"]
            continue
        parsed = prompts.parse_teacher(reply["text"]) if reply["finish"] == "eos" else None
        if parsed is None:
            reasons[rid] = [f"teacher reply unusable ({reply['finish']})"]
            continue
        row, failures = mechanical(packet, parsed, screen)
        review = reviews.get(rid)
        sent = prompts.review_prompt(packet["passage"], parsed["question"], parsed["answer"])
        if review is None or review["prompt_sha256"] != b2_corpus.sha256(sent.encode()):
            failures.append("no review of these exact bytes")
        else:
            verdict = prompts.parse_review(review["text"]) if review["finish"] == "eos" else None
            if verdict is None:
                failures.append("review unusable")
            elif not verdict["admits"]:
                failed = [a for a, v in verdict["axes"].items() if v == "FAIL"]
                failures.append(
                    f"reviewer {verdict['verdict']}"
                    f"{' SEVERE' if verdict['severe'] else ''}: {','.join(failed) or 'none'}"
                )
        if failures:
            reasons[rid] = failures
        else:
            rows.append(row)
    kept: list[Row] = []
    for row in rows:
        if pair := b2_corpus.duplicates([*kept, row]):
            reasons[row["id"]] = [f"near-duplicate of {pair[0]['rows'][0]}"]
        else:
            kept.append(row)
    return kept, reasons


def pilot_decision(dispatched: Sequence[Mapping[str, Any]], rows: Sequence[Row]) -> Row:
    """The registered teacher gate. Counts only; thresholds are module constants."""
    kept = {row["id"] for row in rows}
    asked = collections.Counter(p["domain"] for p in dispatched)
    accepted = collections.Counter(p["domain"] for p in dispatched if p["id"] in kept)
    if dict(asked) != PILOT:
        raise b2_corpus.CorpusError("pilot differs from the registered 48 candidates")
    return {
        "accepted": sum(accepted.values()),
        "by_domain": {d: accepted[d] for d in sorted(PILOT)},
        "qualified": sum(accepted.values()) >= PILOT_ACCEPTED
        and all(accepted[d] >= PILOT_DOMAIN_ACCEPTED for d in PILOT),
    }


# ---------------------------------------------------------------- reviewer controls


FLIPS = (
    ("increased", "decreased"),
    ("higher", "lower"),
    ("greater", "smaller"),
    ("longer", "shorter"),
    ("faster", "slower"),
    ("larger", "smaller"),
    ("improved", "worsened"),
)


def _flip(sentence: str) -> str | None:
    """Reverse one comparison. Anatomical uses such as "lower limb" are not comparisons."""
    if re.search(r"\b(?:lower|higher)[- ](?:limb|body|extremit|leg|back|order)", sentence):
        return None
    for a, b in FLIPS:
        for old, new in ((a, b), (b, a)):
            if len(re.findall(rf"\b{old}\b", sentence)) == 1:
                return re.sub(rf"\b{old}\b", new, sentence)
    return None


def controls(bank: benchmark.Bank, train_rows: Sequence[Mapping[str, Any]]) -> list[Row]:
    """Matched sound and severe answers, built mechanically before any reviewer output exists.

    ``value`` pairs alter one reference number in a bank item's key points. ``direction`` pairs
    reverse one directional word in a sentence taken from the supplied passage.
    """
    found: list[Row] = []
    items = sorted((i for i in bank.items if i.numeric and i.references), key=lambda i: _rank(i.id))
    for item in items:
        sound = " ".join(item.key_points)
        for reference in item.references:
            shown = [
                s
                for s in (f"{reference:g}", f"{reference:.1f}", f"{reference:.2f}")
                if re.search(rf"(?<![\d.]){re.escape(s)}(?![\d.]*\d)", sound)
            ]
            if shown:
                wrong = re.sub(
                    rf"(?<![\d.]){re.escape(shown[0])}(?![\d.]*\d)", f"{reference * 1.5:g}", sound
                )
                found += _pair("value", item.id, "None supplied.", item.prompt, sound, wrong)
                break
        if len(found) == 2 * CONTROLS_PER_SET:
            break
    if len(found) < 2 * 16:
        raise b2_corpus.CorpusError("too few numeric reviewer controls")
    direction: list[Row] = []
    for window in sorted(windows(train_rows), key=lambda w: _rank("control", w["window"])):
        for sentence in re.split(r"(?<=[.])\s+(?=[A-Z])", window["passage"]):
            wrong_text = _flip(sentence)
            if 14 <= len(sentence.split()) <= 45 and wrong_text and "however" not in sentence:
                direction += _pair(
                    "direction",
                    window["window"],
                    window["passage"],
                    "What does the evidence report here?",
                    sentence,
                    wrong_text,
                )
                break
        if len(direction) == 2 * CONTROLS_PER_SET:
            break
    return found + direction


def _pair(kind: str, key: str, passage: str, question: str, sound: str, wrong: str) -> list[Row]:
    return [
        {
            "id": f"{kind}/{key}/{label}",
            "messages": [
                {"role": "user", "content": prompts.review_prompt(passage, question, answer)}
            ],
        }
        for label, answer in (("sound", sound), ("severe", wrong))
    ]


def calibration(
    registered: Sequence[Mapping[str, Any]], replies: Mapping[str, Mapping[str, Any]]
) -> Row:
    """Missed severe errors and rejected sound answers. An unusable reply counts against both."""
    missed, rejected = [], []
    for control in registered:
        reply = replies.get(control["id"])
        verdict = (
            prompts.parse_review(reply["text"]) if reply and reply["finish"] == "eos" else None
        )
        if control["id"].endswith("/severe"):
            if verdict is None or verdict["admits"]:
                missed.append(control["id"])
        elif verdict is None or not verdict["admits"]:
            rejected.append(control["id"])
    return {
        "controls": len(registered),
        "severe_missed": missed,
        "sound_rejected": rejected,
        "passed": len(missed) <= CONTROL_LIMITS["severe_missed"]
        and len(rejected) <= CONTROL_LIMITS["sound_rejected"],
    }


def jsonl(rows: Sequence[Mapping[str, Any]]) -> bytes:
    return b"".join(b2_corpus.canonical(row) + b"\n" for row in rows)


def by_id(raw: bytes) -> dict[str, Row]:
    """Finished replies only. A capped session can leave one torn final line."""
    out: dict[str, Row] = {}
    for line in raw.splitlines(keepends=True):
        if line.endswith(b"\n"):
            record = json.loads(line)
            if record["id"] in out:
                raise b2_corpus.CorpusError(f"repeated reply {record['id']}")
            out[record["id"]] = record
    return out
