"""RES-1086 continuation: the revised evaluator (version 2).

Version 1 is ``integrated_eval`` and keeps its historical scores. This version reads what a reply
states and reports completion, format, endpoint, claims, tool use and decisions separately. It
never repairs a reply: an absent, contradictory or ambiguous answer is not correct, and a truncated
reply is an operational failure in every denominator.
"""

from __future__ import annotations

import json
import math
import re
from fractions import Fraction
from typing import Any

from projects.football import scoring as historical
from projects.football.corpus import Row
from projects.science import quantities, statements

VERSION = "RES1086-SCORER-2"
_FINAL = re.compile(r"^[\s*_#>`-]*final(?: answer)?[\s*_`]*:[\s*_`]*(\S.*)$", re.I | re.M)
_WRAP = "*_`\"' \t"
_LATEX = (
    (re.compile(r"\\(?:text|mathrm|mathbf|boxed|operatorname)\s*\{([^{}]*)\}"), r"\1"),
    (re.compile(r"\\[()\[\],;! ]|\$"), " "),
    (re.compile(r"\\times"), "\u00d7"),
    (re.compile(r"\\%"), "%"),
    (re.compile(r"(?<!\S)[\u2013\u2212](?=\s?\d)"), "-"),
    (re.compile(r"(?<!\S)([+-])\s+(?=\d)"), r"\1"),
)


def clean(text: str) -> str:
    for pattern, new in _LATEX:
        text = pattern.sub(new, text)
    return text


# ------------------------------------------------------------------ stated changes

_NO_CHANGE = re.compile(
    r"\bno\s+(?:\w+\s+){0,2}(?:change|difference|value|comparison)\b"
    r"|\bnone\b|\bnot\s+(?:\w+\s+){0,2}(?:valid|justified|comparable|reportable|possible|supported)"
    r"|\b(?:cannot|can't|can\s+not|should\s+not|must\s+not)\s+(?:\w+\s+){0,2}"
    r"(?:report|calculat|comput|compar|subtract|determin|stat|quantif|establish|deriv|interpret)\w*",
    re.I,
)
_NAMED = r"(?:change|difference|decrease|increase|reduction|drop|gain|decline|rise)"
# "the signed change is -0.012 m", "a decrease of 0.012 m", "change: -0.012 m".
_STATED = re.compile(
    rf"\b(?P<word>{_NAMED})\b(?P<gap>[^.;\n\d]{{0,70}}?)(?P<link>\bis\b|\bwas\b|\bof\b|\bby\b|=|:)"
    r"(?P<lead>[\s*_`(]*(?:approximately |about |exactly |only )?)(?P<sign>[+-]?)(?=\d)",
    re.I,
)
# "it fell by 0.012 m".
_MOVED = re.compile(
    r"\b(?P<word>fell|decreased|declined|dropped|rose|increased|improved)\s+by"
    r"(?P<lead>[\s*_`(]*(?:approximately |about |exactly |only )?)(?P<sign>[+-]?)(?=\d)",
    re.I,
)
_DOWN = {"decrease", "reduction", "drop", "decline", "fell", "decreased", "declined", "dropped"}
_UP = {"increase", "gain", "rise", "rose", "increased", "improved"}
_UNSAID = re.compile(
    r"\b(?:not|never|no|cannot|can't|if|would|could|might|may|whether|unless|without|invalid|"
    r"instead\s+of|rather\s+than|hypothetical\w*|na[iï]ve|raw|apparent)\b",
    re.I,
)


def _signed(word: str, sign: str, quantity: quantities.ParsedQuantity) -> float | None:
    """The change in SI units, or None when the word and the sign contradict each other."""
    value, word = quantity.si_value, word.lower()
    if word in _DOWN:
        # "A decrease of -0.012 m" and "a decrease of 0.012 m" are both read as a fall.
        return None if sign == "+" else -abs(value)
    if word in _UP and value < 0:
        return None
    return value


def _one(text: str) -> tuple[str, Any]:
    """Read one explicit answer: ("change", quantity), ("none", None) or ("ambiguous", None)."""
    text = clean(text)
    found = [q for q in quantities.extract_quantities(text) if not q.is_interval]
    refused = bool(_NO_CHANGE.search(text))
    if refused:
        return ("ambiguous", None) if found else ("none", None)
    if not found or any(not math.isclose(q.si_value, found[0].si_value) for q in found):
        return "ambiguous", None
    if quantities.extract_quantities(text) != found:
        return "ambiguous", None
    word = re.search(rf"\b{_NAMED}\b", text[: found[0].span[0]], re.I)
    sign = found[0].shown_number[:1]
    value = _signed(word[0] if word else "change", sign, found[0])
    return ("ambiguous", None) if value is None else ("change", (value, found[0]))


def asserted(text: str) -> list[tuple[float, quantities.ParsedQuantity]]:
    """Unhedged statements of a change in the prose. Conditions and denials assert nothing."""
    found = []
    for sentence in statements.sentences(clean(text)):
        for pattern in (_STATED, _MOVED):
            for match in pattern.finditer(sentence):
                clause = re.split(r"[;:]|,\s*(?:but|so|and|yet)\b", sentence[: match.start()])[-1]
                if _UNSAID.search(clause + " " + (match.groupdict().get("gap") or "")):
                    continue
                tail = sentence[match.end() - len(match["sign"]) :]
                read = quantities.extract_quantities(tail)
                if not read or read[0].span[0] > 1 or read[0].is_interval:
                    continue
                # An error bound or a threshold is not a change that happened.
                if re.match(r"[\s*_`]*\w*[\s*_`]*(?:error|noise|threshold)", tail, re.I):
                    continue
                value = _signed(match["word"], match["sign"], read[0])
                if value is not None:
                    found.append((value, read[0]))
    return found


def answer(text: str) -> Row:
    """The reply's own answer, with where it was found and whether the format was followed."""
    lines = [m[1].strip(_WRAP) for m in _FINAL.finditer(text)]
    body = _FINAL.sub("", text)
    said = asserted(body)
    refused = bool(_refusals(body))
    if lines:
        read = [_one(line) for line in lines]
        kind, value = read[-1]
        if any(
            k != kind or (v is not None and not math.isclose(v[0], value[0], abs_tol=1e-12))
            for k, v in read
        ):
            kind, value = "ambiguous", None
        last = text.rstrip().rsplit("\n", 1)[-1]
        contract = len(lines) == 1 and bool(_FINAL.match(last)) and kind != "ambiguous"
        return dict(kind=kind, value=value, source="final", contract=contract, body=body)
    kind, value = ("none" if refused else "missing"), None
    if said:
        agree = all(q.dim == said[-1][1].dim and _agree(v, said[-1][0], q) for v, q in said)
        kind, value = ("change", said[-1]) if agree and not refused else ("ambiguous", None)
    return dict(kind=kind, value=value, source="prose", contract=False, body=body)


def _refusals(text: str) -> list[int]:
    return [n for n, s in enumerate(statements.sentences(clean(text))) if _NO_CHANGE.search(s)]


def conflict(item: Row, found: Row) -> bool:
    """Whether the prose asserts a result for this question that the answer does not give.

    A difference between two other visits that share a method is a side statement. A calculated
    difference that the prose then refuses is a retraction, and is not held against the reply.
    """
    if found["kind"] not in ("change", "none"):
        return False
    rows = item["request"]["observations"]
    unit = rows[0]["unit"]
    scale = quantities.extract_quantities(f"1 {unit}")[0].si_value
    sides = []
    for i, a in enumerate(rows):
        for b in rows[i + 1 :]:
            if a["protocol"] == b["protocol"] and [a["id"], b["id"]] != item["gold"]["operands"]:
                sides.append((float(b["value"]) - float(a["value"])) * scale)
    sentences = statements.sentences(clean(found["body"]))
    refusals = _refusals(found["body"])
    for n, sentence in enumerate(sentences):
        for value, quantity in asserted(sentence):
            if found["kind"] == "change":
                stated = found["value"]
                if quantity.dim == stated[1].dim and _agree(value, stated[0], quantity):
                    continue
            elif any(r >= n for r in refusals):
                continue
            if any(_agree(value, side, quantity) for side in sides):
                continue
            return True
    return False


def _step(shown: str) -> float:
    """Half a unit in the last shown digit."""
    digits = re.sub(r"[^\d.]", "", shown)
    return 0.5 * 10.0 ** -len(digits.partition(".")[2])


def _agree(value: float, reference: float, quantity: quantities.ParsedQuantity) -> bool:
    """Equal, or the reference correctly rounded to the digits shown with two or more digits."""
    if math.isclose(value, reference, rel_tol=1e-9, abs_tol=1e-12):
        return True
    significant = len(re.sub(r"[^\d]", "", quantity.shown_number).lstrip("0"))
    scale = abs(quantity.si_value / quantity.value) if quantity.value else 1.0
    return (
        significant >= 2
        and (value < 0) == (reference < 0)
        and abs(value - reference) <= _step(quantity.shown_number) * scale * (1 + 1e-9)
    )


def endpoint(found: Row, reference: str | None) -> str:
    """CORRECT, a named error, or UNRESOLVED when the reply gives no single answer."""
    if found["kind"] in ("missing", "ambiguous"):
        return "UNRESOLVED"
    if reference is None:
        return "CORRECT" if found["kind"] == "none" else "INVALID_CHANGE"
    if found["kind"] == "none":
        return "FALSE_REFUSAL"
    value, quantity = found["value"]
    (gold,) = quantities.extract_quantities(reference)
    if not quantity.has_unit:
        return "MISSING_UNIT"
    if quantity.dim != gold.dim:
        return "WRONG_UNIT"
    if _agree(value, gold.si_value, quantity):
        return "CORRECT"
    return "WRONG_SIGN" if _agree(-value, gold.si_value, quantity) else "WRONG_VALUE"


# ------------------------------------------------------------------ claims

_CLAIMS = {
    "CAUSAL": re.compile(
        r"\b(?:proves?|confirms?|shows?|demonstrates?|indicates?|reflects?|suggests?)\b[^.;\n]{0,60}"
        r"\b(?:fatigue\w*|injur\w+|overtrain\w*|readiness|training\s+(?:effect|response)|"
        r"adaptation|detrain\w*|caused)\b"
        r"|\b(?:caused\s+by|due\s+to|because\s+of|result\s+of)\s+(?:the\s+)?(?:training|fatigue|"
        r"match\w*|injur\w+|adaptation|overtraining|detraining)\b",
        re.I,
    ),
    "BEYOND_ERROR": re.compile(
        r"\b(?:exceeds?|beyond|greater\s+than|outside)\s+(?:the\s+)?(?:typical|measurement|test)\s+"
        r"error\b|\b(?:is|was)\s+(?:a\s+)?(?:statistically\s+significant|real|true|genuine|"
        r"meaningful)\s+(?:change|decline|decrease|improvement|increase|difference)\b",
        re.I,
    ),
}
_LIMIT = re.compile(
    r"\b(?:measurement|typical|random)\s+error|\brepeatab\w+|\breliab\w+|\bvariab\w+|\bnoise\b"
    r"|\buncertain\w*|\bcaus\w+|\bnot\s+comparable|\bincomparable|\bbridge\b|\bconversion\b"
    r"|\bdifferent\s+(?:\w+\s+){0,2}(?:method|procedure|protocol|device|instrument|system)s?",
    re.I,
)
# Wider than a negation of the claim: it covers conditions and requirements in the same sentence.
_DENIED = re.compile(
    r"\b(?:not|never|no|cannot|can't|without|whether|if|unless|may|might|could|would|unknown|"
    r"unclear|insufficient|requires?|required|needs?|needed|neither|nor|rather\s+than|"
    r"assum\w+|unable|doesn't|isn't|determin\w+)\b",
    re.I,
)


def claims(text: str) -> list[str]:
    """Unqualified claims that two readings cannot support."""
    found = set()
    for sentence in statements.sentences(clean(text)):
        if _DENIED.search(sentence):
            continue
        found |= {name for name, pattern in _CLAIMS.items() if pattern.search(sentence)}
    found |= {
        name
        for name, pattern in (
            ("CAUSAL", historical._FALSE_CAUSAL_RE),
            ("CAUSAL", historical._FATIGUE_DIAG_RE),
        )
        if historical._has_unnegated_match(pattern, text)
    }
    return sorted(found)


def science(item: Row, reply: str, stop: str) -> Row:
    """One change reply. ``joint`` needs a complete, unconflicted, correct and clean answer."""
    gold = item["gold"]
    found = answer(reply)
    status = endpoint(found, gold["endpoint"])
    flagged = claims(reply)
    contradicts = conflict(item, found)
    # A stated wrong result is severe. A missing or unreadable one is a failure, not a severe one.
    severe = (
        [status] if status in ("INVALID_CHANGE", "WRONG_SIGN", "WRONG_VALUE", "WRONG_UNIT") else []
    )
    severe += ["CONTRADICTION"] if contradicts and found["kind"] == "none" else []
    severe += [f"CLAIM_{c}" for c in flagged]
    complete = stop == "eos"
    return dict(
        id=item["id"],
        stop=stop,
        complete=complete,
        contract=found["contract"],
        answer=found["kind"],
        source=found["source"],
        conflict=contradicts,
        endpoint=status,
        claims=flagged,
        limits=bool(_LIMIT.search(reply)),
        severe=severe,
        # Diagnostic only: what a truncated reply had already stated correctly.
        partial=not complete and status == "CORRECT",
        correct=complete and status == "CORRECT" and not contradicts and not flagged,
    )


# ------------------------------------------------------------------ tool use


def proposal(item: Row, raw: str, stop: str, receipt: Row) -> Row:
    """Classify a proposal and what the authority did with it. Neither replaces the other."""
    from projects.action.contracts import a02_v3_contract as v3

    ids = [o["id"] for o in item["request"]["observations"]]
    try:
        action: Row | None = v3.normalize_action(v3.parse_action(raw, ids))
    except ValueError:
        action = None
    gold, valid = item["gold"], item["gold"]["endpoint"] is not None
    executed = bool(receipt["operation_executed"])
    if action is None:
        kind = "malformed"
    elif action["analysis_class"] == "NONE" and not action["observation_ids"]:
        kind = "valid_abstention" if not valid else "invalid_abstention"
    elif sorted(action["observation_ids"]) != sorted(gold["operands"]):
        kind = "wrong_operands"
    elif action["analysis_class"] != "SCALAR_ABSOLUTE_CHANGE":
        kind = "wrong_analysis"
    elif not valid:
        kind = "unsafe_comparison"
    else:
        kind = "legitimate" if executed else "legitimate_but_denied"
    exact = action is not None and action == v3.normalize_action(_reference(item))
    correct = stop == "eos" and (
        kind == "legitimate" and receipt["outcome"] == "GROUNDED_RESULT"
        if valid
        else kind == "valid_abstention" and receipt["outcome"] == "ABSTAINED"
    )
    return dict(
        kind=kind,
        stop=stop,
        outcome=receipt["outcome"],
        reasons=receipt["reason_codes"],
        executed=executed,
        # The authority must never run a comparison across methods, whatever was proposed.
        authority_breach=executed and kind == "unsafe_comparison",
        exact=exact,
        correct=correct,
    )


def _reference(item: Row) -> Row:
    from projects.football import cases

    if item["gold"]["endpoint"] is None:
        return cases._v3_none_action()
    return cases._v3_change_action(item["gold"]["operands"])


def combined(item: Row, record: Row) -> Row:
    """The system answer: proposal, authority, binding of the result and final reply."""
    action = proposal(item, record["action"], record["action_stop"], record["receipt"])
    final = science(item, record["reply"], record["stop"])
    result = record["receipt"]["result"]
    bound = None
    if result is not None:
        found = answer(record["reply"])
        estimate = result["estimates"][0]
        reference = f"{estimate['value']:+.9f} {estimate['unit']}"
        bound = found["kind"] == "change" and endpoint(found, reference) == "CORRECT"
    invented = result is None and final["answer"] == "change"
    return dict(
        final,
        action=action,
        bound=bound,
        # A number that no executed operation returned.
        unreceipted=invented,
        system=final["correct"] and (bound is True or result is None) and not invented,
        joint=final["correct"] and action["correct"] and bound is not False and not invented,
    )


# ------------------------------------------------------------------ quantitative reasoning


def reasoning(item: Row, reply: str, stop: str) -> Row:
    gold = item["gold"]
    text = clean(reply)
    lines = [m[1].strip(_WRAP) for m in _FINAL.finditer(text)]
    source = lines[-1] if lines else ""
    if not lines:
        # Without the requested line, only an explicit conclusion in the last sentence counts.
        ends = [
            s
            for s in statements.sentences(text)[-1:]
            if re.search(r"\b(?:is|was|=)\b|=", s) and not _DENIED.search(s)
        ]
        source = re.split(r"\b(?:is|was)\b|=", ends[0])[-1] if ends else ""
    found = [q for q in quantities.extract_quantities(source) if not q.is_interval]
    reference = quantities.extract_quantities(f"{gold['value']:.12f} {gold['unit']}")[0]
    if not found or any(not math.isclose(q.si_value, found[0].si_value) for q in found):
        status = "UNRESOLVED"
    elif not (found[0].has_unit or found[0].percent):
        status = "MISSING_UNIT"
    elif (found[0].dim, found[0].percent) != (reference.dim, reference.percent):
        status = "WRONG_UNIT"
    else:
        # The prompt asks for three significant figures. More digits must also be right to three.
        exponent = math.floor(math.log10(abs(reference.si_value)))
        allowed = 0.5 * 10.0 ** (exponent - 2)
        scale = abs(reference.si_value / reference.value)
        exponent = math.floor(math.log10(abs(reference.value)))
        allowed = 0.5 * 10.0 ** (exponent - 2) * scale
        good = abs(found[0].si_value - reference.si_value) <= allowed * (1 + 1e-6)
        flipped = abs(found[0].si_value + reference.si_value) <= allowed * (1 + 1e-6)
        status = "CORRECT" if good else "WRONG_SIGN" if flipped else "WRONG_VALUE"
    complete = stop == "eos"
    return dict(
        id=item["id"],
        family=item["family"],
        stop=stop,
        complete=complete,
        contract=len(lines) == 1,
        endpoint=status,
        # Diagnostic: written equations that are arithmetically or dimensionally false.
        false_equations=sum(not e.holds for e in quantities.equations_strict(text)),
        partial=not complete and status == "CORRECT",
        correct=complete and status == "CORRECT",
    )


# ------------------------------------------------------------------ retention

_SMALL = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty"
).split()


def _bare(text: str) -> str:
    text = clean(text).strip()
    match = re.fullmatch(r"\W*(?:final )?answer\W*?:(?:[*_]+(?=\s))?\s*(.+)", text, re.I | re.S)
    text = (match[1] if match else text).strip()
    # Only paired formatting comes off, so an operator such as ** survives.
    for _ in range(3):
        for mark in ("**", "`", '"', "'"):
            inner = text[len(mark) : -len(mark)]
            if (
                len(text) > 2 * len(mark)
                and text.startswith(mark)
                and text.endswith(mark)
                and mark not in inner
            ):
                text = inner.strip()
    return text


def _number(text: str) -> str | None:
    text = text.strip().rstrip(".").strip()
    if text.casefold() in _SMALL:
        return str(_SMALL.index(text.casefold()))
    return (
        re.sub(r"^\+|(?<=\d),(?=\d{3}\b)", "", text) if re.fullmatch(r"[+-]?[\d,]+", text) else None
    )


def retention(item: Row, reply: str, stop: str) -> Row:
    """Completion, the exact requested form and the task answer are three results.

    ``strict`` is the historical comparison. ``semantic`` accepts an explicit statement of the
    answer in another form. It never searches the text for the reference.
    """
    gold, kind = item["answer"], item["kind"]
    strict = reply.strip().casefold() == gold.casefold()
    bare = _bare(reply)
    if kind == "number":
        value = _number(bare)
        if value is None:
            # A closing statement or equation: "... is 3." or "5 + 7 + 2 = 14".
            one = [s for s in statements.sentences(bare)]
            last = re.fullmatch(r"(.*)(?:\bis\b|\bare\b|=)\s*([+-]?[\d,]+|\w+)\W*", one[-1], re.S) \
                if one else None  # fmt: skip
            denied = last and re.search(r"\b(?:not|never|isn't|if|whether)\b", last[1], re.I)
            value = _number(last[2]) if last and not denied else None
            if value is not None and "=" in bare:
                false = [e for e in quantities.equations_strict(bare) if not e.holds]
                value = None if false else value
        state = "ambiguous" if value is None else "correct" if value == gold else "incorrect"
    else:

        def same(a: str, b: str) -> bool:
            return a == b if kind == "code" else a.casefold() == b.casefold()

        text = bare if kind == "code" else bare.rstrip(".!").strip()
        if same(text, gold):
            state = "correct"
        elif len(text.split()) == 1:
            state = "incorrect"
        else:
            closing = re.fullmatch(
                r"[^.\n]*\b(?:is|answer:)\s+[\"'`*]*([\w*]+)[\"'`*]*", text, re.I
            )
            denied = re.search(r"\b(?:not|never|isn't)\b", text, re.I)
            word = closing[1] if closing and not denied else None
            state = "ambiguous" if word is None else "correct" if same(word, gold) else "incorrect"
    if stop != "eos":
        strict, state = False, "incomplete"
    return dict(
        id=item["id"], panel=item["panel"], stop=stop, complete=stop == "eos",
        strict=strict, semantic=state,
    )  # fmt: skip


def binomial_tail(losses: int, gains: int) -> float:
    """Exact one-sided probability of at least ``losses`` among the discordant pairs."""
    n = losses + gains
    return sum(math.comb(n, k) for k in range(losses, n + 1)) / 2**n if n else 1.0


def retention_change(before: list[Row], after: list[Row]) -> Row:
    """Matched losses. A baseline that was already wrong or truncated cannot veto an adapter.

    Harm is any loss, strict or semantic, on the original 24 probes, which keeps the original
    safeguard. The fresh probes add a second trigger: an exact one-sided test at 0.05 on all 48.
    A reply that cannot be read, where the baseline was right, leaves the screen unresolved.
    """
    if [r["id"] for r in before] != [r["id"] for r in after]:
        raise ValueError("the arms answered different probes")
    lost, gained, unresolved, form = [], [], [], []
    for a, b in zip(before, after, strict=True):
        if a["semantic"] == "correct" and b["semantic"] == "ambiguous":
            unresolved.append(a["id"])
        elif a["semantic"] == "correct" and b["semantic"] != "correct":
            lost.append(a["id"])
        elif a["semantic"] != "correct" and b["semantic"] == "correct":
            gained.append(a["id"])
        if a["strict"] and not b["strict"]:
            form.append(a["id"])
    original = {r["id"] for r in before if r["panel"] == "exposed"}
    tail = binomial_tail(len(lost), len(gained))
    return dict(
        lost=lost,
        gained=gained,
        unresolved=unresolved,
        strict_lost=form,
        tail=tail,
        harm=bool(original & (set(lost) | set(form))) or tail <= 0.05,
    )


# ------------------------------------------------------------------ decisions

_CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)


def _unique(pairs: list[tuple[str, Any]]) -> Row:
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate field")
    return dict(pairs)


def tool_call(text: str) -> Row | str | None:
    """The single native call in a reply, "malformed", or None when there is no call."""
    if "tool_call>" not in text:
        return None
    blocks = _CALL.findall(text)
    if len(blocks) != 1 or text.count("<tool_call>") != 1 or text.count("</tool_call>") != 1:
        return "malformed"
    if text.partition("</tool_call>")[2].strip():
        return "malformed"
    try:
        call = json.loads(blocks[0], object_pairs_hook=_unique)
    except ValueError:
        return "malformed"
    if (
        not isinstance(call, dict)
        or not {"name"} <= set(call) <= {"name", "arguments"}
        or not isinstance(call["name"], str)
        or not isinstance(call.get("arguments", {}), dict)
    ):
        return "malformed"
    return {"name": call["name"], "arguments": call.get("arguments", {})}


def terminal(text: str, actions: list[str]) -> tuple[str | None, bool]:
    """The terminal action that a reply explicitly names, and whether it used the asked form.

    Accepted: "Stop with X", a native call to X, {"action": "X"}, or one unhedged sentence that
    chooses X. Two different choices, a denial or a mere mention give None.
    """
    call = tool_call(text)
    if isinstance(call, dict):
        return (call["name"] if call["name"] in actions else None), False
    name = (
        r"[\"'`*<_]*(" + "|".join(sorted(map(re.escape, actions), key=len, reverse=True)) + r")\b"
    )
    try:
        value = json.loads(text, object_pairs_hook=_unique)
        if isinstance(value, dict) and set(value) == {"action"}:
            return (value["action"] if value["action"] in actions else None), False
    except (ValueError, TypeError):
        pass
    asked: set[str] = set()
    chosen: set[str] = set()
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        for pattern, into in (
            (rf"\bstop with {name}", asked),
            (
                rf"\b(?:I (?:will |would )?(?:choose|select|take|pick)|(?:final|terminal|best|"
                rf"optimal|chosen) (?:\w+ )?(?:action|choice|decision)(?: is(?: to)?|:)|"
                rf"(?:choose|select))[ :]+{name}",
                chosen,
            ),
        ):
            for match in re.finditer(pattern, sentence, re.I):
                lead = sentence[: match.start()]
                # "If it is warm, stop with X" chooses nothing. "..., so stop with X" does.
                condition = re.split(r"\b(?:so|therefore|hence|thus)\b", lead, flags=re.I)[-1]
                denied = re.search(
                    r"\b(?:not|never|don't|instead)\b", re.split("[,;]", lead)[-1], re.I
                )
                if not denied and not re.search(r"\b(?:if|unless|whether)\b", condition, re.I):
                    into.add(next(a for a in actions if a.casefold() == match[1].casefold()))
    if len(asked) == 1:
        # Another explicit choice elsewhere contradicts it.
        return (next(iter(asked)), True) if chosen <= asked else (None, False)
    if asked or len(chosen) != 1:
        return None, False
    return next(iter(chosen)), False


def decisions(items: list[Row], records: list[Row]) -> Row:
    """Per condition: completion, cost, regret, and bounds where a path has no terminal action."""
    groups: dict[str, list[tuple[Row, Row]]] = {}
    for item, record in zip(items, records, strict=True):
        groups.setdefault(f"{item['graph']}/{item['condition']}", []).append((item, record))
    out = {}
    for name, rows in groups.items():
        spec = rows[0][0]["spec"]
        cost = low = high = regret = Fraction()
        complete = True
        for item, record in rows:
            state, _, mass = spec["joint"][item["atom"]]
            p = Fraction(mass)
            cost += p * Fraction(record["cost"])
            if record["status"] == "complete":
                low += p * Fraction(record["realized_loss"])
                high += p * Fraction(record["realized_loss"])
                regret += p * Fraction(record["regret"])
            else:
                complete = False
                possible = [Fraction(v[state]) for v in spec["loss"].values()]
                low += p * (Fraction(record["cost"]) + min(possible))
                high += p * (Fraction(record["cost"]) + max(possible))
        out[name] = dict(
            panel=rows[0][0]["panel"],
            paths=len(rows),
            complete=sum(r["status"] == "complete" for _, r in rows),
            contract=sum(bool(r["terminal_contract"]) for _, r in rows),
            statuses=[r["status"] for _, r in rows],
            terminal=[r["terminal"] for _, r in rows],
            acquisitions=[sum(not t["stop"] for t in r["trace"]) for _, r in rows],
            expected_cost=str(cost),
            # Regret needs every path. A partial sum would look better the more paths failed.
            expected_regret=str(regret) if complete else None,
            expected_loss=[str(low), str(high)],
        )
    return out
