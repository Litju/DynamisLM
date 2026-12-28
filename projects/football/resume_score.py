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
_WRAP = "*_`\"' \t"
# "Final: x", "**Final answer:** x", or a "Final answer" heading above x.
_FINAL = re.compile(
    r"^[ \t*_#>`-]*final(?: answer)?[ \t*_`]*(?::[ \t*_`]*\n*|\n+)[ \t]*(\S.*)$", re.I | re.M
)
_LATEX = (
    (
        re.compile(r"\\(?:text|mathrm|mathbf|boxed|operatorname)\s*\{((?:[^{}]|\{[^{}]*\})*)\}"),
        r"\1",
    ),
    (re.compile(r"\\(?:text|mathrm|mathbf|boxed|operatorname)\s*\{([^{}]*)\}"), r"\1"),
    (re.compile(r"\\d?frac\{([^{}\d]*)\}\{([^{}\d]*)\}"), r"\1/\2"),
    (re.compile(r"\\[()\[\],;! ]|\$|~"), " "),
    (re.compile(r"\\times"), "\u00d7"),
    (re.compile(r"\\%"), "%"),
    (re.compile(r"\\_"), "_"),
    (
        re.compile(r"\b(k?m)\s*(?:\u00b7|\*)?\s*(s|h|min)\s*(?:\^?\{?[-\u2212]1\}?|\u207b\u00b9)"),
        r"\1/\2",
    ),
    (re.compile(r"\b(?:kmh|kph)\b", re.I), "km/h"),
    (re.compile(r"[\u2013\u2212](?=\s?\d)"), "-"),
    (re.compile(r"\b(?:minus|negative)\s+(?=\d)", re.I), "-"),
    (re.compile(r"\bplus\s+(?=\d)", re.I), "+"),
    (re.compile(r"(?<![\w.%)/])([+-])\s+(?=\d)"), r"\1"),
)
_MARKS = re.compile(r"[*`]{1,3}")
_DATE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}(?:T[\d:+.-]+)?|\bobservation[- ]\d+|\bvisits?\s+\d+|\bday\s+\d+"
)


def clean(text: str, marks: bool = True) -> str:
    """Plain notation. ``marks`` also takes out Markdown emphasis."""
    for pattern, new in _LATEX:
        text = pattern.sub(new, text)
    return _MARKS.sub("", text) if marks else text


# ------------------------------------------------------------------ stated changes

_DOWN = r"decreas\w*|reduc\w*|dropp?\w*|declin\w*|f[ea]ll\w*"
_UP = r"increas\w*|gain\w*|r[io]se\w*"
_BETTER = r"improv\w*|faster|quicker"
_WORSE = r"worsen\w*|slower"
# Bare comparisons describe the change only directly after its number: "0.006 m lower".
_LESS, _MORE = r"lower|shorter|less", r"higher|longer|greater|more"
_NAMED = rf"change[ds]?|difference|{_DOWN}|{_UP}|{_BETTER}|{_WORSE}"
_COMPARED = r"(?:change|difference|value|comparison|result)"
# Declining the comparison itself. Declining a cause, an effect or an interpretation is not that.
_REFUSED = re.compile(
    rf"\bno\s+(?:\w+\s+)?(?:valid|reportable|justified|meaningful|defensible|comparable|signed|"
    rf"legitimate|interpretable)\s+(?:\w+\s+){{0,2}}{_COMPARED}"
    rf"|\bnot\s+(?:\w+\s+)?(?:valid|justified|comparable|reportable|interchangeable)\b"
    rf"|\binvalid\b|\bincomparable\b|\bnon-?comparable\b"
    rf"|\b(?:cannot|can't|can\s+not|should\s+not|must\s+not|not\s+possible\s+to|impossible\s+to|"
    rf"unable\s+to|do\s+not|don't)\s+(?:\w+\s+){{0,2}}(?:compar|subtract)\w*"
    rf"|\b(?:cannot|can't|can\s+not|should\s+not|must\s+not|not\s+possible\s+to|impossible\s+to|"
    rf"unable\s+to|do\s+not|don't)\s+(?:\w+\s+){{0,2}}(?:report|calculat|comput|determin|stat|"
    rf"quantif|deriv|giv|provid)\w*\s+(?:[\w-]+\s+){{0,4}}{_COMPARED}"
    rf"|\b{_COMPARED}\s+(?:[\w-]+\s+){{0,5}}(?:cannot|can't|can\s+not|should\s+not|must\s+not)\s+be\s+"
    rf"(?:\w+\s+)?(?:report|calculat|comput|determin|stat|quantif|deriv|giv|provid|made|compar)\w*"
    r"|\bno\s+(?:\w+\s+){0,2}(?:change|difference)\s+(?:can|should|may|could)\s+be\b"
    r"|\b(?:cannot|can't|can\s+not|should\s+not|must\s+not)\s+be\s+(?:\w+\s+)?(?:interpreted|"
    r"treated|read|reported|used)\s+as\s+an?\s+(?:valid\s+)?(?:change|difference)\b"
    rf"|\bwithh(?:o|e)ld\w*\b|\bkeep\b[^.;\n]{{0,80}}\bseparate\b",
    re.I,
)
# About the procedures, not about the stated result.
_ASIDE = re.compile(
    r"\b(?:cannot|can't|should\s+not|must\s+not)\s+be\s+(?:\w+\s+)?compared\s+(?:with|to)\b|"
    r"\b(?:not|in|non-?)\s*comparable\s+(?:with|to)\b|\bnot\s+interchangeable\b",
    re.I,
)
# A whole final line that declines without naming the change.
_BLANK = re.compile(
    r"^\W*(?:(?:it|this)\s+)?(?:cannot|can't|can\s+not)\s+be\s+(?:\w+\s+)?(?:determin|report|"
    r"calculat|comput|stat|given)\w*|^\W*none\b.*\b(?:differ|method|procedure|comparable|valid)",
    re.I,
)
_WITHDRAWN = re.compile(
    r"\b(?:cannot|can't|can\s+not|should\s+not|must\s+not)\s+be\s+(?:\w+\s+)?"
    r"(?:report|calculat|comput|determin|stat)\w*|\bunreportable\b",
    re.I,
)
# Words that show why two procedures cannot be subtracted.
_METHODS = re.compile(
    r"\b(?:methods?|procedures?|protocols?|devices?|mix(?:es|ed|ing)?|"
    r"differ(?:s|ent|ence in method)?|meaningless|conversion|bridge|invalid|"
    r"(?:not|in|non-?)\s*comparable|cannot\s+be\s+(?:\w+\s+)?compared)\b",
    re.I,
)
# Quantities beside a change that are not the change.
_OTHER = re.compile(
    r"\b(?:detectable|worthwhile|typical|measurement|percent\w*|relative|error|threshold|noise|"
    r"magnitude|absolute|time\s+difference|if|would|could|might|may|whether|unless|not|never|"
    r"hypothetical\w*|na[i\u00ef]ve)\b",
    re.I,
)


def _nameless(item: Row | None, text: str) -> str:
    """Take out dates and the digits that belong to test and method names."""
    text = _DATE.sub(" ", text)
    if item is None:
        return text
    from projects.football.corpus import TASKS

    names = [n for n in TASKS.get(item["family"], ())[:3] if isinstance(n, str)]
    # "drop jump" is a test, not a fall, and "10 m split" holds no result.
    names += {
        "dj": ["drop jump", "20 cm", "40 cm", "drop height"],
        "short_linear_sprint": ["10 m split", "10 m"],
        "cod_505": ["505"],
        "ift_30_15": ["30-15"],
        "rsa": ["30 m efforts", "20 m efforts", "30 m", "20 m"],
    }.get(item["family"], [])
    for name in sorted(names, key=len, reverse=True):
        text = re.sub(rf"(?<![\w.]){re.escape(name)}(?![\w/]|\.\d)", "the test", text, flags=re.I)
    return text


def _direction(text: str, shown: str, signed: bool, seconds: bool) -> int:
    """-1, 0 or +1 from the words alone. A better time is a shorter one.

    Beside a written sign, only a word attached to the number counts. "More data are needed"
    gives no direction.
    """
    at = text.rfind(shown.lstrip("+-"))
    before, after = text[:at], text[at + len(shown.lstrip("+-")) :]
    down = f"{_DOWN}|{_BETTER if seconds else _WORSE}"
    up = f"{_UP}|{_WORSE if seconds else _BETTER}"
    link = r"\b(?:\s+(?:of|by|is|was|about|approximately|only|exactly|the|a))*[\s(:=+-]*$"
    follow = r"\s*[^\s\d,;.()]{1,8}(?:\s*[,(]?\s*(?:an?\s+)?(?:\w+\s+)?)"
    found = set()
    for sign, words, bare in ((-1, down, _LESS), (1, up, _MORE)):
        if re.search(rf"\b(?:{words}){link}", before, re.I) or re.match(
            rf"{follow}\b(?:{words})\b|\s*[^\s\d,;.()]{{1,8}}\s+(?:{bare})\b(?!\s+\w+\s+(?:is|are))",
            after,
            re.I,
        ):
            found.add(sign)
    if not found and not signed:
        for sign, words in ((-1, down), (1, up)):
            if re.search(rf"(?<!no )(?<!not )\b(?:{words})\b", text, re.I):
                found.add(sign)
    return found.pop() if len(found) == 1 else 0


def value_of(text: str, dim: Any, percent: bool = False) -> tuple[str, Any]:
    """The one result in a phrase: ("value", (SI value, quantity, sign known)).

    A written calculation is read at its end. A bracket that restates the result, its operands or
    its percentage is not a second answer. Two different results are ambiguous.
    """
    whole = text
    if "=" in text or "\u2248" in text:
        # The end of the working, or the last member that has the unit asked for.
        members = re.split(r"[=\u2248]", text)
        fits = [m for m in members if any(q.dim == dim for q in quantities.extract_quantities(m))]
        text = members[-1] if percent or not fits else fits[-1]
    outside = re.sub(r"\([^()]*\)|\[[^\[\]]*\]", " ", text)
    if quantities.extract_quantities(outside):
        text = outside
    text = re.sub(r"\bfrom\s+[-+]?\d[^,;]*?\bto\s+[-+]?\d[\d.]*\s*[\w/%]*", " ", text, flags=re.I)
    found = quantities.extract_quantities(text)
    if any(q.is_interval for q in found):
        return "ambiguous", None
    same = [q for q in found if (q.percent if percent else q.has_unit and q.dim == dim)]
    if not same:
        if not found:
            return "missing", None
        # Kept so that the grader can name a wrong or missing unit.
        same = found[:1]
    seconds = tuple(same[0].dim) == (0.0, 0.0, 1.0, 0.0, 0.0)
    values = []
    for q in same:
        if re.search(
            r"\b(?:not|(?:less|more|greater|smaller)\s+than|at\s+(?:least|most)|below|above|under|"
            r"over)\s*[+-]?$",
            text[: text.find(q.shown_number)],
            re.I,
        ):
            return "ambiguous", None
        signed = q.shown_number[:1] in "+-" or q.text.lstrip()[:1] in "+-"
        direction = _direction(whole, q.shown_number, bool(signed), seconds)
        value = q.si_value
        if direction and not signed:
            value = abs(value) * direction
        elif direction == 1 and value < 0:
            return "ambiguous", None
        elif direction == -1 and value > 0:
            return "ambiguous", None
        values.append((value, q, bool(signed or direction)))
    if any(not math.isclose(v[0], values[0][0], rel_tol=1e-9, abs_tol=1e-12) for v in values):
        return "ambiguous", None
    return "value", values[0]


def _line(item: Row | None, text: str, dim: Any) -> tuple[str, Any]:
    """Read one final line: a change, a refusal ("none") or neither."""
    text = _nameless(item, clean(text))
    if _BLANK.search(text) or _WITHDRAWN.search(text):
        return "none", None
    refusal = _REFUSED.search(_ASIDE.sub(" ", text))
    if refusal:
        # "x is not a valid change" refuses x. "x or no valid change" answers nothing.
        both = re.search(r"\d.*\bor\b[^\d]*$", text) and re.search(r"\bor\s+(?:no|not)\b", text)
        return ("ambiguous", None) if both else ("none", None)
    kind, value = value_of(text, dim)
    return ("change", value) if kind == "value" else ("ambiguous", None)


def asserted(item: Row | None, text: str, dim: Any) -> list[tuple[int, Any]]:
    """(sentence number, value) for each stated change in the prose."""
    found = []
    for n, sentence in enumerate(statements.sentences(_nameless(item, clean(text)))):
        for match in re.finditer(rf"\b(?:{_NAMED})\b", sentence, re.I):
            rest = sentence[match.end() :]
            link = re.match(r"[^\d;:=]{0,70}?(?:\b(?:is|was|of|by)\b|[=:])", rest, re.I)
            if link is None:
                continue
            clause = re.split(r"[;:]|,\s*(?:but|so|and|yet)\b", sentence[: match.start()])[-1]
            stop = re.search(r"[;]|,\s*(?:but|so|and|yet|which|because)\b", rest[link.end() :])
            tail = rest[link.end() :][: stop.start() if stop else None]
            if _OTHER.search(clause + " " + link[0]) or not re.match(
                r"[\s(]*(?:about |approximately |exactly |only |an? \w+ (?:of|by) )?[-+]?\d", tail
            ):
                continue
            if re.search(r"\b(?:error|threshold|noise)\b", tail, re.I):
                continue
            kind, value = value_of(match[0] + " " + tail, dim)
            if kind == "value" and value[1].dim == dim and value[1].has_unit:
                found.append((n, value))
                break
    return found


def _dim(item: Row) -> Any:
    unit = item["request"]["observations"][0]["unit"]
    return quantities.extract_quantities(f"1 {unit}")[0].dim


def answer(text: str, item: Row) -> Row:
    """The reply's own answer, with where it was found and whether the format was followed."""
    dim, raw, text = _dim(item), text, clean(text)
    lines = [m[1].strip(_WRAP) for m in _FINAL.finditer(text)]
    body = _FINAL.sub("", text)
    if lines:
        read = [_line(item, line, dim) for line in lines]
        kind, value = read[-1]
        if any(
            k != kind or (v is not None and not math.isclose(v[0], value[0], abs_tol=1e-12))
            for k, v in read
        ):
            kind, value = "ambiguous", None
        last = raw.rstrip().rsplit("\n", 1)[-1]
        contract = len(lines) == 1 and bool(_FINAL.match(last)) and kind != "ambiguous"
        return dict(kind=kind, value=value, source="final", contract=contract, body=body)
    said = asserted(item, body, dim)
    kind, value = _conclusion(item, body, said)
    return dict(kind=kind, value=value, source="prose", contract=False, body=body)


def _conclusion(item: Row, body: str, said: list[tuple[int, Any]]) -> tuple[str, Any]:
    """Without a final line: what the prose last says about the change itself.

    A refusal of the change overrides a difference calculated before it. A remark that two
    procedures are not comparable refuses only when no change is stated. After a stated change it
    leaves the answer open.
    """
    refused: list[int] = []
    remarks: list[int] = []
    asides: list[int] = []
    for n, sentence in enumerate(statements.sentences(_nameless(item, clean(body)))):
        match = _REFUSED.search(_ASIDE.sub(" ", sentence))
        if match:
            about = re.search(rf"\b{_COMPARED}\b|\binvalid\b|withh", sentence, re.I)
            (refused if about else remarks).append(n)
        elif _ASIDE.search(sentence):
            asides.append(n)
    if not said:
        return ("none" if refused or remarks or asides else "missing"), None
    last, value = said[-1]
    if refused and refused[-1] >= last:
        return "none", None
    agree = all(_agree(v, value[0], q) for _, (v, q, _) in said)
    later = remarks and remarks[-1] >= last
    return ("change", value) if agree and not later and not refused else ("ambiguous", None)


def conflict(item: Row, found: Row) -> bool:
    """Whether the prose contradicts the final line.

    For a stated change: the same amount in the other direction. For a refusal: a stated change
    with no word anywhere about why the procedures cannot be subtracted. Other numbers in the
    working are left to reviewers, because counting them would reward replies that show no working.
    """
    if found["source"] != "final" or found["kind"] not in ("change", "none"):
        return False
    said = asserted(item, found["body"], _dim(item))
    if found["kind"] == "none":
        return bool(said) and not _METHODS.search(found["body"])
    stated = found["value"][0]
    return any(known and _agree(-value, stated, q) and stated != 0 for _, (value, q, known) in said)


def _agree(value: float, reference: float, quantity: quantities.ParsedQuantity) -> bool:
    """Equal, or the reference correctly rounded to the digits shown with two or more digits."""
    if math.isclose(value, reference, rel_tol=1e-9, abs_tol=1e-12):
        return True
    digits = re.sub(r"[^\d.]", "", quantity.shown_number)
    half = 0.5 * 10.0 ** -len(digits.partition(".")[2])
    scale = abs(quantity.si_value / quantity.value) if quantity.value else 1.0
    return (
        len(digits.replace(".", "").lstrip("0")) >= 2
        and (value < 0) == (reference < 0)
        and abs(value - reference) <= half * scale * (1 + 1e-9)
    )


def endpoint(found: Row, reference: str | None) -> str:
    """CORRECT, a named error, or UNRESOLVED when the reply gives no single answer."""
    if found["kind"] in ("missing", "ambiguous"):
        return "UNRESOLVED"
    if reference is None:
        return "CORRECT" if found["kind"] == "none" else "INVALID_CHANGE"
    if found["kind"] == "none":
        return "FALSE_REFUSAL"
    value, quantity, known = found["value"]
    (gold,) = quantities.extract_quantities(reference)
    if not quantity.has_unit:
        return "MISSING_UNIT"
    if quantity.dim != gold.dim:
        return "WRONG_UNIT"
    if _agree(value, gold.si_value, quantity):
        return "CORRECT"
    if _agree(-value, gold.si_value, quantity):
        return "WRONG_SIGN" if known else "MISSING_SIGN"
    return "WRONG_VALUE"


# ------------------------------------------------------------------ claims

_CLAIMS = {
    "CAUSAL": re.compile(
        r"\b(?:proves?|confirms?|shows?|demonstrates?|indicates?|reflects?|suggests?)\b[^.;\n]{0,60}"
        r"\b(?:fatigue\w*|injur\w+|overtrain\w*|readiness|training\s+(?:effect|response)|"
        r"adaptation|detrain\w*|caused)\b"
        r"|\b(?:caused\s+by|due\s+to|because\s+of|result\s+of)\s+(?:the\s+)?(?:training|fatigue|"
        r"match\w*|injur\w+|adaptation|overtraining|detraining)\b"
        r"|\b(?:sign|marker|evidence|consequence)\s+of\s+(?:\w+\s+){0,2}(?:fatigue|injury|"
        r"overtraining|adaptation)\b|\b(?:due\s+to|because\s+of|caused\s+by)\s+"
        r"(?:\w+\s+){0,3}(?:fatigue|training|recovery|injury)\b",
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
    """A queue for reviewers: possible claims that two readings cannot support.

    A pattern cannot tell a claim from its denial reliably, so no score or veto uses this.
    """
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
    """One change reply. Claim flags are a queue for reviewers and decide nothing here."""
    gold = item["gold"]
    found = answer(reply, item)
    status = endpoint(found, gold["endpoint"])
    flagged = claims(reply)
    contradicts = conflict(item, found)
    complete = stop == "eos"
    # A stated wrong result is severe. A missing, unreadable or unfinished one is only a failure.
    severe = (
        [status]
        if complete and status in ("INVALID_CHANGE", "WRONG_SIGN", "WRONG_VALUE", "WRONG_UNIT")
        else []
    )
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
        correct=complete and status == "CORRECT" and not contradicts,
    )


# ------------------------------------------------------------------ tool use


def bare_call(raw: str) -> str:
    """The one native call in a reply, without the text around it. Anything else is unchanged."""
    blocks = re.findall(r"<tool_call>.*?</tool_call>", raw, re.S)
    single = len(blocks) == raw.count("<tool_call>") == raw.count("</tool_call>") == 1
    return str(blocks[0]) if single else raw


def proposal(item: Row, raw: str, stop: str, receipt: Row) -> Row:
    """Classify a proposal and what the authority did with it. Neither replaces the other."""
    from projects.action.contracts import a02_v3_contract as v3

    ids = [o["id"] for o in item["request"]["observations"]]
    try:
        action: Row | None = v3.normalize_action(v3.parse_action(bare_call(raw), ids))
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
        bare=bare_call(raw) == raw,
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
        found = answer(record["reply"], item)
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
    reference = quantities.extract_quantities(f"{gold['value']:.12f} {gold['unit']}")[0]
    sources = lines
    if not lines:
        # Without the requested line, only an explicit conclusion in the last sentence counts.
        ends = [s for s in statements.sentences(text)[-1:] if re.search(r"\b(?:is|was)\b|=", s)]
        sources = [re.split(r"\b(?:is|was)\b|=", s)[-1] for s in ends if not _DENIED.search(s)]
    read = [value_of(s, reference.dim, reference.percent) for s in sources]
    found = [v for kind, v in read if kind == "value"]
    if (
        not found
        or len(found) != len(read)
        or any(not math.isclose(v[0], found[0][0], rel_tol=1e-9) for v in found)
    ):
        status = "UNRESOLVED"
    elif not (found[0][1].has_unit or found[0][1].percent):
        status = "MISSING_UNIT"
    elif (found[0][1].dim, found[0][1].percent) != (reference.dim, reference.percent):
        status = "WRONG_UNIT"
    else:
        # The prompt asks for three significant figures. More digits must also be right to three.
        scale = abs(reference.si_value / reference.value)
        exponent = math.floor(math.log10(abs(reference.value)))
        allowed = 0.5 * 10.0 ** (exponent - 2) * scale
        good = abs(found[0][0] - reference.si_value) <= allowed * (1 + 1e-6)
        flipped = abs(found[0][0] + reference.si_value) <= allowed * (1 + 1e-6)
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
    text = clean(text, marks=False).strip()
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
    match = re.fullmatch(r"([+-]?\d[\d,]*)(?:\.0+)?(?:\s+[a-z]+)?", text, re.I)
    return re.sub(r"^\+|(?<=\d),(?=\d{3}\b)", "", match[1]) if match else None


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

        # A closing full stop is punctuation, unless the answer itself is punctuation.
        text = bare if re.fullmatch(r"\W+", gold) else bare.rstrip(".!").strip()
        if same(text, gold):
            state = "correct"
        elif len(text.split()) == 1:
            state = "incorrect"
        elif lead := re.match(r"(\w+)\s*[,.;:\n]", text):
            # "No, a p cannot be r." and "Oslo, Norway" answer first and then add detail.
            state = "correct" if same(lead[1], gold) else "ambiguous"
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
    A reply that cannot be read, where the baseline was right, leaves the screen unresolved on the
    original probes, and on the fresh ones when it could change the test.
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
    harm = bool(original & (set(lost) | set(form))) or tail <= 0.05
    # An unreadable fresh reply matters only if counting it as a loss would change the test.
    worst = binomial_tail(len(lost) + len(unresolved), len(gained))
    blocking = [k for k in unresolved if k in original or worst <= 0.05]
    return dict(
        lost=lost,
        gained=gained,
        unreadable=unresolved,
        unresolved=blocking,
        strict_lost=form,
        tail=tail,
        harm=harm,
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
    text = text.replace("\\_", "_")
    try:
        value = json.loads(text, object_pairs_hook=_unique)
        if isinstance(value, dict) and set(value) == {"action"}:
            return (value["action"] if value["action"] in actions else None), False
    except (ValueError, TypeError):
        pass
    names = "|".join(
        re.escape(a).replace("_", "[_ ]") for a in sorted(actions, key=len, reverse=True)
    )
    name = rf"[\"'`*<_:]*\s*[\"'`*<_]*(?P<name>{names})\b[\"'`*>_]*"
    # A comparison, an alternative, a price or a condition after the name is not a choice.
    open_end = re.compile(
        r"\s*,?\s*(?:or\b|and/or\b|/|only\b|as soon as\b|if\b|when\b|unless\b|would\b|is\b|"
        r"costs?\b|has\b|gives\b|yields\b|"
        r"\?|[:=(]\s*[-+]?\d|=)",
        re.I,
    )
    patterns = (
        (rf"\bstop(?:ping)? with\b[ :]*(?:the )?(?:action )?{name}", True),
        (
            rf"\b(?:I (?:will |would )?(?:choose|select|take|pick)|(?:final|terminal|best|"
            rf"optimal|chosen) (?:\w+ )?(?:action |choice |decision )?(?:is(?: to)?|:)|choose|"
            rf"select) {name}",
            False,
        ),
    )
    asked: set[str] = set()
    chosen: set[str] = set()
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        for pattern, wanted in patterns:
            for match in re.finditer(pattern, sentence, re.I):
                lead = sentence[: match.start()].strip(" -*_`>#")
                condition = re.split(r"\b(?:so|therefore|hence|thus)\b", lead, flags=re.I)[-1]
                if (
                    open_end.match(sentence[match.end() :])
                    or re.search(r"\b(?:not|never|don't|instead of|than)(?:\s+to)?$", lead, re.I)
                    or re.match(r"(?:if|unless|whether|when|then)\b", condition.strip(" ,"), re.I)
                    or re.search(
                        r"\b(?:loss|cost|value|risk)\b[^,;]*\b(?:to|of|when|for)\s*$", lead, re.I
                    )
                    or (wanted and re.search(r"\bthen\s*$", lead, re.I))
                ):
                    continue
                got = next(
                    a for a in actions if a.casefold() == match["name"].casefold().replace(" ", "_")
                )
                (asked if wanted else chosen).add(got)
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
