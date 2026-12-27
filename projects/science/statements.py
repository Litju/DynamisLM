"""Small mechanical readings of a sentence: negation, direction, inequality, cause, refusal.

They catch a short list of explicit wordings. They do not understand a paragraph, and passing them
is not evidence that a text is right.
"""

from __future__ import annotations

import re

from projects.science import quantities

_UP = r"(?:rose|risen|increas\w+|improv\w+|gain(?:ed|s)?|grew|higher|greater|larger|jumped higher)"
_DOWN = (
    r"(?:fell|fall(?:en|s)?|decreas\w+|declin\w+|dropp?(?:ed|s)?|reduc\w+|lost|lower|smaller"
    r"|wors\w+)"
)
_MOVE = re.compile(rf"\b(?:(?P<up>{_UP})|(?P<down>{_DOWN}))\b", re.IGNORECASE)
_COMPARE = re.compile(
    r"(?P<sign><=|>=|<|>|\u2264|\u2265|\\leq?\b|\\geq?\b|\\lt\b|\\gt\b"
    r"|\b(?:less|lower|smaller|fewer) than\b|\b(?:more|greater|higher|larger) than\b"
    r"|\bbelow\b|\babove\b|\bat most\b|\bat least\b)\s*(?P<number>[-+]?(?:\d+(?:\.\d+)?|\.\d+))",
    re.IGNORECASE,
)
_CAUSE = re.compile(
    r"\b(?:caus(?:e[sd]?|ing)|led to|leads to|result(?:ed|s) in|(?:was|were|is|are) due to"
    r"|will prevent|prevents|prevented|guarantees?|proves?|proved|because of the"
    r"|responsible for|(?:produced|brought about|drove) (?:this|the|an?) (?:\w+ )?"
    r"(?:improvement|increase|change|gain|decrease|decline))\b",
    re.IGNORECASE,
)
_DECLINE = re.compile(
    r"\b(?:cannot|can't|can not|could not|couldn't|should not|shouldn't|do not|don't|must not"
    r"|(?:is|are|was|were|would be) not|isn't|aren't|wasn't|weren't|not possible|impossible"
    r"|insufficient|not enough|no valid|not valid|invalid|unable to|not appropriate"
    r"|inappropriate|not meaningful|meaningless|no (?:change|effect|answer|conclusion|estimate)"
    r" can)\b",
    re.IGNORECASE,
)
# What a refusal must refer to: the act of answering, not an unrelated verb.
_ACT = re.compile(
    r"\b(?:determin\w+|calculat\w+|comput\w+|conclud\w+|establish\w*|support\w*|identif\w+"
    r"|compar\w+|subtract\w*|report\w*|estimat\w+|infer\w*|answer\w*|attribut\w+|justif\w+|say"
    r"|said|know\w*|tell|combin\w+|interpret\w*|possible|valid|appropriate|meaningful|separat\w+)\b",
    re.IGNORECASE,
)


def normal(text: str) -> str:
    return quantities._strict_plain(text.replace("\u2019", "'").replace("\u2018", "'"))


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", normal(text)) if s.strip()]


def negated(clean: str, start: int) -> bool:
    """Whether the quantity at ``start`` is directly denied: "is not 0.035 m"."""
    return (
        re.search(r"\b(?:not|never|isn't|wasn't)\s+(?:\w+\s+){0,2}$", clean[:start], re.I)
        is not None
    )


# An assertion that something went up or down: a finite verb, a named change, a comparison with the
# first occasion, or a direction attached to a quantity ("0.035 m lower", "reduced by 3 cm").
# "To reduce error" and "smaller than many errors" assert neither.
_AMOUNT = r"[-+]?\d+(?:\.\d+)?\s?[a-z%/]*"
_ERROR = r"(?!\s+(?:would|could|might|may)\b|\s+(?:in|of)\s+(?:\w+\s+)?(?:error|noise|scatter))"


def _asserted(verbs: str, nouns: str, compared: str, went: str) -> str:
    return (
        rf"(?:{verbs}|went {went}|an? (?:\w+ )?(?:{nouns}){_ERROR}"
        rf"|(?<=\d )[a-z%/]+ (?:{compared}|{nouns})\b{_ERROR}"
        rf"|(?:{compared}|reduced|raised) by (?={_AMOUNT})"
        rf"|(?:is|was|were) (?:\w+ )?(?:{compared}) than (?:at |the )*(?:baseline|before|first))"
    )


_ASSERTED = re.compile(
    r"\b(?:(?P<up>"
    + _asserted(
        "rose|risen|increased|improved|gained|grew", "increase|improvement|gain", "higher", "up"
    )
    + r")|(?P<down>"
    + _asserted(
        "fell|fallen|decreased|declined|dropped|worsened",
        "decrease|decline|drop|reduction",
        "lower",
        "down",
    )
    + r"))\b",
    re.IGNORECASE,
)
_HYPOTHETICAL = re.compile(
    r"\b(?:would|could|might|may|should|if|whether|not|never|cannot|can't|no|without)\b", re.I
)
_CLAUSE = re.compile(r"[,;:]|\b(?:but|yet|and|surprising that|clear that|note that)\b", re.I)

# "Baseline was 3 cm lower" compares two states. "Baseline jump height fell" names a change of the
# value itself and keeps its direction, as does "the baseline to post change was lower".
_FROM_BASELINE = re.compile(
    r"\s*(?:the |his |her |their )?baseline\b(?!\s+to\b)(?!.*\b(?:follow-up|change|difference)\b)",
    re.I,
)
_STATE = re.compile(r"\b(?:was|is|were|are)\b.*\b(?:higher|lower)\b", re.I)
_CONNECTOR = re.compile(r"\s*(?:(?:or|and|then|equally|that|it|has|had|have)\s*)*", re.I)


def moves(text: str) -> list[tuple[int, str]]:
    """(+1 or -1, sentence) for each sentence that asserts one clear direction."""
    found = []
    for sentence in sentences(text):
        signs = set()
        for match in _ASSERTED.finditer(sentence):
            # A denial or condition counts only inside the clause that names the direction. A list
            # item without its own subject belongs to the clause before it: "whether it rose, fell".
            clauses = _CLAUSE.split(sentence[: match.start()])
            before = clauses.pop()
            while clauses and _CONNECTOR.fullmatch(before):
                before = clauses.pop()
            if not _HYPOTHETICAL.search(before):
                down = bool(match["down"] or match[0].lower().startswith("reduced by"))
                swapped = bool(_FROM_BASELINE.match(before) and _STATE.search(before + match[0]))
                signs.add(-1 if down != swapped else 1)
        if len(signs) == 1:
            found.append((signs.pop(), sentence))
    return found


def moved_quantities(text: str) -> set[tuple[int, float, bool]]:
    """(sign, SI value, percent) for "rose by 5%" and "a decrease of 3 cm"."""
    clean, found = normal(text), set()
    for match in _MOVE.finditer(clean):
        rest = re.match(r"\s+(?:\w+\s+){0,3}?(?:by|of)\s+(?:about\s+)?", clean[match.end() :])
        if not rest:
            continue
        stated = quantities.extract_quantities(clean[match.end() + rest.end() :][:40])
        if stated and stated[0].span[0] <= 1:
            found.add((1 if match["up"] else -1, stated[0].si_value, stated[0].percent))
    return found


def inequalities(text: str) -> set[tuple[int, float]]:
    """(-1 for below, +1 for above, number) for each stated bound."""
    found = set()
    for match in _COMPARE.finditer(text.replace("&lt;", "<").replace("&gt;", ">")):
        sign = match["sign"].lower()
        below = sign.startswith(("<", "\u2264", "\\l", "less", "lower", "smaller", "fewer"))
        below = below or sign in ("below", "at most")
        found.add((-1 if below else 1, float(match["number"])))
    return found


def causes(text: str) -> list[str]:
    """Sentences that assert a cause. "Does not show that training caused it" asserts none."""
    found = []
    for sentence in sentences(text):
        match = _CAUSE.search(sentence)
        if match and not re.search(
            r"\b(?:not|cannot|can't|no|without|never|neither|whether|if|may|might|could|perhaps"
            r"|possibl[ey])\b",
            sentence[: match.start()],
            re.IGNORECASE,
        ):
            found.append(sentence)
    return found


def declines(text: str) -> bool:
    """Whether some sentence says that the question cannot be answered."""
    return any(_DECLINE.search(s) and _ACT.search(s) for s in sentences(text))


def affirms(text: str) -> bool:
    return (
        re.search(r"\b(?:yes|but it can|but this can)\b", normal(text), re.IGNORECASE) is not None
    )


def source_conflicts(answer: str, source: str) -> list[str]:
    """Bounds and movements that repeat a number of the source and reverse its meaning."""
    found = []
    given, stated = inequalities(source), inequalities(answer)
    for sign, value in sorted(stated):
        if (-sign, value) in given and (sign, value) not in given:
            found.append(f"inequality on {value:g} is reversed")
    given_moves, stated_moves = moved_quantities(source), moved_quantities(answer)
    for sign, value, percent in sorted(stated_moves):
        if (-sign, value, percent) in given_moves and (sign, value, percent) not in given_moves:
            found.append(f"direction of the change of {value:g} is reversed")
    return found


_OCCASION = re.compile(
    r"\b(?P<tag>baseline|follow-up|before|after|started|began|ended|finished)\b"
    r"(?:[^.;=\d\n]{0,40}?\b(?:was|is|of|at|reads|measured|equals)\s+|\s*\(\s*)(?=[-+]?\d)",
    re.IGNORECASE,
)
_FIRST = ("baseline", "before", "started", "began")
_RESULT = re.compile(
    r"\b(?:answer|result|change|difference|deviation|rate|figure)\b[^.;=\d\n]{0,40}?"
    r"\b(?:is|was|equals|of)\s+(?=[-+]?\d)",
    re.IGNORECASE,
)


def _after(clean: str, position: int) -> quantities.ParsedQuantity | None:
    stated = quantities.extract_quantities(clean[position : position + 40])
    return stated[0] if stated and stated[0].span[0] == 0 else None


def occasions(text: str) -> dict[str, list[quantities.ParsedQuantity]]:
    """Values stated for baseline and follow-up."""
    clean = normal(text)
    found: dict[str, list[quantities.ParsedQuantity]] = {}
    for match in _OCCASION.finditer(clean):
        quantity = _after(clean, match.end())
        if quantity is not None:
            tag = "pre" if match["tag"].lower() in _FIRST else "post"
            found.setdefault(tag, []).append(quantity)
    return found


def results(text: str) -> list[quantities.ParsedQuantity]:
    """Values that the text itself calls the answer, result, change, deviation or rate."""
    clean, found = normal(text), []
    for match in _RESULT.finditer(clean):
        quantity = _after(clean, match.end())
        # "The change is 0.342 m - 0.307 m = 0.035 m" opens a calculation, not a result.
        if quantity is not None and not re.match(
            r"\s*[-+*/\u00b7]\s*[\d(]", clean[match.end() + quantity.span[1] :]
        ):
            found.append(quantity)
    return found


def denied(text: str, target: quantities.ParsedQuantity) -> bool:
    """Whether the text states ``target`` only to deny it."""
    clean = normal(text)
    return any(
        same(q, target) and negated(clean, q.span[0]) for q in quantities.extract_quantities(clean)
    )


def same(left: quantities.ParsedQuantity, right: quantities.ParsedQuantity) -> bool:
    return (
        left.has_unit == right.has_unit
        and quantities._same_dim(left.dim, right.dim)
        and quantities._si_matches(left, right)
    )
