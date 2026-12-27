"""RES-1029 release 3: lessons beyond the kind of a statement, each answered in the source's words.

* ``knowledge`` asks what a general statement of the shown evidence answers. The statement must be
  in the present tense, name its own subject, and carry no trace of one study. Whether it is true
  without its passage is not something these rules can settle, so the passage is always shown.
* ``method`` asks how a quantity was obtained or defined in the shown evidence.
* ``limits`` asks which limits the authors state. A call for more research is not one.
* ``uncertainty`` asks which result carries a p value or an interval, and what that statistic says.

The rules leave a sentence out when its form does not settle the question that it answers.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from projects.science import sentence_roles

Pick = Callable[[str, str], str]

_CITATION = re.compile(
    r"\s*\[\s*\d[\d,;\s\u2013\u2014-]*\]"
    r"|\s*\((?:see |cf\. |e\.g\.,? )*[A-Z][^()]{0,200}?\b(?:19|20)\d\d[a-z]?[^()]*\)"
)
# Traces of one study, of its text, or of a statement that needs its neighbours.
_LOCAL = re.compile(
    r"\b(?:this|these|those|such|the present|the current|our|we|us|here|above|below|former|latter"
    r"|were|was|did|had|showed|found|therefore|thus|hence|moreover|however|furthermore|consequently"
    r"|similarly|also|another|other|participants?|authors?|et al|Fig|Figs|Figure|Table|Eq|section"
    r"|proposed|described|aforementioned|respectively|today|currently|recent(?:ly)?|popular|frequently|there"
    r"|studies|study|researchers?|literature|review|unclear|unknown|possibly"
    r"|likely|should|injur\w+)\b|[$\\{}=]|\d\s?%",
    re.I,
)
_NO_SUBJECT = re.compile(
    r"\b(?:is|are|was|were|has|have|can|may|will|that|which|who|it|they|he|she|when|if|while|as"
    r"|because|be|been|to|whether|although|perhaps|best|all|most|further|increas\w+|value|line|use)\b"
    r"|[,;:\u201c\u201d]|(?:\b(?:a|an|the|of|or|and|in|for|with|not|rapid|typically|generally))$",
    re.I,
)
# "The" with nothing that says which one points back into its article.
_POINTS_BACK = re.compile(r"The (?!term )(?!.*\bof\b)(?!.*\([A-Z]{2,}\))", re.DOTALL)
_KNOWN = frozenset({"EMG", "sEMG", "CMJ", "IMTP"})
_KIND_WORD = (
    r"measures?|methods?|tests?|ratio|product|ability|process|rate|capacity|combination|sum|index"
    r"|indicator|quantity|principle|hormone|point|energy|phase|technique|type|form"
)
RELATIONS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(rf"(?P<term>\S.{{2,90}}?)(?: typically| generally)? (?P<verb>{verb})(?!\w)"))
    for name, verb in (
        (
            "define",
            r"(?:is|are) (?:commonly |generally |often )?defined as|refers? to"
            rf"|(?:is|are) (?:a|an|the)(?= (?:[\w-]+ ){{0,3}}(?:{_KIND_WORD})\b)"
            r"|represents? (?=the\b)",
        ),
        (
            "depend",
            r"depends? on|(?:is|are) (?:highly |strongly )?(?:dependent on|determined by"
            r"|influenced by|affected by|limited by)",
        ),
        ("require", r"requires?(?! (?:players|athletes)\b)"),
        ("consist", r"consists? of|involves?|(?:is|are) (?:composed of|characteri[sz]ed by)"),
        ("use", r"(?:is|are) (?:\w+ly )?used (?:to|for|as)"),
        (
            "effect",
            r"(?:(?:can|may|might|could) )?(?:leads? to|results? in|reduces?|affects?"
            r"|influences?|provides?|allows?"
            r"|produces?|contributes? to|limits?|increases? the|enhances?)",
        ),
    )
)
_OBTAINED = re.compile(
    r"(?P<term>(?:The |A |An )?\S.{1,90}?) (?:was|were) (?:then )?(?:calculated|computed|defined"
    r"|quantified|normali[sz]ed) (?:as|by|from|using|to)\b"
)
_ADMINISTRATIVE = re.compile(
    r"\b(?:consent|ethic\w*|approval|analyses|all|data|tests|similar|recordings|differences?"
    r"|acceptable|\w*coefficients|quality|values)\b",
    re.I,
)
_P_VALUE = re.compile(r"\b[pP](?:[- ]value)?\s*[<>=\u2264\u2265]\s*(?:[<>\u2264\u2265]\s*)?0?\.\d+")
_STATED_LIMIT = re.compile(
    r"\blimitations?\b|\bgenerali[sz]|\bextrapolat|\binterpreted (?:with caution|cautiously)", re.I
)
_INTERVAL = re.compile(
    r"\b(?:CI|9[05]\s?% ?(?:confidence intervals?|confidence limits?|CL))\b[^.;]{0,12}?"
    r"[-\u2212\u2013]?\d+(?:\.\d+)?"
)


@dataclass(frozen=True, slots=True)
class Lesson:
    kind: str
    topic: str
    question: str
    answer: str
    # The exact sentences of the article that the answer rests on.
    quotes: tuple[str, ...]


def portable(sentence: str) -> str:
    """The sentence without its references, or nothing if it leans on one study or its context."""
    text = re.sub(r"\s+([.,;])", r"\1", _CITATION.sub("", sentence)).strip()
    fit = (
        sentence_roles.quotable(text)
        and 9 <= len(text.split()) <= 60
        and re.match(r"[A-Z]", text)
        and text.count("(") == text.count(")")
        and not re.search(r"\(\d\)", text)
        and not _LOCAL.search(text)
    )
    return text if fit else ""


def _stands_alone(term: str) -> bool:
    """Whether a reader without the article knows what the subject is."""
    if (
        _NO_SUBJECT.search(term)
        or len(term.split()) > 9
        or re.match(r"(?:Either|Both|Each)\b", term)
    ):
        return False
    if re.search(r"\d", term) or (_POINTS_BACK.match(term) and not set(term.split()) & _KNOWN):
        return False
    explained = set(re.findall(r"\(([^)]*)\)", term))
    short = set(re.findall(r"\b\w*[A-Z]\w*[A-Z]\w*\b", term))
    return short <= explained | _KNOWN


def topic(term: str) -> str:
    """The subject of a sentence as it reads inside a question."""
    term = re.sub(r"^The term ", "", term.strip())
    first = term.split()[0]
    return term if re.search(r"[A-Z].*[A-Z]|\d", first) else term[0].lower() + term[1:]


def knowledge(text: str, pick: Pick) -> list[Lesson]:
    found: list[Lesson] = []
    for sentence in sentence_roles.sentences(text):
        plain = portable(sentence)
        if not plain:
            continue
        for relation, pattern in RELATIONS:
            match = pattern.match(plain)
            if not match or not _stands_alone(match["term"]):
                continue
            about = topic(match["term"])
            question = pick(f"question/{relation}", plain).replace("{term}", about)
            found.append(
                Lesson("knowledge", about, _capital(question), _quoted(sentence), (sentence,))
            )
            break
    return found


def _capital(text: str) -> str:
    return text[0].upper() + text[1:]


def _quoted(sentence: str) -> str:
    return f"\u201c{sentence}\u201d"


def methods(text: str, pick: Pick) -> list[Lesson]:
    """At most one question for a passage, on the first quantity whose origin it states."""
    for sentence in sentence_roles.sentences(text):
        match = _OBTAINED.match(sentence)
        if (
            match
            and sentence_roles.quotable(sentence)
            and not _NO_SUBJECT.search(match["term"])
            and not _ADMINISTRATIVE.search(match["term"])
            and not re.search(r"\b(?:follows|This|These|Each|previously described)\b|=", sentence)
            and len(match["term"].split()) <= 8
        ):
            about = topic(match["term"])
            question = pick("question/how", sentence).replace("{term}", about)
            return [Lesson("method", about, _capital(question), _quoted(sentence), (sentence,))]
    return []


def limits(text: str, section: str, pick: Pick) -> list[Lesson]:
    marked = [
        s.text
        for s in sentence_roles.read(text, section)
        if s.role == sentence_roles.LIMITATION
        and _STATED_LIMIT.search(s.text)
        and not re.search(r"\b[Ff]uture (?:studies|research|work)\b", s.text)
    ][:3]
    if not marked:
        return []
    lines = "\n".join(f"- {_quoted(s)} {pick('status/limitation', s)}" for s in marked)
    answer = f"{lines}\n\n{pick('status/limits-use', text)}"
    # Unmarked limits of the passage are not quoted, so the question must not ask for all.
    question = f"{pick('question/limits', text)} {pick('question/examples', text)}"
    return [Lesson("limits", "", question, answer, tuple(marked))]


def uncertainty(text: str, section: str, pick: Pick) -> list[Lesson]:
    """Results with a p value or an interval. Methods sections only announce a threshold."""
    if sentence_roles._METHODS.search(section):
        return []
    lines, quotes, seen = [], [], set()
    for sentence in sentence_roles.sentences(text):
        values, intervals = _P_VALUE.findall(sentence), _INTERVAL.findall(sentence)
        if (
            not (values or intervals)
            or not sentence_roles.quotable(sentence)
            or len(sentence.split()) > 60
            or sentence_roles._SIGN_CLASH.search(sentence)
            or sentence_roles._CITED.search(sentence)
            or sentence_roles._LIMITATION.search(sentence)
            or re.search(r"\b(?:set at|threshold|level of significance)\b|\(p-value\)", sentence)
        ):
            continue
        lines.append(_quoted(sentence))
        quotes.append(sentence)
        seen |= {"p-value"} if values else set()
        seen |= {"interval"} if intervals else set()
        if len(quotes) == 2:
            break
    if not quotes:
        return []
    body = "\n".join(f"- {line}" for line in lines)
    notes = " ".join(pick(f"status/{name}", quotes[0]) for name in sorted(seen))
    question = pick("question/uncertainty", text)
    return [Lesson("uncertainty", "", question, f"{body}\n\n{notes}", tuple(quotes))]


_COUNTS = re.compile(r"\b(\d+) out of (\d+)\b")


def miscounted(text: str) -> bool:
    """Whether parts that add up to the stated whole do not add up to the stated count.

    "24 out of 45 ... (3 out of 4) ... (12 out of 23) ... (8 out of 18)" has a whole of 45 and
    parts that sum to 23. A reader cannot tell which number is right.
    """
    for sentence in sentence_roles.sentences(text):
        (count, whole), *parts = [(int(a), int(b)) for a, b in _COUNTS.findall(sentence)] or [
            (0, 0)
        ]
        complete = len(parts) > 1 and sum(b for _, b in parts) == whole
        if complete and sum(a for a, _ in parts) != count:
            return True
    return False
