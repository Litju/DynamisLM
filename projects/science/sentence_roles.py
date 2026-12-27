"""What a sentence of an article does: aim, hypothesis, method, finding,
possibility, limitation or a result of earlier work.

A role is given only when the sentence says so in explicit words. Most sentences give no such sign
and stay unlabelled, and an unlabelled sentence is never used in supervision. A sentence with signs
of two roles that exclude each other is unlabelled as well.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

AIM, HYPOTHESIS, METHOD = "aim", "hypothesis", "method"
FINDING, TENTATIVE, LIMITATION = "finding", "tentative", "limitation"
EARLIER = "earlier"
ROLES = (AIM, HYPOTHESIS, METHOD, FINDING, TENTATIVE, LIMITATION, EARLIER)

_ABBREVIATION = re.compile(
    r"(?:\b(?:e\.g|i\.e|et al|vs|cf|approx|resp|ca|no|Fig|Figs|Eq|Ref|Refs|Dr|St|min|max|s\.d)\."
    r"|\b[A-Z]\.)$"
)
_BREAK = re.compile(r"(?<=[.!?])((?:\s*\[[\d,\s\u2013\u2014-]+\])?)\s+(?=[\"\u201c(]?[A-Z])")


def sentences(text: str) -> list[str]:
    """Whole sentences, each an exact substring of ``text``."""
    parts: list[str] = []
    for line in text.split("\n"):
        start = 0
        for match in _BREAK.finditer(line):
            before = line[start : match.start()]
            if _ABBREVIATION.search(before):
                continue
            parts.append(line[start : match.end(1)].strip())
            start = match.end()
        parts.append(line[start:].strip())
    return [p for p in parts if p]


_CITED = re.compile(r"\[\d|\(\s*(?:[A-Z][\w\u2019'-]+[^()]{0,60}\b(?:19|20)\d\d)|\bet al\b")
_WORK = r"(?:study|review|investigation|work|paper|article|research|meta-analysis|experiment)"
_THIS = r"(?:this|the present|the current|our)"

# An aim needs an owner: "the aim is to turn sharply" belongs to an athlete and not to the study.
_AIM = re.compile(
    rf"\b(?:aims?|purposes?|objectives?|goals?) of {_THIS} (?:\w+ ){{0,2}}{_WORK}\b"
    rf"|\b{_THIS} (?:\w+ )?{_WORK} (?:\w+ )?(?:aimed|aims|sought|seeks) to\b"
    r"|\bwe (?:\w+ )?(?:aimed|sought) to (?:investigate|examine|determine|compare|assess|evaluate"
    r"|analy[sz]e|explore|identify|quantify|test|describe|develop)\b"
    r"|\bour (?:\w+ )?(?:aim|purpose|objective|goal) was to\b",
    re.I,
)
_HYPOTHESIS = re.compile(
    r"\bwe hypothesi[sz]ed\b|\bit was hypothesi[sz]ed\b"
    r"|\bour (?:\w+ )?hypothes[ie]s (?:was|were)\b",
    re.I,
)
_LIMITATION = re.compile(
    rf"\blimitations? of {_THIS} (?:\w+ )?{_WORK} (?:is|was|are|were)\b"
    r"|^(?:\w+, )?(?:another|a further|the main|one) limitation (?:is|was)\b"
    r"|\b(?:should|must) be interpreted (?:with caution|cautiously)\b"
    r"|\b(?:remains?|remained|is|are) (?:unclear|unknown)\b"
    r"|\b(?:further|future|more) (?:research|studies|work|investigations?) (?:\w+ ){0,2}"
    r"(?:needed|required|necessary|warranted|should)\b"
    r"|\b(?:cannot|could not|can not) be (?:generali[sz]ed|extrapolated)\b",
    re.I,
)
# The hedge must sit on the verb of a simple main clause.
_OPENING = (
    r"(?:(?:However|Therefore|Thus|Consequently|Additionally|Furthermore|Moreover|Similarly|Hence"
    r"|Notably|In addition|As such|Accordingly|Conversely|Further|For instance|For example), )?"
)
_BREAKS = (
    r"(?:,|;|:|\b(?:that|whether|which|who|where|when|while|whilst|although|if|because|as|since|than|and"
    r" (?:is|are|was|were|has|have))\b)"
)
_TENTATIVE = re.compile(
    rf"^{_OPENING}(?:It is (?:also )?(?P<a>possible that)\b"
    rf"|(?:(?!{_BREAKS}).)*?\b(?P<b>may|might)\b"
    r"(?! (?:also )?be (?:defined|expressed|calculated|classified|used|considered|presented|applied"
    r"|employed|quantified)))"
)
_SECOND_CLAIM = re.compile(
    r"[;:]|, (?:and|but|so|which|where|while|whereas|with|as|thus|yet)\b|\be\.g\."
    r"|\band (?:is|are|was|were|can|has|have|will|thus|therefore|highlights?|shows?)\b"
    r"|\b(?:although|whereas|whilst"
    r"|while|because)\b"
)
_FOUND = re.compile(
    rf"\b(?:{_THIS} (?:\w+ )?(?:{_WORK}|data|results?|findings?|analys[ei]s)|the main findings"
    r"(?: of (?:this|the present) study)?) (?:\w+ )?(?:show(?:s|ed)?|found|demonstrate[sd]?"
    r"|reveal(?:s|ed)?|confirm(?:s|ed)?|observed)\b"
    r"|\bwe (?:also |only )?(?:found|observed|detected)\b"
    r"|\b(?:main|key|major|primary|principal|most important) findings?"
    r" (?:of|in) (?:this|the present"
    r"|the current) (?:study|investigation) (?:was|were|is|are)\b"
    r"|\bthere (?:was|were) (?:a |an |no )?(?:\w+ ){0,2}(?:significant|difference|correlation"
    r"|association|increase|decrease)\w*",
    re.I,
)
_STATISTIC = re.compile(
    r"\b[pP]\s?[<>=\u2264\u2265]\s?0?\.\d|\br\s?=\s?[-\u2212]?0?\.\d|\b95\s?% (?:CI|confidence)"
)
_DONE = re.compile(
    r"\b(?:was|were) (?:then |also |subsequently |each )?(?:measured|recorded|calculated|computed"
    r"|assessed|collected|performed|sampled|filtered|determined|used|instructed|asked|analy[sz]ed"
    r"|obtained|estimated|normali[sz]ed|quantified|defined|fitted|applied|conducted|completed"
    r"|randomi[sz]ed|allocated|placed|attached|excluded|included|tested|set)\b"
    r"|\b(?:participants|athletes|players|subjects|runners|skiers|sprinters) (?:\w+ )?(?:performed"
    r"|completed|executed|underwent)\b"
    r"|\bwe (?:then |also )?(?:measured|recorded|calculated|computed|assessed|collected|used|fitted"
    r"|applied|estimated|quantified|normali[sz]ed)\b",
    re.I,
)
_VERBS = r"(?:reported|found|showed|shown|demonstrated|observed|concluded|indicated|identified)"
# The sentence itself must say that somebody else, or earlier work, did the finding.
_REPORTED = re.compile(
    rf"\bet al\.?,?\s*(?:\[[\d,\s\u2013-]+\]|\([^)]*\))?,? (?:\w+ )?{_VERBS}\b"
    rf"|\b(?:previous|prior|earlier|several|pilot) (?:\w+ ){{0,2}}(?:studies|research|work"
    rf"|investigations) (?:\w+ ){{0,3}}{_VERBS}\b"
    rf"|\b(?:has|have) (?:also |previously |recently )?been {_VERBS}\b",
    re.I,
)
# Advice, definitions, comparisons and explanations have no label here, whatever words they hold.
_NO_LABEL = re.compile(
    r"\bshould\b|\brecommend|\bwe (?:would|therefore|also|further)?,? ?(?:however, )?suggest\b"
    r"|\badvis|\bcan be (?:used|employed|applied)\b|\bin practice\b|\b(?:practitioners|coaches|"
    r"readers)\b|\bfor the purposes? of\b|\bby design\b|\bbelieved\b"
    r"|\bnot to\b|\bis reported for\b|\bnoting that\b",
    re.I,
)
_COMPARED = re.compile(
    r"\b(?:supports? the|in line with|consistent with|in opposition|contrary to|in contrast|agree"
    r"(?:s|ment)? with|corroborat\w+|similar to)\b",
    re.I,
)
_DOUBT = re.compile(
    r"\b(?:may|might|could|possibly|probably|presumably|perhaps|likely|suggest\w*|appear\w*"
    r"|seem\w*|considering|if|whether)\b",
    re.I,
)
_EARLIER_SUBJECT = re.compile(
    r"\b(?:previous|prior|earlier) (?:research|studies|work)\b|\b(?:their|these|those) (?:results|"
    r"findings|stud(?:y|ies)|authors)\b",
    re.I,
)
_SUBORDINATE = re.compile(
    r"^(?:As|Because|Since|When|If|Although|While|Whilst|Whereas|Given|Considering|Despite|Rather)\b"
)
_SIGN_CLASH = re.compile(
    r"\bnegative\b.*\br\s?=\s?0?\.\d|\bpositive\b.*\br\s?=\s?[-\u2212]\s?0?\.\d", re.IGNORECASE
)
_METHODS = re.compile(
    r"\b(?:methods?|materials?|procedures?|protocol|data analysis|statistical)\b", re.I
)
_RESULTS = re.compile(r"\bresults?\b", re.I)


@dataclass(frozen=True, slots=True)
class Sentence:
    text: str
    role: str
    # The words that gave the role away.
    cue: str


def classify(sentence: str, section: str, *, primary: bool = True) -> tuple[str, str]:
    """(role, cue), or two empty strings when the wording does not settle it.

    ``primary`` is false for reviews and simulations. "A result of this study" would need another
    explanation there, so their findings get no label.
    """
    nothing = ("", "")

    def cue(pattern: re.Pattern[str]) -> str:
        match = pattern.search(sentence)
        return match[0] if match else ""

    if limit := cue(_LIMITATION):
        return nothing if cue(_FOUND) else (LIMITATION, limit)
    if cue(_NO_LABEL):
        return nothing
    aim, hypothesis, found = cue(_AIM), cue(_HYPOTHESIS), cue(_FOUND)
    if aim or hypothesis:
        both = bool(aim and hypothesis) or bool(found) or _SUBORDINATE.match(sentence)
        return nothing if both else (AIM, aim) if aim else (HYPOTHESIS, hypothesis)
    if cue(_CITED):
        reported = cue(_REPORTED)
        other = (
            found or cue(_COMPARED) or cue(_DOUBT) or re.search(r"\b(?:our|we)\b", sentence, re.I)
        )
        return (EARLIER, reported) if reported and not other else nothing
    if cue(_EARLIER_SUBJECT) or _SUBORDINATE.match(sentence):
        return nothing
    if re.match(r"(?:Future|Further)\b", sentence) or "be necessary to" in sentence:
        return nothing
    if hedged := _TENTATIVE.match(sentence):
        short = len(sentence.split()) <= 40
        single = short and not found and not cue(_SECOND_CLAIM) and not _METHODS.search(section)
        return (TENTATIVE, hedged["a"] or hedged["b"]) if single else nothing
    if cue(_DOUBT):
        return nothing
    results = _RESULTS.search(section) and not _METHODS.search(section)
    result = found or (cue(_STATISTIC) if results else "")
    if _SIGN_CLASH.search(sentence):
        return nothing  # "Negative associations (r = 0.16)": the source contradicts itself.
    if result:
        return (FINDING, result) if primary and not _METHODS.search(section) else nothing
    methods = _METHODS.search(section) and not _RESULTS.search(section)
    # A sentence that gives an obtained value is no plain description of the procedure.
    obtained = re.search(r"\bresulted in\b|\d\s?\u00b1\s?\d.*\brespectively\b", sentence)
    if (
        methods
        and not sentence.startswith("No ")
        and (done := cue(_DONE))
        and not cue(_STATISTIC)
        and not obtained
    ):
        return METHOD, done
    return nothing


_WORDS = (7, 75)
_UNFIT = re.compile(
    r"\$|\\\w|\{|https?:|\b(?:informed consent|ethics?|ethical|approved by|Sect\.)\b|\bsoftware\b",
    re.I,
)


def quotable(sentence: str) -> bool:
    """A whole, readable sentence that carries science and no file or formula residue."""
    return (
        _WORDS[0] <= len(sentence.split()) <= _WORDS[1]
        and re.match(r"[\"\u201c(]?[A-Z0-9]", sentence) is not None
        and sentence.rstrip(')]\u201d"').endswith((".", "!", "?"))
        and not _UNFIT.search(sentence)
    )


def read(text: str, section: str, *, primary: bool = True) -> list[Sentence]:
    found = []
    for sentence in sentences(text):
        role, cue = ("", "")
        if quotable(sentence):
            role, cue = classify(sentence, section, primary=primary)
        found.append(Sentence(sentence, role, cue))
    return found
