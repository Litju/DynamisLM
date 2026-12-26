"""Deterministic checks of the numbers and equations in one scientific answer.

Two questions, answered separately:

* ``equations``: does every numeric equation the text states hold, in value and in dimension?
* ``classify``: where does each number come from: the question, the evidence, an established
  constant, or a derivation that can be recomputed?

An expression the parser cannot read in full is reported as unread, never as true or false. This
file uses only the standard library and ships with the GPU worker, so both sides agree.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

# Exponents of length, mass, time, temperature and amount.
type Dimension = tuple[float, float, float, float, float]
NONE: Dimension = (0, 0, 0, 0, 0)


def _dim(
    length: float = 0, mass: float = 0, time: float = 0, temp: float = 0, mol: float = 0
) -> Dimension:
    return (length, mass, time, temp, mol)


_FORCE, _ENERGY, _POWER = _dim(1, 1, -2), _dim(2, 1, -2), _dim(2, 1, -3)
UNITS: dict[str, tuple[float, Dimension]] = {
    "m": (1, _dim(1)), "km": (1e3, _dim(1)), "cm": (1e-2, _dim(1)), "mm": (1e-3, _dim(1)),
    "\u00b5m": (1e-6, _dim(1)), "s": (1, _dim(0, 0, 1)), "ms": (1e-3, _dim(0, 0, 1)),
    "min": (60, _dim(0, 0, 1)), "h": (3600, _dim(0, 0, 1)), "day": (86400, _dim(0, 0, 1)),
    "kg": (1, _dim(0, 1)), "g": (1e-3, _dim(0, 1)), "mg": (1e-6, _dim(0, 1)),
    "\u00b5g": (1e-9, _dim(0, 1)), "N": (1, _FORCE), "kN": (1e3, _FORCE),
    "J": (1, _ENERGY), "kJ": (1e3, _ENERGY), "kcal": (4184, _ENERGY), "W": (1, _POWER),
    "kW": (1e3, _POWER), "Hz": (1, _dim(0, 0, -1)), "kHz": (1e3, _dim(0, 0, -1)),
    "bpm": (1 / 60, _dim(0, 0, -1)), "rpm": (1 / 60, _dim(0, 0, -1)),
    "L": (1e-3, _dim(3)), "mL": (1e-6, _dim(3)), "dL": (1e-4, _dim(3)),
    "mol": (1, _dim(0, 0, 0, 0, 1)), "mmol": (1e-3, _dim(0, 0, 0, 0, 1)),
    "mM": (1, _dim(-3, 0, 0, 0, 1)), "K": (1, _dim(0, 0, 0, 1)),
    "Pa": (1, _dim(-1, 1, -2)), "kPa": (1e3, _dim(-1, 1, -2)), "rad": (1, NONE),
    "\u00b0": (math.pi / 180, NONE), "kph": (1 / 3.6, _dim(1, 0, -1)),
}  # fmt: skip
_ALIASES = {
    "meter": "m", "metre": "m", "kilometer": "km", "kilometre": "km", "centimeter": "cm",
    "centimetre": "cm", "millimeter": "mm", "millimetre": "mm", "second": "s", "sec": "s",
    "millisecond": "ms", "minute": "min", "hour": "h", "hr": "h", "newton": "N", "joule": "J",
    "watt": "W", "kilogram": "kg", "gram": "g", "liter": "L", "litre": "L", "l": "L", "ml": "mL",
    "millilitre": "mL", "milliliter": "mL", "hertz": "Hz", "degree": "\u00b0", "deg": "\u00b0",
    "kilojoule": "kJ", "kilonewton": "kN", "kilowatt": "kW", "milligram": "mg",
    "\u03bcm": "\u00b5m", "\u03bcg": "\u00b5g", "radian": "rad",
}  # fmt: skip
_ALIASES |= {name + "s": unit for name, unit in _ALIASES.items() if len(name) > 2}
_ALIASES |= {"days": "day", "mins": "min", "hrs": "h"}
_ATOM = r"[A-Za-z\u00b5\u03bc\u00b0]+"
_NUMBER = re.compile(r"(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?|\.\d+")
_POWER_OF_TEN = re.compile(
    r"\s*[*x]\s*10\s*\^\s*(?:\(\s*(?P<a>[-+]?\d+)\s*\)|(?P<b>[-+]?\d+))|[eE](?P<c>[-+]?\d+)(?![\w.])"
)
_EXPONENT = re.compile(r"\^\s*(?:\(\s*(?P<a>[-+]?\d+(?:\.\d+)?)\s*\)|(?P<b>[-+]?\d+(?:\.\d+)?))")
_FUNCTIONS = {"sqrt": math.sqrt, "ln": math.log, "log10": math.log10, "exp": math.exp}
_SUPERSCRIPT = str.maketrans(
    "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079", "0123456789"
)


def _exponent(match: re.Match[str]) -> str:
    return next(g for g in match.groups() if g is not None)


def plain(text: str) -> str:
    """One spelling per operator. LaTeX wrappers and emphasis go; range dashes stay ranges."""
    text = re.sub(r"\\(?:text|mathrm|operatorname)\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)", text)
    text = re.sub(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", text)
    text = re.sub(
        "[\u207b]?[\u2070\u00b9\u00b2\u00b3\u2074-\u2079]+",
        lambda m: "^" + m[0].replace("\u207b", "-").translate(_SUPERSCRIPT),
        text,
    )
    text = re.sub(r"\^\{([^{}]*)\}", r"^(\1)", text)
    for old, new in (
        ("**", ""), ("\\times", "*"), ("\\cdot", "\u00b7"), ("\\approx", "\u2248"),
        ("\\div", "/"), ("\\%", "%"), ("\\,", " "), ("\\(", " "), ("\\)", " "), ("\\[", " "),
        ("\\]", " "), ("$", " "), (" \u2013 ", " - "), ("\u2212", "-"), ("\u00d7", "*"),
        ("\u00f7", "/"), ("\u2009", " "), ("\u202f", " "), ("\u00a0", " "), ("\u22c5", "\u00b7"),
        ("\u2219", "\u00b7"), ("\u221a", "sqrt"), ("\\left", ""), ("\\right", ""),
        ("\\sqrt", "sqrt"), ("\u2245", "\u2248"), ("\u2243", "\u2248"), ("~=", "\u2248"),
    ):  # fmt: skip
        text = text.replace(old, new)
    text = re.sub(r"\bper ?cent\b|\bpercentage points?\b", "%", text)
    text = re.sub(r"(?<=[\d)%]) ?x ?(?=[\d(])", " * ", text)
    text = re.sub(r"(?<=[\d)%]) x (?=sqrt)", " * ", text)
    return re.sub(r"(?<=\d) (?=\d{3}\b(?![.\d]))(?<!\.\d )", "", text)


@dataclass(frozen=True, slots=True)
class Quantity:
    """``raw`` ignores unit prefixes; ``si`` applies them. ``loose`` means a factor had no unit."""

    raw: float
    si: float
    dim: Dimension
    percent: bool = False
    loose: bool = False
    # A label such as "sprints" carries no dimension that could be checked.
    label: bool = False
    hundred: bool = False
    has_unit: bool = False


def _same_dim(left: Dimension, right: Dimension, *, tol: float = 0.01) -> bool:
    return all(abs(a - b) <= tol for a, b in zip(left, right, strict=True))


class UnreadableError(ValueError):
    """The expression cannot be read in full."""


class MismatchError(ValueError):
    """Unlike quantities are added or subtracted."""


_LINK = re.compile(
    r"\s?(/|\u00b7|\*|\bper\b)\s?(?=[A-Za-z\u00b5\u00b0])|(\.)(?=[A-Za-z])|( )(?=[A-Za-z])"
)
# "kg-1", "m2" and "s-2" without a caret. "5 m-10 m" is a range, so one digit and no more.
_PLAIN_EXPONENT = re.compile(r"(-[1-4]|[23])(?!\d|\.\d|\s?[a-z%])")


def _exponent_at(text: str, at: int) -> bool:
    return bool(_EXPONENT.match(text, at) or _PLAIN_EXPONENT.match(text, at))


def read_unit(text: str, at: int) -> tuple[float, Dimension, int] | None:
    """A unit such as "m/s^2", "N\u00b7s" or "mL kg^-1 min^-1" starting at ``at``."""
    scale, dim, end = 1.0, list(NONE), at
    sign, first = 1, True
    while True:
        match = re.compile(_ATOM).match(text, end)
        name = match[0] if match else ""
        name = name if name in UNITS else _ALIASES.get(name, _ALIASES.get(name.lower(), ""))
        if not match or not name:
            break
        # "5 m tall" is a unit; the "a" of "5 a day" is not one.
        after = match.end()
        power = _EXPONENT.match(text, after) or _PLAIN_EXPONENT.match(text, after)
        exponent = float(_exponent(power)) if power else 1.0
        after = power.end() if power else after
        factor, base = UNITS[name]
        scale *= factor ** (sign * exponent)
        dim = [d + sign * exponent * b for d, b in zip(dim, base, strict=True)]
        end, first = after, False
        joined = _LINK.match(text, end)
        if not joined:
            break
        probe = re.compile(_ATOM).match(text, joined.end())
        if not probe or not (
            probe[0] in UNITS or probe[0] in _ALIASES or probe[0].lower() in _ALIASES
        ):
            break
        if joined[2] and not _exponent_at(text, probe.end()):
            # A full stop separates units only in the "W.kg-1" style.
            break
        # Everything after a slash stays in the denominator: "mL/kg/min".
        sign = -1 if joined[1] in ("/", "per") or (sign == -1 and joined[1] == "\u00b7") else 1
        end = joined.end()
    if first:
        return None
    return scale, tuple(dim), end  # type: ignore[return-value]


def _combine(left: Quantity, right: Quantity, operator: str, *, strict: bool = False) -> Quantity:
    loose = False if strict else (left.loose or right.loose)
    label = left.label or right.label
    has_unit = left.has_unit or right.has_unit
    if operator in "+-":
        sign = 1 if operator == "+" else -1
        if right.percent and not left.percent:
            # "200 m + 10%" and "1 - 8.8%" both scale the first term.
            return replace(
                left, raw=left.raw * (1 + sign * right.si), si=left.si * (1 + sign * right.si)
            )
        if strict:
            # Units that cancel leave a pure number: "1 - 2 m / 4 m" is a valid ratio.
            if not _same_dim(left.dim, right.dim):
                raise MismatchError(operator)
            return Quantity(
                left.raw + sign * right.raw,
                left.si + sign * right.si,
                left.dim,
                left.percent and right.percent,
                False,
                label,
                has_unit=has_unit,
            )
        if left.dim != right.dim and not (loose or label):
            raise MismatchError(operator)
        if left.dim == right.dim:
            return Quantity(
                left.raw + sign * right.raw,
                left.si + sign * right.si,
                left.dim,
                left.percent and right.percent,
                loose,
                label,
                has_unit=has_unit,
            )
        value = left.raw + sign * right.raw
        return Quantity(value, value, NONE, False, True, label, has_unit=has_unit)
    if operator == "/":
        if right.raw == 0 or right.si == 0:
            raise UnreadableError("division by zero")
        dim = tuple(a - b for a, b in zip(left.dim, right.dim, strict=True))
        return Quantity(
            left.raw / right.raw,
            left.si / right.si,
            dim,  # type: ignore[arg-type]
            False,
            loose,
            label,
            has_unit=has_unit,
        )
    dim = tuple(a + b for a, b in zip(left.dim, right.dim, strict=True))
    hundred = left.hundred or right.hundred or 100 in (left.raw, right.raw)
    return Quantity(
        left.raw * right.raw,
        left.si * right.si,
        dim,  # type: ignore[arg-type]
        False,
        loose,
        label,
        hundred,
        has_unit=has_unit,
    )


class _Parser:
    def __init__(self, text: str, at: int, *, strict: bool = False) -> None:
        self.text, self.at, self.operators, self.numbers = text, at, 0, 0
        self.bare: list[float] = []
        self.strict = strict

    def skip(self) -> None:
        while self.at < len(self.text) and self.text[self.at] in " \n\t":
            self.at += 1

    def expression(self) -> Quantity:
        value = self.term()
        while True:
            mark = self.at
            self.skip()
            operator = self.text[self.at : self.at + 1]
            if operator not in ("+", "-") or not operator:
                self.at = mark
                return value
            self.at += 1
            try:
                right = self.term()
            except UnreadableError:
                self.at = mark
                return value
            self.operators += 1
            value = _combine(value, right, operator, strict=self.strict)

    def term(self) -> Quantity:
        value = self.factor()
        while True:
            mark = self.at
            self.skip()
            operator = self.text[self.at : self.at + 1]
            follows = re.compile(r"of (?=\d)").match(self.text, self.at)
            if follows and value.percent:
                self.at, operator = follows.end(), "*"
            elif operator and operator in "*/\u00b7":
                self.at += 1
            elif operator == "(" and self.at == mark:
                operator = "*"
            else:
                self.at = mark
                return value
            try:
                right = self.factor()
            except UnreadableError:
                self.at = mark
                return value
            self.operators += 1
            value = _combine(value, right, "/" if operator == "/" else "*", strict=self.strict)

    def factor(self) -> Quantity:
        self.skip()
        if self.text[self.at : self.at + 1] == "-":
            self.at += 1
            inner = self.factor()
            return replace(inner, raw=-inner.raw, si=-inner.si)
        name = re.compile(r"(sqrt|log10|ln|exp)\s*(?=[(\d])").match(self.text, self.at)
        if name:
            self.at = name.end()
            inner = self.factor()
            self.operators += 1
            value = self._apply(name[1], inner)
        elif self.text[self.at : self.at + 1] in ("(", "["):
            close = ")" if self.text[self.at] == "(" else "]"
            self.at += 1
            value = self.expression()
            self.skip()
            if self.text[self.at : self.at + 1] != close:
                raise UnreadableError("bracket")
            self.at += 1
            value = self._united(value)
        else:
            value = self._number()
        power = _EXPONENT.match(self.text, self.at)
        if power:
            self.at = power.end()
            self.operators += 1
            exponent = float(_exponent(power))
            if (value.raw < 0 or value.si < 0) and exponent != int(exponent):
                raise UnreadableError("power")
            if value.raw == 0 and exponent < 0:
                raise UnreadableError("power")
            dim = tuple(d * exponent for d in value.dim)
            value = replace(
                value,
                raw=value.raw**exponent,
                si=value.si**exponent,
                dim=dim,  # type: ignore[arg-type]
            )
        return value

    def _apply(self, name: str, inner: Quantity) -> Quantity:
        try:
            raw, si = _FUNCTIONS[name](inner.raw), _FUNCTIONS[name](inner.si)
        except (ValueError, OverflowError) as error:
            raise UnreadableError(name) from error
        if name == "sqrt":
            dim = tuple(d / 2 for d in inner.dim)
            return replace(inner, raw=raw, si=si, dim=dim, percent=False)  # type: ignore[arg-type]
        if self.strict and not _same_dim(inner.dim, NONE):
            raise MismatchError(name)
        return Quantity(raw, si, NONE, False, not self.strict, inner.label)

    def _united(self, value: Quantity) -> Quantity:
        """A unit or percent sign after a bracket applies to the whole bracket."""
        match = re.compile(r"\s?%").match(self.text, self.at)
        if match:
            self.at = match.end()
            return replace(value, raw=value.raw / 100, si=value.si / 100, percent=True)
        start = self.at + (self.text[self.at : self.at + 1] == " ")
        unit = read_unit(self.text, start) if value.dim == NONE else None
        if unit:
            self.at = unit[2]
            return Quantity(value.raw, value.raw * unit[0], unit[1], has_unit=True)
        return value

    def _number(self) -> Quantity:
        match = _NUMBER.match(self.text, self.at)
        if not match:
            raise UnreadableError("number")
        value = float(match[0].replace(",", ""))
        self.at = match.end()
        self.numbers += 1
        ten = _POWER_OF_TEN.match(self.text, self.at)
        if ten:
            value *= 10.0 ** int(_exponent(ten))
            self.at = ten.end()
        percent = re.compile(r"\s?%").match(self.text, self.at)
        if percent:
            self.at = percent.end()
            return Quantity(value / 100, value / 100, NONE, percent=True)
        start = self.at + (self.text[self.at : self.at + 1] == " ")
        unit = read_unit(self.text, start)
        if unit:
            self.at = unit[2]
            return Quantity(value, value * unit[0], unit[1], has_unit=True)
        if self.text[self.at : self.at + 1].isalpha():
            raise UnreadableError("symbol")
        label = re.compile(r" ([a-z]{3,})(?= *[-+*/)=\u2248])").match(self.text, self.at)
        if label and label[1] not in ("and", "from", "then", "per"):
            self.at = label.end()
            return Quantity(value, value, NONE, label=True, loose=not self.strict)
        self.bare.append(value)
        return Quantity(value, value, NONE, loose=not self.strict)


@dataclass(frozen=True, slots=True)
class Equation:
    text: str
    holds: bool
    reason: str
    # Printed numbers of the right-hand side, which a true equation derives.
    result: tuple[float, ...]


_SIGN = re.compile(r"=|\u2248")
_START = re.compile(r"[\d.(\[-]|sqrt|ln|log10|exp")


def _ending_at(
    text: str, end: int, *, strict: bool = False
) -> tuple[Quantity, int, _Parser] | None:
    """The longest expression that ends exactly where the sign stands."""
    begin = max(0, end - 220)
    # Decimal points and list dots do not end a sentence, so only hard breaks bound the search.
    begin = max(begin, *(text.rfind(mark, begin, end) + 1 for mark in ("\n", "=", "\u2248", ";")))
    for match in _START.finditer(text, begin, end):
        start = match.start()
        before = text[begin:start]
        if start and re.search(r"[\w.]$", before) and not match[0].isalpha():
            continue
        if match[0] == "-" and re.search(r"[\w)]\s*$", before):
            continue
        parser = _Parser(text[:end], start, strict=strict)
        try:
            value = parser.expression()
        except (UnreadableError, OverflowError, ZeroDivisionError):
            continue
        if text[parser.at : end].strip():
            continue
        # From here the expression does reach the sign, so what precedes it decides.
        if re.search(r"[*/^+\u00b1\u00b7-]\s*[(\[]\s*$|\w[(\[]\s*$", before):
            return None
        if re.search(r"[*/^+\u00b1\u00b7]\s*$|\s-\s*$|\w\s?[-\u2013]$", before):
            # Only part of a longer expression or range was read: "k * 3 + 2 = 5".
            return None
        if re.search(rf"\d\s?{_ATOM}\s$", before) and read_unit(before.split()[-1], 0):
            # The second half of a compound value: "1 h 30 min".
            return None
        return value, start, parser
    return None


def _precision(text: str, approximate: bool) -> float:
    """Half a unit in the last printed place of the first number, in printed units."""
    match = _NUMBER.search(text)
    if not match:
        return 0.0
    shown = match[0].replace(",", "")
    places = len(shown.partition(".")[2])
    unit = 10.0**-places
    if approximate and not places and (zeros := len(shown) - len(shown.rstrip("0"))):
        unit = 10.0**zeros
    ten = _POWER_OF_TEN.match(text, match.end())
    return 0.51 * unit * (10.0 ** int(_exponent(ten)) if ten else 1.0)


def _agrees(
    left: Quantity,
    right: Quantity,
    printed: float | None,
    relative: float,
    *,
    strict: bool = False,
) -> str:
    """Empty if both sides agree, otherwise the reason they do not."""

    def close(a: float, b: float, unit: float) -> bool:
        half = 0.0 if printed is None else printed * abs(unit)
        return abs(a - b) <= max(half, relative * abs(a), 1e-12)

    if strict and abs(left.si) > 1e-12 and abs(right.si) > 1e-12:
        if (left.si < 0) != (right.si < 0):
            return "sign"
    scale = right.si / right.raw if right.raw else 1.0
    if right.percent:
        fits = close(left.si, right.si, 0.01) or close(left.raw, right.raw, 0.01)
        fits = fits or (left.hundred and close(left.raw / 100, right.raw, 0.01))
        if not _same_dim(left.dim, NONE) and (strict or not left.loose):
            return "a quantity with a unit is stated as a percentage"
        return "" if fits else "value"
    if left.percent and _same_dim(right.dim, NONE) and not (strict and right.has_unit):
        if close(left.si * 100, right.raw, 1.0):
            return ""
    if _same_dim(left.dim, right.dim) if strict else (left.dim == right.dim):
        if strict and _same_dim(left.dim, NONE) and right.has_unit and not left.has_unit:
            return "dimension"
        return "" if close(left.si, right.si, scale) else "value"
    # When NO operands on the LHS carried inline units (e.g. "200 / 80 = 2.5 m/s"),
    # the author factored the unit out to the RHS; check raw arithmetic agreement.
    if strict and not left.has_unit and right.has_unit:
        return "" if close(left.raw, right.raw, 1.0) else "value"
    if not strict and (left.loose or right.loose or left.label or right.label):
        # A unit was left out somewhere, so only the printed magnitudes can be compared.
        return "" if close(left.raw, right.raw, 1.0) or close(left.si, right.si, scale) else "value"
    return "dimension"


_FACTORS = (3.6, 60.0, 100.0, 1000.0, 3600.0, 4.184)


def _converted(
    left: Quantity,
    right: Quantity,
    bare: Sequence[float],
    printed: float | None,
    relative: float,
) -> bool:
    """ "10 m/s * 3.6 = 36 km/h": the factor is written as a number and changes only the unit."""
    if left.dim != right.dim or left.dim == NONE or not left.si or not right.si:
        return False
    if abs(left.raw - right.raw) > max(printed or 0.0, relative * abs(left.raw)):
        return False
    ratio = left.si / right.si
    written = [f for f in bare if f in _FACTORS]
    factors = written + [a / b for a in written for b in written]
    return any(min(abs(ratio / f - 1), abs(ratio * f - 1)) < 0.01 for f in factors if f != 1)


_LIST_MARKER = re.compile(r"(?m)^[ \t]*[-*+\u2022][ \t]+(?=\S)")


def _strict_plain(text: str) -> str:
    r"""Read the native layout of a chat model as well as plain prose.

    A list marker is not a minus sign: "- 5 km" opens an item, "-5 km" is negative. LaTeX puts
    extra space or a box between a number and its unit: ``\boxed{2.5} \, \text{m/s}``.
    """
    clean = _LIST_MARKER.sub("", text)
    clean = re.sub(r"\\(?:[ ;:!,]|q?quad\b)|~(?=\s*\\)", " ", clean)
    # "mL O2/min" is a flow of oxygen: the species is a label inside the unit.
    clean = re.sub(r"(?<=[mL]) ?(?:\}|\\text\{)? ?O(?:\u2082|_2|_\{2\}|2)(?= ?/)", "", clean)
    # Twice, because a box can hold a wrapped unit.
    for _ in range(2):
        clean = re.sub(r"\\(?:boxed|text|mathrm|textbf|mathbf)\{([^{}]*)\}", r"\1", clean)
    return re.sub(r"(?<=\S)[ \t]{2,}(?=\S)", " ", plain(clean))


def equations(text: str, *, strict: bool = False) -> list[Equation]:
    """Every readable numeric equation in reading order, including each step of a chain."""
    clean, found = _strict_plain(text) if strict else plain(text), []
    for sign in _SIGN.finditer(clean):
        if clean[sign.start() - 1 : sign.start()] in ("<", ">", "!"):
            continue
        try:
            left = _ending_at(clean, sign.start(), strict=strict)
        except MismatchError:
            shown = clean[max(0, sign.start() - 60) : sign.start()].strip()
            found.append(Equation(f"{shown} =", False, "adds unlike quantities", ()))
            continue
        parser = _Parser(clean, sign.end(), strict=strict)
        parser.skip()
        about = re.compile(r"(?:approximately|about|roughly|~)\s*").match(clean, parser.at)
        if about:
            parser.at = about.end()
        start = parser.at
        try:
            right = parser.expression()
        except MismatchError:
            found.append(Equation(clean[start:][:60], False, "adds unlike quantities", ()))
            continue
        except (UnreadableError, OverflowError, ZeroDivisionError):
            continue
        if left is None:
            continue
        value, begin, source = left
        rest = clean[parser.at :]
        if re.match(r"\s*[*/^+(\u00b1\u00b7]|\s*\u2013\s*\d|-\d", rest):
            continue
        converts = (
            value.dim != NONE and right.dim != NONE and (strict or not (value.loose or right.loose))
        )
        if not source.operators and not (converts or value.percent != right.percent):
            continue
        if not source.operators and value.label:
            continue
        shown = clean[start : parser.at]
        if re.search(r"\d-\d", shown):
            # "30-45" on the right is a range, not a subtraction.
            continue
        approximate = sign[0] == "\u2248" or about is not None
        single = parser.numbers == 1
        printed = _precision(shown, approximate) if single else None
        relative = 0.006 if approximate or not single else 1e-9
        reason = _agrees(value, right, printed, relative, strict=strict)
        # Rounded operands move a result by less than one part in a thousand of itself.
        if reason == "value" and not _agrees(value, right, printed, 0.001, strict=strict):
            reason = ""
        if reason and _converted(value, right, source.bare, printed, relative):
            reason = ""
        if reason == "dimension" and not source.operators:
            if not strict or (value.dim[4] != right.dim[4]):
                # "1 mmol/L = 18 mg/dL" states a molar-mass equivalence, not a calculation.
                continue
        signed_numbers: list[float] = []
        for num_match in re.finditer(
            r"(?<![\w.])[-+]?(?:(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?|\.\d+)",
            shown,
        ):
            raw_token = num_match[0].replace(",", "")
            signed_numbers.append(float(raw_token) if strict else abs(float(raw_token)))
        found.append(
            Equation(
                f"{clean[begin : sign.start()].strip()} = {shown.strip()}",
                not reason,
                reason,
                tuple(signed_numbers),
            )
        )
    return found


def equations_strict(text: str) -> list[Equation]:
    """Strict dimensional and signed equation checker where scalar factors never disable units."""
    return equations(text, strict=True)


# ---------------------------------------------------------------- where a number comes from

# Value, printed forms accepted, and what it is. Nothing here is a finding of any study.
CONSTANTS = {
    "standard gravity": (9.81, 9.80665, 9.8, 9.807),
    "normal quantiles": (1.96, 1.645, 2.576, 2.58, 1.28),
    "minimal detectable change factor": (2.77,),
    "square root of two": (1.41, 1.414, 1.4142),
    "square root of three": (1.73, 1.732),
    "pi": (3.14, 3.142, 3.1416, 3.14159),
    "Euler's number": (2.718, 2.72, 2.7183),
    "unit conversion": (3.6, 0.001, 0.01, 4.184, 4.186, 4.19, 60, 100, 1000, 3600),
    "conventional probability levels": (0.05, 0.01, 0.001, 0.10, 0.80, 0.8, 0.90, 95, 90, 99, 5),
    "oxygen fraction of dry air": (20.93, 0.2093, 20.9),
}
_SUPPOSED = re.compile(
    r"\b(for example|for instance|suppose|imagine|hypothetical\w*|assum(?:e|ed|ing)|e\.g\."
    r"|consider an?|say,|illustrat\w+|if (?:a|an|the|one|two)\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class Number:
    text: str
    value: float
    origin: str
    note: str = ""


def _digits(shown: str) -> int:
    """Significant digits as printed. Trailing zeros of an integer say nothing about precision."""
    plain_digits = shown.replace(",", "")
    if "." not in plain_digits:
        plain_digits = plain_digits.rstrip("0")
    return len(plain_digits.replace(".", "").lstrip("0"))


def _same(shown: str, value: float, known: float, scaled: bool) -> bool:
    """Equal at the printed precision, directly or as a proportion and its percentage."""
    places = len(shown.replace(",", "").partition(".")[2])
    half = 0.51 * 10.0**-places
    exact = abs(value - known) < 1e-9 * max(1.0, abs(known))
    if exact or (
        scaled and any(abs(value - known * f) < 1e-9 * max(1, abs(value)) for f in (100, 0.01))
    ):
        return True
    # Rounding a longer known value is a restatement; one digit is too weak a match.
    return _digits(shown) >= 2 and places > 0 and abs(value - known) <= half


def _values(text: str) -> list[tuple[str, float, int, bool]]:
    clean = plain(text)
    out = []
    for match in _NUMBER.finditer(clean):
        before = clean[max(0, match.start() - 1) : match.start()]
        after = clean[match.end() : match.end() + 1]
        if re.match(r"[A-Za-z_]", before) or (after.isalpha() and after not in "smhgNJWLKk"):
            continue
        # The exponent of a unit or of a power of ten is not a quantity.
        if re.search(r"\^\s*\(?\s*[-+]?$", clean[: match.start()]):
            continue
        value = float(match[0].replace(",", ""))
        ten = _POWER_OF_TEN.match(clean, match.end())
        if ten:
            if abs(int(_exponent(ten))) > 100:
                continue
            value *= 10.0 ** int(_exponent(ten))
        percent = re.match(r"\s?%", clean[match.end() :]) is not None
        out.append((match[0], value, match.start(), percent))
    return out


def _derivation(shown: str, value: float, pool: Sequence[float], percent: bool) -> str:
    """One recomputable step from nearby numbers. Weakly printed values are not matched."""
    if _digits(shown) < 2:
        return ""
    for a in pool:
        if a > 0 and a != 1 and _same(shown, value, math.sqrt(a), False):
            return f"sqrt({a:g})"
        if any(_same(shown, value, r, False) for r in (1 - a, 100 - a, a * a)):
            return f"from {a:g}"
        for b in pool:
            if a == b:
                continue
            steps = [("-", a - b), ("+", a + b), ("*", a * b)]
            if b:
                ratios = [("/", a / b), ("relative to", (a - b) / b)]
                # Only a printed percentage may be a ratio times one hundred.
                steps += ratios + ([(n, 100 * r) for n, r in ratios] if percent else [])
            for name, result in steps:
                if _same(shown, value, abs(result), False):
                    return f"{a:g} {name} {b:g}"
    return ""


def classify(answer: str, question: str, evidence: str) -> list[Number]:
    """The origin of every number in the answer. ``unsupported`` numbers have none."""
    # A result may be stated before its derivation, so the second pass knows every derived value.
    # Only a decimal with an origin of its own can support another one, never two that are invented.
    first = _classify(answer, question, evidence, [], None)
    known = {n.value for n in first if n.origin != "unsupported"}
    second = _classify(answer, question, evidence, [], known)
    derived = [(n.value, True) for n in second if n.origin == "derived"]
    return _classify(answer, question, evidence, derived, known)


def _classify(
    answer: str,
    question: str,
    evidence: str,
    derived: Sequence[tuple[float, bool]],
    known: set[float] | None,
) -> list[Number]:
    """One pass. ``known`` holds the values that may support a derivation; None allows none."""
    supplied = [(v, p) for _, v, _, p in _values(question)]
    sourced = [(v, p) for _, v, _, p in _values(evidence)]
    constants = [(v, name) for name, forms in CONSTANTS.items() for v in forms]
    results = [(v, True) for e in equations(answer) if e.holds for v in e.result]
    results += derived
    clean = plain(answer)
    breaks = [0, *(m.end() for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z(])", clean)), len(clean)]
    found: list[Number] = []
    for shown, value, at, percent in _values(answer):
        index = max(i for i, b in enumerate(breaks) if b <= at)
        sentence = clean[breaks[index] : breaks[min(index + 1, len(breaks) - 1)]]
        window = clean[breaks[max(0, index - 1)] : breaks[min(index + 1, len(breaks) - 1)]]
        nearby = [v for s, v, _, _ in _values(window) if not (s == shown and v == value)][:10]
        nearby = [v for v in nearby if known is not None and (v in known or v == int(v))]
        origin, note = "unsupported", ""
        if any(_same(shown, value, v, percent or p) for v, p in supplied):
            origin = "supplied"
        elif any(_same(shown, value, v, percent or p) for v, p in sourced):
            origin = "sourced"
        elif any(_same(shown, value, v, percent or p) for v, p in results):
            origin = "derived"
        elif name := next((n for v, n in constants if abs(v - value) < 1e-12), ""):
            origin, note = "constant", name
        elif note := _derivation(
            shown,
            value,
            [*nearby, *(v for v, _ in supplied[:8] if known is not None)],
            percent,
        ):
            origin = "derived"
            # The same result may be restated, for example as a percentage.
            results.append((value, True))
        elif value == int(value) and value <= 10 and "." not in shown:
            origin = "count"
        elif _SUPPOSED.search(sentence):
            origin = "supposed"
        found.append(Number(shown, value, origin, note))
    return found


# These constants cannot be mistaken for a result, so the reviewer is not asked about them.
_PLAIN_CONSTANTS = ("standard gravity", "unit conversion", "pi", "Euler's number")


def unsupported(numbers: Iterable[Number]) -> tuple[list[str], list[str]]:
    """Untraced decimals, which fail a row, and the numbers that the reviewer must judge.

    A decimal claims a measured or computed precision. An integer can be ordinary background, as
    in "at least 48 hours apart", which no arithmetic can confirm or refute. A conventional value
    such as 0.80 or 1.28 can also be a result that nobody measured, so it is handed over as well.
    """
    numbers = list(numbers)
    untraced = [n for n in numbers if n.origin == "unsupported"]
    unclear = [n for n in untraced if "." not in n.text] + [
        n
        for n in numbers
        if n.origin == "constant" and "." in n.text and n.note not in _PLAIN_CONSTANTS
    ]
    return sorted({n.text for n in untraced if "." in n.text}), sorted({n.text for n in unclear})


# ---------------------------------------------------------------- signed, unit-bound provenance

_SIGNED_NUM = r"(?<![\w.])[-+]?(?:(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?|\.\d+)"
_ABSTRACT_UNITS = re.compile(r"(?:arbitrary\s+units?|\bAU\b|\bunits?\b)", re.IGNORECASE)
_COUNT_NOUNS = re.compile(
    r"(athletes?|players?|cyclists?|runners?|participants?|subjects?|males?|females?|men|women"
    r"|trials?|sprints?|jumps?|reps?|repetitions?|sets?|sessions?|weeks?|months?|years?)\b",
    re.IGNORECASE,
)
_PROBABILITY_CONTEXT = re.compile(
    r"\b(?:ci|confidence|interval|level|alpha|power|significance|quantile|percentile|icc)\b",
    re.IGNORECASE,
)
_SUBJECT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("athlete_a", re.compile(r"\bathlete\s+a\b|\bplayer\s+a\b|\bsubject\s+a\b", re.IGNORECASE)),
    ("athlete_b", re.compile(r"\bathlete\s+b\b|\bplayer\s+b\b|\bsubject\s+b\b", re.IGNORECASE)),
    ("subject_1", re.compile(r"\bsubject\s+1\b|\bathlete\s+1\b|\bplayer\s+1\b", re.IGNORECASE)),
    ("subject_2", re.compile(r"\bsubject\s+2\b|\bathlete\s+2\b|\bplayer\s+2\b", re.IGNORECASE)),
    ("intervention", re.compile(r"\bintervention\b|\bexperimental\b", re.IGNORECASE)),
    ("control", re.compile(r"\bcontrol\s+group\b|\bplacebo\b|\bcontrols\b", re.IGNORECASE)),
    ("knee_extension", re.compile(r"\bknee[- ]extension\b|\bleg[- ]extension\b", re.IGNORECASE)),
    ("cycling", re.compile(r"\bcycl(?:ing|ists?)\b|\bergometer\b", re.IGNORECASE)),
    ("running", re.compile(r"\brunn(?:ing|ers?)\b|\btreadmill\b", re.IGNORECASE)),
)
_TRIAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("trial_1", re.compile(r"\btrial\s+1\b|\battempt\s+1\b", re.IGNORECASE)),
    ("trial_2", re.compile(r"\btrial\s+2\b|\battempt\s+2\b", re.IGNORECASE)),
    ("trial_3", re.compile(r"\btrial\s+3\b|\battempt\s+3\b", re.IGNORECASE)),
    ("session_1", re.compile(r"\bsession\s+1\b|\bday\s+1\b|\bweek\s+1\b", re.IGNORECASE)),
    ("session_2", re.compile(r"\bsession\s+2\b|\bday\s+2\b|\bweek\s+2\b", re.IGNORECASE)),
    (
        "pre",
        re.compile(
            r"\bpre[- ]?(?:test|training|intervention|match|season)\b|\bbaseline\b", re.IGNORECASE
        ),
    ),
    (
        "post",
        re.compile(
            r"\bpost[- ]?(?:test|training|intervention|match|season)\b|\bfollow[- ]up\b",
            re.IGNORECASE,
        ),
    ),
)
_MODALITIES = frozenset({"knee_extension", "cycling", "running"})


@dataclass(frozen=True, slots=True)
class ParsedQuantity:
    text: str
    shown_number: str
    value: float
    si_value: float
    unit: str
    dim: Dimension
    percent: bool = False
    has_unit: bool = False
    abstract_unit: str = ""
    count_noun: str = ""
    is_integer: bool = False
    is_interval: bool = False
    upper_shown: str = ""
    upper_value: float | None = None
    upper_si: float | None = None
    subject: str = ""
    trial: str = ""
    span: tuple[int, int] = (0, 0)


@dataclass(frozen=True, slots=True)
class ProvenanceFinding:
    quantity: ParsedQuantity
    origin: str
    status: str
    detail: str = ""


@dataclass(frozen=True, slots=True)
class ProvenanceReport:
    status: str
    question_findings: tuple[ProvenanceFinding, ...]
    answer_findings: tuple[ProvenanceFinding, ...]
    equations: tuple[Equation, ...]
    errors: tuple[str, ...]
    unverifiable: tuple[str, ...]


_WORD_NUMBERS = {
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
}
_WORD_NUM_RE = re.compile(
    r"\b(" + "|".join(_WORD_NUMBERS) + r")\b"
    r"(?=(?:\s+[a-z][a-z-]*){0,2}\s+(?:"
    r"athletes?|players?|cyclists?|runners?|participants?|subjects?|males?|females?|men|women"
    r"|trials?|sprints?|jumps?|reps?|repetitions?|sets?|sessions?|weeks?|months?|years?"
    r"|seconds?|minutes?|hours?|days?)\b)",
    re.IGNORECASE,
)


def _clause_tags(clause: str, rel_pos: int | None = None) -> tuple[str, str]:
    def pick(patterns: Sequence[tuple[str, re.Pattern[str]]]) -> str:
        hits: list[tuple[int, int, str]] = []
        for name, pat in patterns:
            for m in pat.finditer(clause):
                if rel_pos is None:
                    dist = 0
                elif m.end() <= rel_pos:
                    dist = rel_pos - m.end()
                elif m.start() >= rel_pos:
                    dist = m.start() - rel_pos
                else:
                    dist = 0
                # Prefer immediately adjacent tag; break ties minimally
                hits.append((dist, m.start(), name))
        if not hits:
            return ""
        distinct = {name for _, _, name in hits}
        if len(distinct) == 1:
            return next(iter(distinct))
        if rel_pos is None:
            return ""
        hits.sort(key=lambda item: (item[0], item[1]))
        return hits[0][2]

    return pick(_SUBJECT_PATTERNS), pick(_TRIAL_PATTERNS)


def _parse_tail_unit(
    clean: str, pos: int
) -> tuple[float, Dimension, str, bool, bool, str, str, int]:
    """Return (scale, dim, unit_text, percent, has_unit, abstract_unit, count_noun, end)."""
    pct = re.match(r"\s?%", clean[pos:])
    if pct:
        return 0.01, NONE, "%", True, False, "", "", pos + pct.end()
    ws = pos + (1 if clean[pos : pos + 1] == " " else 0)
    unit = read_unit(clean, ws)
    if unit is not None:
        unit_text = clean[ws : unit[2]].strip()
        return unit[0], unit[1], unit_text, False, True, "", "", unit[2]
    abs_match = _ABSTRACT_UNITS.match(clean, ws)
    if abs_match:
        raw_abs = abs_match[0].strip().lower()
        norm_abs = "AU" if ("au" in raw_abs or "arbitrary" in raw_abs) else "units"
        return 1.0, NONE, abs_match[0].strip(), False, False, norm_abs, "", abs_match.end()
    noun_match = re.match(
        r"(?:[a-z][a-z-]*\s+){0,2}" + _COUNT_NOUNS.pattern,
        clean[ws:],
        re.IGNORECASE,
    )
    if noun_match:
        noun = noun_match[1].lower().rstrip("s")
        return 1.0, NONE, "", False, False, "", noun, ws + noun_match.end()
    return 1.0, NONE, "", False, False, "", "", pos


def _is_binary_minus(clean: str, minus_pos: int) -> bool:
    before = clean[:minus_pos].rstrip()
    if not before:
        return False
    prev = before[-1]
    if prev.isdigit() or prev in ")%":
        return True
    if prev.isalpha():
        token_match = re.search(r"([A-Za-z\u00b5\u00b0]+)$", before)
        if token_match:
            word = token_match[1]
            if read_unit(word, 0) == (
                UNITS.get(word, (0.0, NONE))[0],
                UNITS.get(word, (0.0, NONE))[1],
                len(word),
            ) and (word in UNITS or word in _ALIASES or word.lower() in _ALIASES):
                return True
    return False


def extract_quantities(text: str) -> list[ParsedQuantity]:
    """Extract signed quantities and intervals with units, dimensions, subjects, and trials."""
    clean = _WORD_NUM_RE.sub(
        # "one player" is an article in most sentences, so it is not read as a count.
        lambda m: m[1] if m[1].lower() == "one" else _WORD_NUMBERS[m[1].lower()],
        _strict_plain(text),
    )
    clauses: list[tuple[int, int]] = []
    start_idx = 0
    clause_sep = re.compile(
        r"(?:(?<!\d)\.(?!\d)|[!?;\n])+"
        r"|,\s*(?=\b(?:whereas|while|and|but|athlete|player|subject|trial|session)\b)"
        r"|\b(?:whereas|while|versus|vs\.?)\b"
        r"|\band(?=\s+[-+]?\d|\s+(?:in|on|at|during|for|trial|athlete|player|subject|session)\b)",
        re.IGNORECASE,
    )
    for boundary in clause_sep.finditer(clean):
        clauses.append((start_idx, boundary.end()))
        start_idx = boundary.end()
    if start_idx < len(clean):
        clauses.append((start_idx, len(clean)))

    sentences: list[tuple[int, int]] = []
    s_start = 0
    for s_bound in re.finditer(r"(?:(?<!\d)\.(?!\d)|[!?\n])+", clean):
        sentences.append((s_start, s_bound.end()))
        s_start = s_bound.end()
    if s_start < len(clean):
        sentences.append((s_start, len(clean)))

    def context_for(pos: int) -> tuple[str, str]:
        c_subj = c_trl = ""
        for lo, hi in clauses:
            if lo <= pos < hi:
                c_subj, c_trl = _clause_tags(clean[lo:hi], pos - lo)
                break
        for lo, hi in sentences:
            if lo <= pos < hi:
                s_subj, s_trl = _clause_tags(clean[lo:hi], pos - lo)
                return c_subj or s_subj, c_trl or s_trl
        return c_subj, c_trl

    occupied: list[tuple[int, int]] = []
    results: list[ParsedQuantity] = []

    # 1. Extract explicit intervals first ("-10 to 7 ms", "304 to 847 seconds", "[-2.42, 5.42] cm")
    interval_re = re.compile(
        r"(?P<br>\[)?\s*(?P<low>" + _SIGNED_NUM + r")"
        r"(?P<mid>[^\d\n.;=]{0,24}?)"
        r"(?P<sep>\bto\b|\.\.|\u2013|\u2014|,)"
        r"\s*(?P<high>" + _SIGNED_NUM + r")\s*(?:\])?"
    )
    for im in interval_re.finditer(clean):
        sep = im.group("sep")
        if sep == "," and not im.group("br"):
            continue
        low_start = im.start("low")
        low_raw_str = im.group("low")
        if low_raw_str.startswith("-") and _is_binary_minus(clean, low_start):
            low_raw_str = low_raw_str[1:]
            low_start += 1
        mid_text = im.group("mid")
        # Parse optional unit on low bound
        u1 = _parse_tail_unit(mid_text, 0)
        if mid_text[u1[7] :].strip():
            continue
        high_end = im.end()
        u2 = _parse_tail_unit(clean, high_end)
        # Disallow if followed immediately by arithmetic operator
        if re.match(r"\s*[*/^]", clean[u2[7] :]):
            continue
        scale, dim, unit_txt, pct, has_u, abs_u, noun, tail_end = u2
        if not (has_u or pct or abs_u or noun) and (u1[4] or u1[3] or u1[5] or u1[6]):
            scale, dim, unit_txt, pct, has_u, abs_u, noun, _ = u1
        elif (u1[4] or u1[3]) and (has_u or pct) and not _same_dim(u1[1], dim):
            continue
        low_val = float(low_raw_str.replace(",", ""))
        high_raw_str = im.group("high")
        high_val = float(high_raw_str.replace(",", ""))
        low_si = low_val * scale
        high_si = high_val * scale
        subj, trl = context_for(low_start)
        is_int = "." not in low_raw_str and "." not in high_raw_str
        results.append(
            ParsedQuantity(
                text=clean[low_start:tail_end].strip(),
                shown_number=low_raw_str,
                value=low_val,
                si_value=low_si,
                unit=unit_txt,
                dim=dim,
                percent=pct,
                has_unit=has_u,
                abstract_unit=abs_u,
                count_noun=noun,
                is_integer=is_int,
                is_interval=True,
                upper_shown=high_raw_str,
                upper_value=high_val,
                upper_si=high_si,
                subject=subj,
                trial=trl,
                span=(low_start, tail_end),
            )
        )
        occupied.append((im.start(), tail_end))

    def is_occupied(a: int, b: int) -> bool:
        return any(not (b <= lo or a >= hi) for lo, hi in occupied)

    # 2. Extract single signed quantities
    for match in re.finditer(_SIGNED_NUM, clean):
        m_start, m_end = match.span()
        if is_occupied(m_start, m_end):
            continue
        token = match[0]
        if token[0] in "-+" and _is_binary_minus(clean, m_start):
            token = token[1:]
            m_start += 1
        before_char = clean[max(0, m_start - 1) : m_start]
        after_char = clean[m_end : m_end + 1]
        if re.match(r"[A-Za-z_]", before_char) or (
            after_char.isalpha() and after_char not in "smhgNJWLKkeE"
        ):
            continue
        # Skip unit or power-of-ten exponents ("m/s^2", "10^-3", "kg-1")
        if re.search(r"\^\s*\(?\s*$", clean[:m_start]):
            continue
        if re.search(r"[A-Za-z\u00b5\u00b0]$", clean[:m_start]):
            continue
        # Skip hyphenated test names such as "5-0-5" or "30-15"
        if re.match(r"-\d+-\d+", clean[m_end:]) or re.search(r"\d-\d*$", clean[:m_start]):
            continue
        val = float(token.replace(",", ""))
        end_pos = m_end
        ten = _POWER_OF_TEN.match(clean, end_pos)
        if ten:
            exp_val = int(_exponent(ten))
            if abs(exp_val) > 100:
                continue
            val *= 10.0**exp_val
            end_pos = ten.end()
        if is_occupied(m_start, end_pos):
            continue
        scale, dim, unit_txt, pct, has_u, abs_u, noun, tail_end = _parse_tail_unit(clean, end_pos)
        # Handle shared trailing unit across "vs"/"versus" or parenthetical approximation:
        # e.g. "40.0 vs 33.7 N/kg" or "131.6 (about 130) N/kg^0.67"
        if not (has_u or pct or abs_u or noun):
            shared = re.match(
                r"\s*(?:(?:\bvs\.?\b|\bversus\b)\s*"
                + _SIGNED_NUM
                + r"|\(\s*(?:about|approx\.?|approximately|~|\u2248)?\s*"
                + _SIGNED_NUM
                + r"\s*\))",
                clean[end_pos:],
                re.IGNORECASE,
            )
            if shared:
                u_shared = _parse_tail_unit(clean, end_pos + shared.end())
                if u_shared[4] or u_shared[3] or u_shared[5] or u_shared[6]:
                    scale, dim, unit_txt, pct, has_u, abs_u, noun, _ = u_shared
        # Skip discourse ordinals / step labels ("1.", "(1)", "Trial 1", "Subject 2", "Day 1")
        prefix_window = clean[max(0, m_start - 12) : m_start]
        if not (has_u or pct or abs_u or noun) and "." not in token:
            if re.search(
                r"\b(?:step|item|point|part|section|table|figure|fig|eq|equation"
                r"|trial|attempt|session|day|week|subject|athlete|player)\s*$",
                prefix_window,
                re.IGNORECASE,
            ):
                continue
            line_prefix = clean[clean.rfind("\n", 0, m_start) + 1 : m_start]
            if not line_prefix.strip() and clean[end_pos : end_pos + 2] in (". ", ") "):
                continue
        subj, trl = context_for(m_start)
        si_val = val * scale
        occupied.append((m_start, tail_end))
        results.append(
            ParsedQuantity(
                text=clean[m_start:tail_end].strip(),
                shown_number=token,
                value=val,
                si_value=si_val,
                unit=unit_txt,
                dim=dim,
                percent=pct,
                has_unit=has_u,
                abstract_unit=abs_u,
                count_noun=noun,
                is_integer=("." not in token and ten is None),
                subject=subj,
                trial=trl,
                span=(m_start, tail_end),
            )
        )

    results.sort(key=lambda q: q.span[0])
    return results


def _scalar_matches(shown: str, cand_val: float, ref_val: float, *, rel_tol: float = 0.006) -> bool:
    raw = shown.lstrip("+-").replace(",", "")
    places = len(raw.partition(".")[2])
    half_ulp = 0.51 * (10.0**-places) if ("." in raw or abs(cand_val) >= 10) else 0.0
    if abs(cand_val) > 1e-12 and abs(ref_val) > 1e-12 and (cand_val < 0) != (ref_val < 0):
        return False
    return abs(cand_val - ref_val) <= max(
        1e-9 * max(1.0, abs(ref_val)), rel_tol * abs(ref_val)
    ) or (places > 0 and _digits(raw) >= 2 and abs(cand_val - ref_val) <= half_ulp)


def _si_matches(cand: ParsedQuantity, ref: ParsedQuantity, *, rel_tol: float = 0.006) -> bool:
    if abs(cand.si_value) > 1e-12 and abs(ref.si_value) > 1e-12:
        if (cand.si_value < 0) != (ref.si_value < 0):
            return False
    scale = abs(cand.si_value / cand.value) if cand.value else 1.0
    raw = cand.shown_number.lstrip("+-").replace(",", "")
    places = len(raw.partition(".")[2])
    half_si = (0.51 * (10.0**-places) * scale) if places > 0 else 0.0
    tol = max(1e-9 * max(1.0, abs(ref.si_value)), rel_tol * abs(ref.si_value), half_si)
    if abs(cand.si_value - ref.si_value) > tol:
        return False
    if cand.is_interval or ref.is_interval:
        if not (cand.is_interval and ref.is_interval):
            return False
        assert cand.upper_si is not None and ref.upper_si is not None
        assert cand.upper_value is not None
        if abs(cand.upper_si) > 1e-12 and abs(ref.upper_si) > 1e-12:
            if (cand.upper_si < 0) != (ref.upper_si < 0):
                return False
        u_raw = cand.upper_shown.lstrip("+-").replace(",", "")
        u_places = len(u_raw.partition(".")[2])
        u_scale = abs(cand.upper_si / cand.upper_value) if cand.upper_value else scale
        u_half = (0.51 * (10.0**-u_places) * u_scale) if u_places > 0 else 0.0
        u_tol = max(1e-9 * max(1.0, abs(ref.upper_si)), rel_tol * abs(ref.upper_si), u_half)
        return abs(cand.upper_si - ref.upper_si) <= u_tol
    return True


def _valid_constant(q: ParsedQuantity, clause_text: str) -> str:
    """Return constant name only if value AND attached unit/context are scientifically valid."""
    if q.is_interval or q.count_noun:
        return ""
    v = abs(q.value)
    if q.value < 0:
        return ""
    if q.has_unit and "/" in q.unit and _same_dim(q.dim, NONE) and abs(q.si_value - 1) < 1e-9:
        # "1000 m/km" equals one by definition. "900 m/km" does not and stays unsupported.
        return "exact unit conversion"
    if any(abs(v - g) < 1e-9 for g in CONSTANTS["standard gravity"]):
        if q.has_unit and _same_dim(q.dim, _dim(1, 0, -2)):
            return "standard gravity"
        return ""
    if any(abs(v - p) < 1e-9 for p in (1.96, 1.645, 2.576, 2.58, 1.28, 2.77)):
        if not q.has_unit and not q.percent:
            return "statistical quantile/MDC factor"
        return ""
    if any(abs(v - r) < 1e-9 for r in (*CONSTANTS["square root of two"], *CONSTANTS["pi"])):
        if not q.has_unit and not q.percent:
            return "mathematical constant"
        return ""
    if any(abs(v - p) < 1e-9 for p in (95.0, 90.0, 99.0, 5.0)):
        if q.percent or (not q.has_unit and _PROBABILITY_CONTEXT.search(clause_text)):
            return "conventional confidence/alpha level"
        return ""
    if any(abs(v - p) < 1e-9 for p in (0.05, 0.01, 0.001, 0.10, 0.80)):
        if not q.has_unit and not q.percent and _PROBABILITY_CONTEXT.search(clause_text):
            return "conventional probability threshold"
        return ""
    if any(abs(v - o) < 1e-9 for o in CONSTANTS["oxygen fraction of dry air"]):
        if (q.percent and v > 1) or (not q.has_unit and not q.percent and v < 1):
            return "oxygen fraction of dry air"
    return ""


def _match_against_pool(
    q: ParsedQuantity,
    pool: Sequence[tuple[ParsedQuantity, str]],
    *,
    evidence_modalities: frozenset[str],
) -> tuple[str, str, str]:
    """Match ``q`` against verified pool; detect unit, sign, interval, subject, or trial swaps."""
    # First pass: exact valid match (including equivalent SI unit conversions & proportion<->%)
    for ref, ref_origin in pool:
        # Proportion <-> percent conversion for dimensionless ratios
        if (
            not q.is_interval
            and not ref.is_interval
            and not q.has_unit
            and not ref.has_unit
            and q.percent != ref.percent
            and _scalar_matches(q.shown_number, q.si_value, ref.si_value)
        ):
            if q.subject and ref.subject and q.subject != ref.subject:
                continue
            if q.trial and ref.trial and q.trial != ref.trial:
                continue
            return ref_origin, "VERIFIED_CORRECT", f"matches {ref.text}"

        if q.has_unit != ref.has_unit:
            continue
        if q.has_unit and not _same_dim(q.dim, ref.dim):
            continue
        if q.abstract_unit and ref.abstract_unit and q.abstract_unit != ref.abstract_unit:
            continue
        if q.count_noun and ref.count_noun and q.count_noun != ref.count_noun:
            continue
        if not _si_matches(q, ref):
            continue
        # Value, sign, interval bounds, and dimensions agree! Now check subject & trial scope.
        if q.subject and ref.subject and q.subject != ref.subject:
            continue
        if (
            q.subject in _MODALITIES
            and evidence_modalities
            and q.subject not in evidence_modalities
        ):
            return (
                "subject_mismatch",
                "INCORRECT",
                f"{q.text} attributed to {q.subject}, source modality is "
                f"{sorted(evidence_modalities)}",
            )
        if q.trial and ref.trial and q.trial != ref.trial:
            continue
        return ref_origin, "VERIFIED_CORRECT", f"matches {ref.text}"

    # Second pass: check whether ``q`` is a corrupted mutation of a known quantity in ``pool``!
    for ref, _ in pool:
        # 1. Interval corruption (one bound matches, other bound or sign altered)
        if q.is_interval and ref.is_interval and (not q.has_unit or _same_dim(q.dim, ref.dim)):
            assert q.upper_value is not None and ref.upper_value is not None
            low_same = (
                abs(q.value - ref.value) <= 1e-6 or abs(abs(q.value) - abs(ref.value)) <= 1e-6
            )
            high_same = (
                abs(q.upper_value - ref.upper_value) <= 1e-6
                or abs(abs(q.upper_value) - abs(ref.upper_value)) <= 1e-6
            )
            if low_same or high_same:
                return (
                    "interval_mismatch",
                    "INCORRECT",
                    f"interval {q.text!r} corrupts source interval {ref.text!r}",
                )

        # 2. Subject or trial swap on an otherwise identical quantity
        same_unit = (q.has_unit == ref.has_unit) and (not q.has_unit or _same_dim(q.dim, ref.dim))
        if same_unit and _si_matches(q, ref):
            if q.subject and ref.subject and q.subject != ref.subject:
                return (
                    "subject_mismatch",
                    "INCORRECT",
                    f"{q.text!r} assigned to {q.subject}, but belongs to {ref.subject}",
                )
            if q.trial and ref.trial and q.trial != ref.trial:
                return (
                    "trial_mismatch",
                    "INCORRECT",
                    f"{q.text!r} assigned to {q.trial}, but belongs to {ref.trial}",
                )

        # 3. Sign reversal on same unit/dimension ("-2.5 m/s" vs "2.5 m/s", "-10 ms" vs "+10 ms")
        if (
            not q.is_interval
            and not ref.is_interval
            and same_unit
            and abs(q.si_value) > 1e-12
            and (q.si_value < 0) != (ref.si_value < 0)
            and abs(abs(q.si_value) - abs(ref.si_value)) <= max(1e-9, 0.006 * abs(ref.si_value))
        ):
            return (
                "sign_mismatch",
                "INCORRECT",
                f"{q.text!r} reverses sign of {ref.text!r}",
            )

        # 4. Unit/dimension transmutation on matching printed magnitude ("304 s" -> "304 J")
        if q.is_interval and ref.is_interval:
            assert q.upper_value is not None and ref.upper_value is not None
            raw_match = (
                abs(q.value - ref.value) <= 1e-6 and abs(q.upper_value - ref.upper_value) <= 1e-6
            )
        elif not q.is_interval and not ref.is_interval:
            raw_match = abs(q.value) >= 1.0 and abs(q.value - ref.value) <= 1e-6
        else:
            raw_match = False
        if raw_match and q.has_unit and ref.has_unit and not _same_dim(q.dim, ref.dim):
            return (
                "unit_mismatch",
                "INCORRECT",
                f"{q.text!r} changes unit/dimension of {ref.text!r}",
            )

    return "unsupported", "UNVERIFIABLE", f"no verified provenance for {q.text!r}"


def verify_numerical_provenance(
    answer: str,
    *,
    question: str = "",
    evidence: str = "",
    trusted_inputs: Sequence[ParsedQuantity] = (),
    question_trusted: bool = False,
    allow_hypothetical_question: bool = False,
) -> ProvenanceReport:
    """Verify signed, unit-aware, interval-aware, and subject/trial-scoped provenance.

    * Generated questions (``question_trusted=False``) NEVER mint their own ground truth.
    * Unsupported integers, fabricated operands, and missing units fail closed (``UNVERIFIABLE``).
    * False equations, wrong dimensions, reversed signs, corrupted intervals, and swapped
      subjects/trials fail as ``INCORRECT``.
    """
    evidence_qs = extract_quantities(evidence) if evidence else []
    clean_ev = plain(evidence) if evidence else ""
    ev_modalities = frozenset(
        name for name, pat in _SUBJECT_PATTERNS if name in _MODALITIES and pat.search(clean_ev)
    )

    pool: list[tuple[ParsedQuantity, str]] = [
        *((q, "sourced") for q in evidence_qs),
        *((q, "trusted_input") for q in trusted_inputs),
    ]
    # Also decompose intervals into individual signed bounds for valid subtractions/widths,
    # while keeping the full interval in pool so altered intervals are caught.
    interval_bounds: list[tuple[ParsedQuantity, str]] = []
    for q, orig in list(pool):
        if q.is_interval and q.upper_value is not None and q.upper_si is not None:
            low_q = replace(
                q,
                text=f"{q.shown_number} {q.unit}".strip(),
                is_interval=False,
                upper_shown="",
                upper_value=None,
                upper_si=None,
            )
            high_q = replace(
                q,
                text=f"{q.upper_shown} {q.unit}".strip(),
                shown_number=q.upper_shown,
                value=q.upper_value,
                si_value=q.upper_si,
                is_interval=False,
                upper_shown="",
                upper_value=None,
                upper_si=None,
            )
            interval_bounds.extend(((low_q, orig), (high_q, orig)))

    errors: list[str] = []
    unverifiable: list[str] = []
    q_findings: list[ProvenanceFinding] = []

    clean_q = plain(question) if question else ""
    if question:
        if not question_trusted:
            for eq in equations_strict(question):
                if not eq.holds:
                    errors.append(f"question_equation: {eq.text} ({eq.reason})")
        for qq in extract_quantities(question):
            if question_trusted:
                pool.append((qq, "question_trusted"))
                q_findings.append(ProvenanceFinding(qq, "question_trusted", "VERIFIED_CORRECT"))
                continue
            orig, st, detail = _match_against_pool(
                qq, [*pool, *interval_bounds], evidence_modalities=ev_modalities
            )
            if st == "VERIFIED_CORRECT":
                pool.append((qq, "question_verified"))
                q_findings.append(
                    ProvenanceFinding(qq, "question_verified", "VERIFIED_CORRECT", detail)
                )
            elif st == "INCORRECT":
                errors.append(f"question_{orig}: {detail}")
                q_findings.append(ProvenanceFinding(qq, orig, "INCORRECT", detail))
            elif const_name := _valid_constant(qq, clean_q):
                pool.append((qq, "constant"))
                q_findings.append(ProvenanceFinding(qq, "constant", "VERIFIED_CORRECT", const_name))
            elif allow_hypothetical_question and _SUPPOSED.search(clean_q):
                pool.append((qq, "hypothetical"))
                q_findings.append(
                    ProvenanceFinding(qq, "hypothetical", "VERIFIED_CORRECT", "explicit_suppose")
                )
            else:
                unverifiable.append(f"question_unverified: {qq.text}")
                q_findings.append(
                    ProvenanceFinding(qq, "question_unverified", "UNVERIFIABLE", detail)
                )

    # Evaluate strict equations in answer and admit RHS only if equation holds AND LHS is grounded
    ans_equations = tuple(equations_strict(answer))
    clean_ans = _strict_plain(answer)
    formula_scalars = frozenset({0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 60.0, 100.0, 1000.0, 3600.0})

    for eq in ans_equations:
        if not eq.holds:
            errors.append(f"invalid_equation: {eq.text} ({eq.reason})")
            continue
        lhs_str, _, rhs_str = eq.text.partition("=")
        lhs_qs = extract_quantities(lhs_str)
        rhs_qs = extract_quantities(rhs_str)
        has_grounded_input = False
        ungrounded_lhs: list[str] = []
        for lq in lhs_qs:
            _, st, _ = _match_against_pool(
                lq, [*pool, *interval_bounds], evidence_modalities=ev_modalities
            )
            if st == "VERIFIED_CORRECT":
                has_grounded_input = True
            elif _valid_constant(lq, lhs_str):
                continue
            elif (
                not lq.has_unit
                and not lq.count_noun
                and not lq.percent
                and abs(lq.value) in formula_scalars
            ):
                continue
            else:
                ungrounded_lhs.append(lq.text)
        if ungrounded_lhs or not (has_grounded_input or not lhs_qs):
            reason_txt = ", ".join(ungrounded_lhs) if ungrounded_lhs else eq.text
            unverifiable.append(f"fabricated_operands: {reason_txt} in {eq.text}")
        else:
            for rq in rhs_qs:
                pool.append((rq, "derived"))

    # Check global modality swap when evidence specifies a distinct exercise modality
    ans_modalities = frozenset(
        name for name, pat in _SUBJECT_PATTERNS if name in _MODALITIES and pat.search(clean_ans)
    )
    if ev_modalities and ans_modalities and not (ans_modalities <= ev_modalities):
        rogue = sorted(ans_modalities - ev_modalities)
        errors.append(
            f"subject_modality_mismatch: answer claims {rogue}, "
            f"evidence specifies {sorted(ev_modalities)}"
        )

    ans_findings: list[ProvenanceFinding] = []
    for aq in extract_quantities(answer):
        orig, st, detail = _match_against_pool(
            aq, [*pool, *interval_bounds], evidence_modalities=ev_modalities
        )
        if st == "VERIFIED_CORRECT":
            ans_findings.append(ProvenanceFinding(aq, orig, "VERIFIED_CORRECT", detail))
            continue
        if st == "INCORRECT":
            errors.append(f"{orig}: {detail}")
            ans_findings.append(ProvenanceFinding(aq, orig, "INCORRECT", detail))
            continue
        # Check clause-local constant validity
        c_lo = max(0, aq.span[0] - 40)
        c_hi = min(len(clean_ans), aq.span[1] + 40)
        if const_name := _valid_constant(aq, clean_ans[c_lo:c_hi]):
            ans_findings.append(ProvenanceFinding(aq, "constant", "VERIFIED_CORRECT", const_name))
            continue
        # Check if part of a scalar factor inside a verified equation
        in_verified_eq = any(
            eq.holds
            and not aq.has_unit
            and not aq.count_noun
            and abs(aq.value) in formula_scalars
            and aq.shown_number in eq.text.partition("=")[0]
            for eq in ans_equations
        )
        if in_verified_eq:
            ans_findings.append(
                ProvenanceFinding(
                    aq, "formula_scalar", "VERIFIED_CORRECT", "verified equation factor"
                )
            )
            continue
        unverifiable.append(f"unsupported_quantity: {aq.text}")
        ans_findings.append(ProvenanceFinding(aq, "unsupported", "UNVERIFIABLE", detail))

    overall = "INCORRECT" if errors else ("UNVERIFIABLE" if unverifiable else "VERIFIED_CORRECT")
    return ProvenanceReport(
        status=overall,
        question_findings=tuple(q_findings),
        answer_findings=tuple(ans_findings),
        equations=ans_equations,
        errors=tuple(errors),
        unverifiable=tuple(unverifiable),
    )
