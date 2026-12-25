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


def _combine(left: Quantity, right: Quantity, operator: str) -> Quantity:
    loose, label = left.loose or right.loose, left.label or right.label
    if operator in "+-":
        sign = 1 if operator == "+" else -1
        if right.percent and not left.percent:
            # "200 m + 10%" and "1 - 8.8%" both scale the first term.
            return replace(
                left, raw=left.raw * (1 + sign * right.si), si=left.si * (1 + sign * right.si)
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
            )
        value = left.raw + sign * right.raw
        return Quantity(value, value, NONE, False, True, label)
    if operator == "/":
        if right.raw == 0 or right.si == 0:
            raise UnreadableError("division by zero")
        dim = tuple(a - b for a, b in zip(left.dim, right.dim, strict=True))
        return Quantity(left.raw / right.raw, left.si / right.si, dim, False, loose, label)  # type: ignore[arg-type]
    dim = tuple(a + b for a, b in zip(left.dim, right.dim, strict=True))
    hundred = left.hundred or right.hundred or 100 in (left.raw, right.raw)
    return Quantity(left.raw * right.raw, left.si * right.si, dim, False, loose, label, hundred)  # type: ignore[arg-type]


class _Parser:
    def __init__(self, text: str, at: int) -> None:
        self.text, self.at, self.operators, self.numbers = text, at, 0, 0
        self.bare: list[float] = []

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
            value = _combine(value, right, operator)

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
            value = _combine(value, right, "/" if operator == "/" else "*")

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
        return Quantity(raw, si, NONE, False, True, inner.label)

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
            return Quantity(value.raw, value.raw * unit[0], unit[1])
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
            return Quantity(value, value * unit[0], unit[1])
        if self.text[self.at : self.at + 1].isalpha():
            raise UnreadableError("symbol")
        label = re.compile(r" ([a-z]{3,})(?= *[-+*/)=\u2248])").match(self.text, self.at)
        if label and label[1] not in ("and", "from", "then", "per"):
            self.at = label.end()
            return Quantity(value, value, NONE, label=True, loose=True)
        self.bare.append(value)
        return Quantity(value, value, NONE, loose=True)


@dataclass(frozen=True, slots=True)
class Equation:
    text: str
    holds: bool
    reason: str
    # Printed numbers of the right-hand side, which a true equation derives.
    result: tuple[float, ...]


_SIGN = re.compile(r"=|\u2248")
_START = re.compile(r"[\d.(\[-]|sqrt|ln|log10|exp")


def _ending_at(text: str, end: int) -> tuple[Quantity, int, _Parser] | None:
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
        parser = _Parser(text[:end], start)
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


def _agrees(left: Quantity, right: Quantity, printed: float | None, relative: float) -> str:
    """Empty if both sides agree, otherwise the reason they do not."""

    def close(a: float, b: float, unit: float) -> bool:
        half = 0.0 if printed is None else printed * abs(unit)
        return abs(a - b) <= max(half, relative * abs(a), 1e-12)

    scale = right.si / right.raw if right.raw else 1.0
    if right.percent:
        fits = close(left.si, right.si, 0.01) or close(left.raw, right.raw, 0.01)
        fits = fits or (left.hundred and close(left.raw / 100, right.raw, 0.01))
        if left.dim != NONE and not left.loose:
            return "a quantity with a unit is stated as a percentage"
        return "" if fits else "value"
    if left.percent and right.dim == NONE and close(left.si * 100, right.raw, 1.0):
        return ""
    if left.dim == right.dim:
        return "" if close(left.si, right.si, scale) else "value"
    if left.loose or right.loose or left.label or right.label:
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


def equations(text: str) -> list[Equation]:
    """Every readable numeric equation in reading order, including each step of a chain."""
    clean, found = plain(text), []
    for sign in _SIGN.finditer(clean):
        if clean[sign.start() - 1 : sign.start()] in ("<", ">", "!"):
            continue
        try:
            left = _ending_at(clean, sign.start())
        except MismatchError:
            shown = clean[max(0, sign.start() - 60) : sign.start()].strip()
            found.append(Equation(f"{shown} =", False, "adds unlike quantities", ()))
            continue
        parser = _Parser(clean, sign.end())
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
        converts = value.dim != NONE and right.dim != NONE and not (value.loose or right.loose)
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
        reason = _agrees(value, right, printed, relative)
        # Rounded operands move a result by less than one part in a thousand of itself.
        if reason == "value" and not _agrees(value, right, printed, 0.001):
            reason = ""
        if reason and _converted(value, right, source.bare, printed, relative):
            reason = ""
        if reason == "dimension" and not source.operators:
            # "1 mmol/L = 18 mg/dL" states an equivalence, not a calculation.
            continue
        numbers = tuple(float(n.replace(",", "")) for n in _NUMBER.findall(shown))
        found.append(
            Equation(
                f"{clean[begin : sign.start()].strip()} = {shown.strip()}",
                not reason,
                reason,
                numbers,
            )
        )
    return found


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
