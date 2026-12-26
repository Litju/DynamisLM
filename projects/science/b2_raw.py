"""Deterministic, private raw-text preparation from rights-screened RES-1029 JATS."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import stat
import sys
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from importlib import import_module
from pathlib import Path
from typing import Any

from projects.science import b2_corpus

TOKENIZER_SHA256 = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
REQUIRED_EXCLUDED = frozenset(
    {"PMC10115716", "PMC11127892", "PMC12640931", "PMC13364619", "PMC5112263", "PMC9322915"}
)
SKIP = b2_corpus.JATS_SKIP
DOMAIN_FAMILIES = {
    "modelling_training": {"modelling", "training_load_response", "injury_prediction"},
    "football_field": {
        "change_of_direction",
        "field_fitness_testing",
        "match_demands",
        "repeated_sprint",
        "sprint_performance",
        "sprint_training",
    },
    "exercise_physiology": {
        "energy_systems",
        "exercise_biochemistry",
        "fatigue",
        "nutrition_health",
    },
    "signal_processing": {"emg_biomechanics", "signal_processing"},
    "statistics_methods": {"meta_analysis_methods", "training_studies_methods"},
    "neuromuscular": {"neuromuscular_monitoring", "emg_biomechanics", "muscle_tendon_mechanics"},
    "strength_power": {"force_velocity", "jump_testing", "plyometric_training", "strength_testing"},
    "measurement": {"measurement_methods", "reliability_validity"},
    "biomechanics": {"emg_biomechanics", "muscle_mechanics", "running_biomechanics"},
}
UNSUPPORTED = {
    "table-wrap",
    "fig",
    "disp-formula",
    "inline-formula",
    "list",
    "boxed-text",
    "disp-quote",
    "supplementary-material",
    "inline-graphic",
    "media",
    "object",
}
INLINE = {
    "p",
    "italic",
    "bold",
    "underline",
    "overline",
    "sup",
    "sub",
    "xref",
    "ext-link",
    "named-content",
    "sc",
    "monospace",
    "email",
    "uri",
    "break",
    "string-name",
    "styled-content",
}


def _text(node: ET.Element) -> str:
    return re.sub(r"\s+", " ", "".join(node.itertext())).strip()


def passages(xml: bytes, pmcid: str) -> list[tuple[str, str, str]]:
    """Return (structural path, section, text) for abstract and body paragraphs only."""
    root = ET.fromstring(xml.lstrip())
    meta = root.find(".//article-meta")
    if meta is None:
        raise b2_corpus.CorpusError(f"{pmcid}: no article metadata")
    out: list[tuple[str, str, str]] = []

    def walk(sec: ET.Element, path: str, heading: str) -> None:
        title_node = sec.find("title")
        title = _text(title_node) if title_node is not None else ""
        if title and SKIP.search(title):
            return
        section = " / ".join(x for x in (heading, title) if x)
        paragraph = 0
        child_section = 0
        for child in sec:
            if child.tag == "p":
                # Quarantine the whole paragraph when an unsupported block is nested in it.
                value = _text(child) if _supported_paragraph(child) else ""
                paragraph += 1
                if value:
                    out.append((f"{path}/p{paragraph}", section, value))
            elif child.tag == "sec":
                child_section += 1
                walk(
                    child,
                    f"{path}/sec{child_section}",
                    section,
                )

    abstract = meta.find("abstract")
    if abstract is not None:
        walk(abstract, "abstract", "Abstract")
    body = root.find("body")
    if body is not None:
        walk(body, "body", "")
    return out


def _supported_paragraph(paragraph: ET.Element) -> bool:
    return all(node.tag in INLINE and node.tag not in UNSUPPORTED for node in paragraph.iter())


# ---------------------------------------------------------------- versioned JATS v2 extraction

_THIRD_PARTY_RIGHTS = re.compile(
    r"all rights reserved|reproduced with permission|reprinted with permission"
    r"|adapted with permission|courtesy of|copyright\s*\u00a9.*(?:elsevier|wiley|ieee|acm)"
    r"|cc[- ]by[- ]nc|non[- ]?commercial|no[- ]?derivatives|cc[- ]by[- ]nd",
    re.IGNORECASE,
)
_METHODS_HEADING = re.compile(
    r"\b(?:methods?|methodology|materials?|participants?|subjects?|protocol|procedures?"
    r"|measurements?|instrumentation|data\s+(?:collection|processing|analysis)|statistical)\b",
    re.IGNORECASE,
)
_MEASUREMENT_DEF = re.compile(
    r"(?:\b[A-Z][A-Za-z0-9_-]{1,12}\s*\([^()\n]{3,60}\)"
    r"|[^.;]{0,50}\([A-Z][A-Za-z0-9_/-]{1,10}\)"
    r"|\bsampled\s+at\s+\d+(?:\.\d+)?\s*Hz\b"
    r"|\bmeasured\s+(?:using|with|via|in)\s+[^.;,]{3,60})",
)
_HARD_QUARANTINE_TAGS = frozenset(
    {
        "fig",
        "boxed-text",
        "disp-quote",
        "supplementary-material",
        "inline-graphic",
        "media",
        "object",
    }
)


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _has_restricted_rights(node: ET.Element, article_license: str | None = None) -> str:
    """Return non-empty reason when an element carries its own restricted or third-party notice."""
    for perm in node.findall(".//permissions") + (
        [node] if _local_tag(node.tag) == "permissions" else []
    ):
        perm_text = _text(perm)
        if _THIRD_PARTY_RIGHTS.search(perm_text):
            return "third_party_or_restricted_permissions"
        lic_nodes = perm.findall(".//license")
        for lic in lic_nodes:
            href = ""
            for attr_name, attr_val in lic.attrib.items():
                if attr_name.endswith("href"):
                    href = str(attr_val).strip()
            norm = re.sub(r"^http://", "https://", href)
            if norm and norm not in b2_corpus.APPROVED_LICENCES:
                return f"unapproved_element_license:{norm}"
            if article_license and norm and norm != article_license:
                if norm not in b2_corpus.APPROVED_LICENCES:
                    return f"mismatched_element_license:{norm}"
    caption_or_foot = " ".join(
        _text(sub)
        for sub in node
        if _local_tag(sub.tag) in {"caption", "table-wrap-foot", "attrib"}
    )
    if _THIRD_PARTY_RIGHTS.search(caption_or_foot):
        return "third_party_credit_in_caption_or_footnote"
    return ""


def _clean_tex(tex: str) -> str:
    body = tex.strip()
    if "\\begin{document}" in body:
        body = body.split("\\begin{document}", 1)[1]
    if "\\end{document}" in body:
        body = body.split("\\end{document}", 1)[0]
    body = re.sub(r"\\documentclass(?:\[[^\]]*\])?\{[^{}]*\}", "", body)
    body = re.sub(r"\\usepackage(?:\[[^\]]*\])?\{[^{}]*\}", "", body)
    body = re.sub(r"\\setlength\{[^{}]*\}\{[^{}]*\}", "", body)
    body = re.sub(r"\s+", " ", body).strip()
    body = body.strip("$").strip()
    if body.startswith("\\(") and body.endswith("\\)"):
        body = body[2:-2].strip()
    if body.startswith("\\[") and body.endswith("\\]"):
        body = body[2:-2].strip()
    return f"${body}$" if body else ""


def _render_mathml(node: ET.Element) -> str:
    tag = _local_tag(node.tag)
    children = list(node)
    if tag in {"mi", "mn", "mo", "mtext", "ms"}:
        return ("".join(node.itertext())).strip()
    if tag == "msup" and len(children) == 2:
        return f"{_render_mathml(children[0])}^({_render_mathml(children[1])})"
    if tag == "msub" and len(children) == 2:
        return f"{_render_mathml(children[0])}_{_render_mathml(children[1])}"
    if tag == "msubsup" and len(children) == 3:
        base, sub, sup = (_render_mathml(c) for c in children)
        return f"{base}_{sub}^({sup})"
    if tag == "mfrac" and len(children) == 2:
        return f"(({_render_mathml(children[0])})/({_render_mathml(children[1])}))"
    if tag == "msqrt":
        inner = " ".join(filter(None, (_render_mathml(c) for c in children)))
        return f"sqrt({inner})"
    parts = [p for p in (_render_mathml(c) for c in children) if p]
    if parts:
        joined = " ".join(parts)
        return f"({joined})" if tag == "mfenced" else joined
    return (node.text or "").strip()


def _render_formula(node: ET.Element) -> str:
    label_text = ""
    for child in node:
        if _local_tag(child.tag) == "label":
            label_text = _text(child)
    for sub in node.iter():
        if _local_tag(sub.tag) == "tex-math" and (sub.text or "").strip():
            rendered = _clean_tex("".join(sub.itertext()))
            if rendered:
                return f"{rendered} {label_text}".strip() if label_text else rendered
    for sub in node.iter():
        if _local_tag(sub.tag) == "math":
            mml = re.sub(r"\s+", " ", _render_mathml(sub)).strip()
            if mml:
                wrapped = f"${mml}$"
                return f"{wrapped} {label_text}".strip() if label_text else wrapped
    # Plain-text fallback excluding graphic/label children
    pieces: list[str] = []
    if node.text and node.text.strip():
        pieces.append(node.text.strip())
    for child in node:
        ctag = _local_tag(child.tag)
        if ctag in {"label", "graphic", "inline-graphic", "alternatives"}:
            if ctag == "alternatives":
                for alt in child:
                    if _local_tag(alt.tag) not in {"graphic", "inline-graphic"}:
                        txt = _text(alt)
                        if txt:
                            pieces.append(txt)
                            break
        else:
            txt = _text(child)
            if txt:
                pieces.append(txt)
        if child.tail and child.tail.strip():
            pieces.append(child.tail.strip())
    fallback = re.sub(r"\s+", " ", " ".join(pieces)).strip()
    if not fallback:
        return ""
    return f"{fallback} {label_text}".strip() if label_text else fallback


def _render_list(node: ET.Element) -> str:
    list_type = (node.get("list-type") or "").lower()
    ordered = list_type in {
        "order",
        "ordered",
        "number",
        "alpha-lower",
        "alpha-upper",
        "roman-lower",
    }
    items: list[str] = []
    for idx, item in enumerate(node.findall("list-item"), 1):
        ok, rendered = _render_rich_inline(item)
        if not ok:
            return ""
        clean_item = re.sub(r"\s+", " ", rendered).strip()
        if clean_item:
            prefix = f"{idx}." if ordered else "-"
            items.append(f"{prefix} {clean_item}")
    return "\n".join(items)


def _render_table(node: ET.Element) -> tuple[str, list[str]]:
    label_node = node.find("label")
    label = _text(label_node) if label_node is not None else ""
    caption_node = node.find("caption")
    caption = _text(caption_node) if caption_node is not None else ""
    headers: list[str] = []
    body_rows: list[str] = []

    table = node.find(".//table")
    if table is None:
        return "", []

    thead = table.find("thead")
    if thead is not None:
        for tr in thead.findall("tr"):
            cells = [_text(cell) for cell in tr if _local_tag(cell.tag) in {"th", "td"}]
            if any(cells):
                if not headers:
                    headers = cells
                else:
                    headers = [
                        f"{h} / {c}".strip(" /")
                        for h, c in zip(
                            headers + [""] * max(0, len(cells) - len(headers)),
                            cells + [""] * max(0, len(headers) - len(cells)),
                            strict=True,
                        )
                    ]

    row_containers = table.findall("tbody") or [table]
    for container in row_containers:
        for tr in container.findall("tr"):
            tag_names = [_local_tag(c.tag) for c in tr if _local_tag(c.tag) in {"th", "td"}]
            cells = [_text(c) for c in tr if _local_tag(c.tag) in {"th", "td"}]
            if not any(cells):
                continue
            if not headers and tag_names and all(t == "th" for t in tag_names):
                headers = cells
                continue
            body_rows.append("| " + " | ".join(cells) + " |")

    if not headers and not body_rows:
        return "", []

    lines: list[str] = []
    heading_line = " — ".join(x for x in (label, caption) if x)
    if heading_line:
        lines.append(heading_line)
    if headers:
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join("---" for _ in headers) + " |")
    lines.extend(body_rows)

    foot_texts = [_text(foot) for foot in node.findall("table-wrap-foot") if _text(foot)]
    if foot_texts:
        lines.append("Notes: " + " ".join(foot_texts))
    return "\n".join(lines), headers


def _render_rich_inline(
    element: ET.Element, *, article_license: str | None = None
) -> tuple[bool, str]:
    """Render inline/display math and lists inside prose; quarantine unsafe blocks."""
    parts: list[str] = []
    if element.text:
        parts.append(element.text)
    for child in element:
        ctag = _local_tag(child.tag)
        if ctag in _HARD_QUARANTINE_TAGS or _has_restricted_rights(child, article_license):
            return False, ""
        if ctag in {"inline-formula", "disp-formula"}:
            rendered = _render_formula(child)
            if not rendered:
                return False, ""
            parts.append(f" {rendered} ")
        elif ctag == "list":
            rendered_list = _render_list(child)
            if not rendered_list:
                return False, ""
            parts.append(f"\n{rendered_list}\n")
        elif ctag == "table-wrap":
            # Block tables nested inside <p> are extracted separately as table passages,
            # while surrounding paragraph text stays coherent if safe.
            pass
        elif ctag in INLINE or ctag in {
            "p",
            "label",
            "title",
            "def-list",
            "def-item",
            "term",
            "def",
        }:
            ok, sub = _render_rich_inline(child, article_license=article_license)
            if not ok:
                return False, ""
            parts.append(sub)
        else:
            return False, ""
        if child.tail:
            parts.append(child.tail)
    raw = "".join(parts)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw.splitlines()]
    cleaned = "\n".join(ln for ln in lines if ln)
    return True, cleaned


def _extract_definitions(text: str) -> list[str]:
    found: list[str] = []
    for match in _MEASUREMENT_DEF.finditer(text):
        snippet = re.sub(r"\s+", " ", match[0]).strip(" ,;:")
        if 5 <= len(snippet) <= 90 and snippet not in found:
            found.append(snippet)
    return found[:8]


def passages_v2(
    xml: bytes,
    pmcid: str,
    *,
    effective_license_uri: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Version 2 JATS extractor preserving formulas, tables+headers, lists, context, and rights.

    Returns ``(records, quarantined)`` without altering historical ``passages()`` v1 behavior.
    """
    root = ET.fromstring(xml.lstrip())
    meta = root.find(".//article-meta")
    if meta is None:
        raise b2_corpus.CorpusError(f"{pmcid}: no article metadata")
    doi, pmid = b2_corpus.article_ids(xml)

    if effective_license_uri is not None:
        norm_lic = re.sub(r"^http://", "https://", effective_license_uri)
        if norm_lic not in b2_corpus.APPROVED_LICENCES:
            raise b2_corpus.CorpusError(f"{pmcid}: unapproved effective license {norm_lic!r}")
    else:
        norm_lic = None

    records: list[dict[str, Any]] = []
    quarantined: list[dict[str, str]] = []

    def emit(
        anchor: str,
        section: str,
        kind: str,
        text: str,
        *,
        has_formula: bool = False,
        table_headers: list[str] | None = None,
        context_anchor: str = "",
    ) -> None:
        if not text.strip():
            return
        records.append(
            {
                "source": pmcid,
                "doi": doi,
                "pmid": pmid,
                "license_uri": norm_lic,
                "anchor": anchor,
                "section": section,
                "kind": kind,
                "text": text,
                "has_formula": has_formula,
                "table_headers": list(table_headers or ()),
                "is_methods_context": bool(_METHODS_HEADING.search(section)),
                "measurement_definitions": _extract_definitions(text),
                "context_anchor": context_anchor,
            }
        )

    def walk(sec: ET.Element, path: str, heading: str) -> None:
        title_node = sec.find("title")
        title = _text(title_node) if title_node is not None else ""
        if title and SKIP.search(title):
            return
        if reason := _has_restricted_rights(sec, norm_lic):
            quarantined.append({"anchor": path, "tag": _local_tag(sec.tag), "reason": reason})
            return
        section = " / ".join(x for x in (heading, title) if x)
        counts: collections.Counter[str] = collections.Counter()
        last_prose_anchor = ""

        for child in sec:
            ctag = _local_tag(child.tag)
            if ctag == "title":
                continue
            if ctag == "sec":
                counts["sec"] += 1
                walk(child, f"{path}/sec{counts['sec']}", section)
                continue
            if reason := _has_restricted_rights(child, norm_lic):
                counts[ctag] += 1
                quarantined.append(
                    {"anchor": f"{path}/{ctag}{counts[ctag]}", "tag": ctag, "reason": reason}
                )
                continue
            if ctag == "p":
                counts["p"] += 1
                p_anchor = f"{path}/p{counts['p']}"
                # Emit any nested <table-wrap> inside <p> cleanly with its own table anchor
                nested_tables = [sub for sub in child if _local_tag(sub.tag) == "table-wrap"]
                for t_idx, tbl in enumerate(nested_tables, 1):
                    t_anchor = f"{p_anchor}/table{t_idx}"
                    if t_reason := _has_restricted_rights(tbl, norm_lic):
                        quarantined.append(
                            {"anchor": t_anchor, "tag": "table-wrap", "reason": t_reason}
                        )
                    else:
                        rendered_tbl, hdrs = _render_table(tbl)
                        if rendered_tbl:
                            emit(
                                t_anchor,
                                section,
                                "table",
                                rendered_tbl,
                                table_headers=hdrs,
                                context_anchor=p_anchor,
                            )
                has_math = any(
                    _local_tag(sub.tag) in {"inline-formula", "disp-formula"}
                    for sub in child.iter()
                )
                ok, text_val = _render_rich_inline(child, article_license=norm_lic)
                if ok and text_val:
                    emit(p_anchor, section, "paragraph", text_val, has_formula=has_math)
                    last_prose_anchor = p_anchor
                elif not ok:
                    quarantined.append(
                        {
                            "anchor": p_anchor,
                            "tag": "p",
                            "reason": "unsupported_or_restricted_inline",
                        }
                    )
            elif ctag == "disp-formula":
                counts["formula"] += 1
                f_anchor = f"{path}/formula{counts['formula']}"
                rendered_eq = _render_formula(child)
                if rendered_eq:
                    emit(
                        f_anchor,
                        section,
                        "disp_formula",
                        rendered_eq,
                        has_formula=True,
                        context_anchor=last_prose_anchor,
                    )
                else:
                    quarantined.append(
                        {"anchor": f_anchor, "tag": "disp-formula", "reason": "unreadable_formula"}
                    )
            elif ctag == "table-wrap":
                counts["table"] += 1
                t_anchor = f"{path}/table{counts['table']}"
                rendered_tbl, hdrs = _render_table(child)
                if rendered_tbl:
                    emit(
                        t_anchor,
                        section,
                        "table",
                        rendered_tbl,
                        table_headers=hdrs,
                        context_anchor=last_prose_anchor,
                    )
                else:
                    quarantined.append(
                        {
                            "anchor": t_anchor,
                            "tag": "table-wrap",
                            "reason": "empty_or_graphic_table",
                        }
                    )
            elif ctag == "list":
                counts["list"] += 1
                l_anchor = f"{path}/list{counts['list']}"
                rendered_lst = _render_list(child)
                if rendered_lst:
                    emit(
                        l_anchor,
                        section,
                        "list",
                        rendered_lst,
                        has_formula=("$" in rendered_lst),
                        context_anchor=last_prose_anchor,
                    )
                else:
                    quarantined.append(
                        {"anchor": l_anchor, "tag": "list", "reason": "unsupported_list_content"}
                    )
            elif ctag in _HARD_QUARANTINE_TAGS:
                counts[ctag] += 1
                quarantined.append(
                    {
                        "anchor": f"{path}/{ctag}{counts[ctag]}",
                        "tag": ctag,
                        "reason": f"omitted_{ctag}",
                    }
                )

    abstract = meta.find("abstract")
    if abstract is not None:
        walk(abstract, "abstract", "Abstract")
    body = root.find("body")
    if body is not None:
        walk(body, "body", "")
    return records, quarantined


def measure_v2_recovery(
    sources: Mapping[str, Mapping[str, Any]],
    roles: Mapping[str, str],
    store: Path,
    *,
    tokenizer: Any | None = None,
    screen: Any | None = None,
) -> dict[str, Any]:
    """Deterministically compare v1 vs v2 extracted content across eligible JATS XMLs."""
    v1_counts: collections.Counter[str] = collections.Counter()
    v2_counts: collections.Counter[str] = collections.Counter()
    v2_by_kind: collections.Counter[str] = collections.Counter()
    v1_tokens_by_role: collections.Counter[str] = collections.Counter()
    v2_tokens_by_role: collections.Counter[str] = collections.Counter()
    v2_post_screen_by_role: collections.Counter[str] = collections.Counter()
    v2_post_screen_passages: collections.Counter[str] = collections.Counter()
    formula_paragraphs = 0
    disp_formulas = 0
    tables_recovered = 0
    lists_recovered = 0
    quarantined_total = 0

    def count_toks(txt: str) -> int:
        if tokenizer is not None:
            return len(tokenizer.encode(txt).ids)
        return len(txt.split())

    for pmcid, entry in sorted(sources.items()):
        raw = (store / f"{pmcid}.xml").read_bytes()
        if b2_corpus.sha256(raw) != entry["xml_sha256"]:
            raise b2_corpus.CorpusError(f"{pmcid}: stored bytes differ from manifest")
        role = roles[pmcid]
        lic = entry.get("license_uri") or entry.get("inferred_license_uri")
        p_v1 = passages(raw, pmcid)
        p_v2, quar = passages_v2(raw, pmcid, effective_license_uri=lic)
        quarantined_total += len(quar)
        v1_counts[role] += len(p_v1)
        v2_counts[role] += len(p_v2)
        for _, _, txt in p_v1:
            v1_tokens_by_role[role] += count_toks(txt)
        for rec in p_v2:
            kind = rec["kind"]
            v2_by_kind[kind] += 1
            if kind == "paragraph" and rec["has_formula"]:
                formula_paragraphs += 1
            elif kind == "disp_formula":
                disp_formulas += 1
            elif kind == "table":
                tables_recovered += 1
            elif kind == "list":
                lists_recovered += 1
            toks = count_toks(rec["text"])
            v2_tokens_by_role[role] += toks
            if screen is None or not screen.matches(rec["text"]):
                v2_post_screen_by_role[role] += toks
                v2_post_screen_passages[role] += 1

    return {
        "schema": "RES1048-JATS-V2-RECOVERY-1",
        "sources_measured": len(sources),
        "roles": dict(collections.Counter(roles.values())),
        "v1_passages_by_role": dict(sorted(v1_counts.items())),
        "v2_passages_by_role": dict(sorted(v2_counts.items())),
        "v2_by_kind": dict(sorted(v2_by_kind.items())),
        "v2_recovered_structures": {
            "inline_formula_paragraphs": formula_paragraphs,
            "disp_formulas": disp_formulas,
            "tables_with_headers": tables_recovered,
            "lists": lists_recovered,
            "quarantined_elements": quarantined_total,
        },
        "v1_prefilter_tokens_by_role": dict(sorted(v1_tokens_by_role.items())),
        "v2_prefilter_tokens_by_role": dict(sorted(v2_tokens_by_role.items())),
        "v2_post_screen_passages_by_role": dict(sorted(v2_post_screen_passages.items())),
        "v2_post_screen_tokens_by_role": dict(sorted(v2_post_screen_by_role.items())),
    }


def validate_manifest(manifest: dict[str, Any]) -> None:
    eligible = manifest.get("eligible_sources", [])
    excluded = manifest.get("excluded_sources", [])
    if manifest.get("schema") != "RES1029-RECOVERY-SOURCES-1":
        raise b2_corpus.CorpusError("unknown recovery source manifest")
    if manifest.get("eligible_count") != len(eligible) or manifest.get("inventory_count") != (
        len(eligible) + len(excluded)
    ):
        raise b2_corpus.CorpusError("recovery manifest source counts disagree")
    eligible_ids = [entry.get("pmcid") for entry in eligible]
    excluded_ids = [entry.get("pmcid") for entry in excluded]
    if (
        len(set(eligible_ids)) != len(eligible_ids)
        or len(set(excluded_ids)) != len(excluded_ids)
        or set(eligible_ids) & set(excluded_ids)
        or any(entry.get("decision") not in {"excluded", "quarantined"} for entry in excluded)
    ):
        raise b2_corpus.CorpusError("recovery manifest eligibility or quarantine ledger is invalid")
    inventory_path = b2_corpus.DATA / "sources.json"
    inventory_bytes = inventory_path.read_bytes()
    if manifest.get("inventory_sha256") != b2_corpus.sha256(inventory_bytes):
        raise b2_corpus.CorpusError("recovery manifest differs from the committed source inventory")
    inventory = json.loads(inventory_bytes)
    expected = {entry["pmcid"]: entry for entry in inventory["sources"]}
    actual = {}
    for entry in eligible + excluded:
        clean = {
            key: value
            for key, value in entry.items()
            if key not in {"decision", "reason", "rights_note"}
        }
        actual[entry["pmcid"]] = clean
    expected = {
        pmcid: {key: value for key, value in entry.items() if key != "rights_note"}
        for pmcid, entry in expected.items()
    }
    if actual != expected or set(excluded_ids) != REQUIRED_EXCLUDED:
        raise b2_corpus.CorpusError(
            "eligible and quarantined source records differ from frozen inventory"
        )


def validate_split_assignments(
    sources: Mapping[str, Mapping[str, Any]],
    assignments: dict[str, dict[str, str]],
    components: dict[str, dict[str, Any]],
) -> tuple[dict[str, str], dict[str, str]]:
    if set(assignments) != set(sources):
        raise b2_corpus.CorpusError(
            "frozen split assignments must cover exactly the eligible sources"
        )
    split_for = {p: a["split"] for p, a in assignments.items()}
    group_for = {p: a["split_group"] for p, a in assignments.items()}
    by_family: dict[str, list[str]] = collections.defaultdict(list)
    for pmcid, source in sources.items():
        if split_for[pmcid] not in {"train", "validation"} or not group_for[pmcid]:
            raise b2_corpus.CorpusError(f"{pmcid}: invalid frozen split assignment")
        for family in source["families"]:
            by_family[family].append(pmcid)
    parent = {pmcid: pmcid for pmcid in sources}

    def find(item: str) -> str:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    for members in by_family.values():
        for member in members[1:]:
            parent[find(member)] = find(members[0])
    actual: dict[str, list[str]] = collections.defaultdict(list)
    for pmcid in sources:
        actual[find(pmcid)].append(pmcid)
    expected = {}
    for members in actual.values():
        ordered = sorted(members)
        group_id = b2_corpus.sha256(("RES-1029-RECOVERY-SPLIT-1|" + "\n".join(ordered)).encode())
        expected[group_id] = ordered
    if set(components) != set(expected) or len(expected) < 2:
        raise b2_corpus.CorpusError("declared components differ from transitive family closure")
    validation_group = min(expected, key=lambda group: (len(expected[group]), group))
    for group_id, members in expected.items():
        split = "validation" if group_id == validation_group else "train"
        item = components[group_id]
        if sorted(item["sources"]) != members or item["split"] != split:
            raise b2_corpus.CorpusError("split component membership or split is not reproducible")
        if any(group_for[p] != group_id or split_for[p] != split for p in members):
            raise b2_corpus.CorpusError("component differs from source assignments")
    return split_for, group_for


def build(
    manifest: dict[str, Any],
    store: Path,
    tokenizer_path: Path,
    *,
    screen: Any,
    assignment: tuple[dict[str, str], dict[str, str]] | None = None,
) -> tuple[dict[str, bytes], dict[str, Any]]:
    """Build the raw corpus. ``assignment`` carries a split that ``b2_split`` already checked."""
    if assignment is None:
        validate_manifest(manifest)
    tokenizer_bytes = tokenizer_path.read_bytes()
    if hashlib.sha256(tokenizer_bytes).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("tokenizer bytes differ from pinned Qwen3 tokenizer")
    tokenizer = import_module("tokenizers").Tokenizer.from_str(tokenizer_bytes.decode("utf-8"))
    checked = {
        "schema": "RES1029-SOURCES-1",
        "rights_gate": manifest["rights_gate"],
        "sources": manifest["eligible_sources"],
    }
    sources = b2_corpus.check_sources(checked)
    split_for, group_for = assignment or validate_split_assignments(
        sources,
        manifest["split_lineage"]["assignments"],
        manifest["split_lineage"]["components"],
    )
    if set(split_for) != set(sources) or set(group_for) != set(sources):
        raise b2_corpus.CorpusError("split assignment must cover exactly the eligible sources")
    splits = tuple(s for s in ("train", "validation", "screen") if s in split_for.values())
    rows: list[dict[str, Any]] = []
    extracted: list[dict[str, Any]] = []
    excludes: collections.Counter[str] = collections.Counter()
    overlap_audit: list[dict[str, Any]] = []
    for pmcid, source in sorted(sources.items()):
        raw = (store / f"{pmcid}.xml").read_bytes()
        if b2_corpus.sha256(raw) != source["xml_sha256"]:
            raise b2_corpus.CorpusError(f"{pmcid}: stored bytes differ from manifest")
        if b2_corpus.article_ids(raw) != (
            str(source["doi"]).lower() if source["doi"] else None,
            str(source["pmid"]) if source["pmid"] else None,
        ):
            raise b2_corpus.CorpusError(f"{pmcid}: DOI or PMID differs from exact JATS")
        article_meta = ET.fromstring(raw.lstrip()).find("front/article-meta")
        pmcids = (
            []
            if article_meta is None
            else [
                (node.text or "").strip().upper()
                for node in article_meta.findall("article-id")
                if node.get("pub-id-type") == "pmcid" and (node.text or "").strip()
            ]
        )
        if not pmcids or any(value != pmcid.upper() for value in pmcids):
            raise b2_corpus.CorpusError(f"{pmcid}: PMCID differs from exact JATS")
        text = b2_corpus.source_text(raw, pmcid)
        if b2_corpus.sha256(text.encode()) != source["text_sha256"]:
            raise b2_corpus.CorpusError(f"{pmcid}: extracted source differs from manifest")
        effective_licenses = manifest.get("effective_license_uris", {})
        effective_license = effective_licenses.get(pmcid, source["license_uri"])
        if source["license_uri"] is None and effective_license != source["inferred_license_uri"]:
            raise b2_corpus.CorpusError(
                f"{pmcid}: inferred licence lacks matching manifest authority"
            )
        if source["license_uri"] is not None and effective_license != source["license_uri"]:
            raise b2_corpus.CorpusError(f"{pmcid}: effective licence overrides verbatim JATS")
        if (
            not isinstance(effective_license, str)
            or re.sub(r"^http://", "https://", effective_license) not in b2_corpus.APPROVED_LICENCES
        ):
            raise b2_corpus.CorpusError(f"{pmcid}: effective licence outside approved policy")
        for ordinal, (anchor, section, passage) in enumerate(passages(raw, pmcid), 1):
            normalized = re.sub(r"\s+", " ", passage).strip().casefold()
            tokens = len(tokenizer.encode(passage).ids)
            row = {
                "id": f"{pmcid}-{ordinal:05d}",
                "source": pmcid,
                "anchor": anchor,
                "section": section,
                "title": source["title"],
                "authors": source["authors"],
                "journal": source["journal"],
                "year": source["year"],
                "doi": source["doi"],
                "license_uri": effective_license,
                "license_uri_jats": source["license_uri"],
                "license_provenance": (
                    "inferred_from_manifest" if source["license_uri"] is None else "verbatim_jats"
                ),
                "xml_sha256": source["xml_sha256"],
                "text": passage,
                "text_sha256": b2_corpus.sha256(passage.encode()),
                "words": len(passage.split()),
                "tokens": tokens,
                "split": split_for[pmcid],
                "split_group": group_for[pmcid],
                "_normal": normalized,
            }
            extracted.append(row)
            matches = screen.matches(passage)
            if matches:
                excludes["overlap"] += 1
                overlap_audit.append({"id": f"{pmcid}-{ordinal:05d}", "matches": matches})
            else:
                rows.append(row)
    groups: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        groups[row["_normal"]].append(row)
    kept: list[dict[str, Any]] = []
    for matches in groups.values():
        if len({r["split"] for r in matches}) > 1:
            excludes["cross_split_duplicate"] += len(matches)
            continue
        kept.append(min(matches, key=lambda r: r["id"]))
        excludes["duplicate"] += len(matches) - 1
    kept.sort(key=lambda r: r["id"])
    files: dict[str, bytes] = {}
    for split in splits:
        selected = [
            {k: v for k, v in r.items() if k != "_normal"} for r in kept if r["split"] == split
        ]
        files[f"raw-{split}.jsonl"] = b"".join(b2_corpus.canonical(r) + b"\n" for r in selected)
    counts = collections.Counter(r["source"] for r in kept)
    sections = collections.Counter(r["section"] for r in kept)
    token_counts = [r["tokens"] for r in kept]
    source_tokens: collections.Counter[str] = collections.Counter()
    split_tokens: collections.Counter[str] = collections.Counter()
    for row in kept:
        source_tokens[row["source"]] += row["tokens"]
        split_tokens[row["split"]] += row["tokens"]
    extracted_family_rows = collections.Counter(
        family for row in extracted for family in sources[row["source"]]["families"]
    )
    extracted_split_rows = collections.Counter(row["split"] for row in extracted)
    extracted_source_tokens: collections.Counter[str] = collections.Counter()
    extracted_family_tokens: collections.Counter[str] = collections.Counter()
    for row in extracted:
        extracted_source_tokens[row["source"]] += row["tokens"]
        for family in sources[row["source"]]["families"]:
            extracted_family_tokens[family] += row["tokens"]
    family_rows = collections.Counter(
        family for row in kept for family in sources[row["source"]]["families"]
    )
    kept_family_tokens: collections.Counter[str] = collections.Counter()
    for row in kept:
        for family in sources[row["source"]]["families"]:
            kept_family_tokens[family] += row["tokens"]
    for finding in overlap_audit:
        for match in finding["matches"]:
            excludes[
                "held_out_cue"
                if match["exclusion"].startswith("held-out-cue:")
                else "other_overlap"
            ] += 1
    shares = [count / len(kept) for count in counts.values()] if kept else []
    total_tokens = sum(token_counts)
    token_shares = (
        sorted((count / total_tokens for count in source_tokens.values()), reverse=True)
        if total_tokens
        else []
    )
    report = {
        "schema": "RES1029-RAW-1",
        "domain_tokens": {
            domain: {
                split: sum(
                    row["tokens"]
                    for row in kept
                    if row["split"] == split
                    and families.intersection(sources[row["source"]]["families"])
                )
                for split in splits
            }
            for domain, families in DOMAIN_FAMILIES.items()
        },
        "domain_families": {
            domain: sorted(families) for domain, families in DOMAIN_FAMILIES.items()
        },
        "tokenizer": {
            "repo": "Qwen/Qwen3-4B-Instruct-2507",
            "revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
            "tokenizer_json_sha256": TOKENIZER_SHA256,
        },
        "source_xml_sha256": {p: e["xml_sha256"] for p, e in sorted(sources.items())},
        "source_manifest_lineage": manifest["split_lineage"],
        "source_status_audit": manifest.get("status_audit"),
        "effective_license_uris": manifest.get("effective_license_uris", {}),
        "excluded_source_ledger": [
            {
                "pmcid": e["pmcid"],
                "decision": e["decision"],
                "reason": e["reason"],
                "xml_sha256": e["xml_sha256"],
            }
            for e in manifest["excluded_sources"]
        ],
        "split_limit": manifest["split_lineage"].get("limitation"),
        "split_groups": {
            p: {"group": group_for[p], "split": split_for[p]} for p in sorted(sources)
        },
        "counts": {
            "sources": len(counts),
            "passages": len(kept),
            **{split: sum(r["split"] == split for r in kept) for split in splits},
        },
        "by_source": dict(sorted(counts.items())),
        "by_section": dict(sorted(sections.items())),
        "by_family": dict(sorted(family_rows.items())),
        "tokens_by_source": dict(sorted(source_tokens.items())),
        "tokens_by_split": dict(sorted(split_tokens.items())),
        "tokens_by_family": dict(sorted(kept_family_tokens.items())),
        "prefilter": {
            "passages": len(extracted),
            "by_family": dict(sorted(extracted_family_rows.items())),
            "by_split": dict(sorted(extracted_split_rows.items())),
            "words_total": sum(row["words"] for row in extracted),
            "tokens_total": sum(row["tokens"] for row in extracted),
            "tokens_by_source": dict(sorted(extracted_source_tokens.items())),
            "tokens_by_family": dict(sorted(extracted_family_tokens.items())),
        },
        "coverage": {
            "families": sorted(
                {family for source in sources.values() for family in source["families"]}
            ),
            "sources_by_family": {
                family: sorted(p for p, source in sources.items() if family in source["families"])
                for family in sorted(
                    {family for source in sources.values() for family in source["families"]}
                )
            },
        },
        "concentration": {
            "largest_source_share": max(shares, default=0),
            "top_5_source_share": sum(sorted(shares, reverse=True)[:5]),
            "source_hhi": sum(share * share for share in shares),
            "largest_source_token_share": max(token_shares, default=0),
            "top_5_source_token_share": sum(token_shares[:5]),
            "source_token_hhi": sum(share * share for share in token_shares),
        },
        "lengths": {
            "words_total": sum(r["words"] for r in kept),
            "tokens_total": total_tokens,
            "document_tokens_min": min(source_tokens.values(), default=0),
            "document_tokens_max": max(source_tokens.values(), default=0),
            "tokens_min": min(token_counts, default=0),
            "tokens_max": max(token_counts, default=0),
            "tokens_mean": (sum(token_counts) / len(token_counts) if token_counts else 0),
        },
        "exclusions": dict(sorted(excludes.items())),
        "overlap_audit": overlap_audit,
        "files": {
            name: {"sha256": b2_corpus.sha256(raw), "bytes": len(raw)}
            for name, raw in sorted(files.items())
        },
    }
    return files, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--b1-evidence-root", type=Path, required=True)
    parser.add_argument("--b2-evidence-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    from dynamislm.training_data.processing import require_external

    out = require_external(args.output)
    if not out.parent.is_dir():
        raise ValueError("private output parent must already exist")
    expected_manifest = (b2_corpus.DATA / "recovery-sources.json").resolve()
    if args.manifest.resolve() != expected_manifest:
        raise ValueError("raw recovery accepts only the checked-in eligible-source manifest")
    manifest_bytes = args.manifest.read_bytes()
    manifest = json.loads(manifest_bytes)
    from projects.science.b2_recovery_screen import load_exclusions

    screen = load_exclusions(args.b1_evidence_root, args.b2_evidence_root)
    files, report = build(manifest, args.store, args.tokenizer, screen=screen)
    report["screen"] = screen.metadata
    report["source_manifest_sha256"] = b2_corpus.sha256(manifest_bytes)
    out.mkdir(mode=stat.S_IRWXU, parents=False, exist_ok=False)
    for name, content in files.items():
        path = out / name
        path.write_bytes(content)
        path.chmod(stat.S_IRUSR | stat.S_IWUSR)
    report_path = out / "report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    report_path.chmod(stat.S_IRUSR | stat.S_IWUSR)
    print(json.dumps({"counts": report["counts"], "files": report["files"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
