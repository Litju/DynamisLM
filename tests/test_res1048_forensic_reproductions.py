"""RES-1048 deterministic CPU forensic reproductions and repair-ledger integrity checks.

These tests prove on synthetic fixtures (zero empirical data, zero network, zero GPU) the exact
code-level mechanisms audited in ``docs/research/RES-1048/ROOT-CAUSE-AUDIT.md`` and mapped to
repairs ``F-01`` through ``F-14`` in ``docs/research/RES-1048/REPAIR-MAP.md``, while verifying
that ``repair-ledger.json`` stays 100% synchronized with live repository paths and AST symbols.
"""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path

from projects.reason.conversation import worker
from projects.science import (
    b2_corpus,
    b2_raw,
    benchmark,
    quantities,
    scoring,
    teacher_prompts,
    teacher_rows,
    teacher_run,
)

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = ROOT / "docs" / "research" / "RES-1048"
LEDGER_PATH = PACKAGE_DIR / "repair-ledger.json"
REQUIRED_REPORTS = (
    "ROOT-CAUSE-AUDIT.md",
    "RESEARCH-METHODOLOGY.md",
    "REPAIR-MAP.md",
    "NEXT-EXPERIMENT-PROTOCOL.md",
    "repair-ledger.json",
)


def test_f01_unit_sign_question_laundering_and_integer_blindspot() -> None:
    """Reproduce F-01: unit/sign stripping, question self-supply laundering, and integer pass."""
    passage = (
        "Twelve trained cyclists completed a supramaximal test lasting 304 s, with mean "
        "contact-timing error ranging from -10 ms to 7 ms across repeated trials."
    )
    # Teacher invents unsourced decimal numbers in the question (2.84 s, 0.17 s);
    # quantities.classify marks them 'supplied' and admits them in the answer.
    hallucinated_question = (
        "If an athlete's sprint split improves from 2.84 s to 2.67 s (a 0.17 s reduction) "
        "during a 304 J work bout, how does timing error behave?"
    )
    corrupted_answer = (
        "The total mechanical work is 304 J, the split drops from 2.84 s to 2.67 s by 0.17 s, "
        "timing error spans -10 ms to +10 ms, sampling at 43 Hz across 137 athletes with 612 N "
        "peak force and 95 kg body mass."
    )

    extracted = [(shown, value) for shown, value, _, _ in quantities._values("-10 ms and 304 J")]
    assert extracted == [("10", 10.0), ("304", 304.0)]

    classified = quantities.classify(
        corrupted_answer,
        question=hallucinated_question,
        evidence=passage,
    )
    decimals, unclear_integers = quantities.unsupported(classified)
    assert decimals == []
    assert set(unclear_integers) == {"137", "43", "612"}


def test_f02_dimensionless_constant_disables_equation_dimensions() -> None:
    """Reproduce F-02: any pure scalar factor sets loose=True, disabling equation unit checks."""
    invalid_equations = (
        "h = 9.81 m/s^2 * (0.50 s)^2 / 8 = 0.3066 N",
        "E = 0.5 * 80 kg * (3.0 m/s)^2 = 360 s",
        "mean_d = (20 m + 10 m) / 2 = 15 kg",
        "f_nyq = 2 * 50 Hz = 100 J",
    )
    for text in invalid_equations:
        checks = quantities.equations(text)
        assert len(checks) == 1, f"Expected equation parse for {text!r}"
        assert checks[0].holds is True
        assert checks[0].reason == ""

    cross_dim_answer = (
        "With 25 athletes sampled at 10 Hz, the derived velocity change is -15.0 m/s "
        "and net impulse is 2.50 N*s."
    )
    classified = {
        (item.text, item.origin)
        for item in quantities.classify(
            cross_dim_answer,
            question="",
            evidence="A cohort of 25 athletes was recorded at 10 Hz.",
        )
    }
    assert ("15.0", "derived") in classified
    assert ("2.50", "derived") in classified


def test_f03_b2_raw_drops_formulas_and_tables() -> None:
    """Reproduce F-03: b2_raw.passages drops tables, display equations, and inline-math <p>s."""
    synthetic_jats = (
        b'<?xml version="1.0" encoding="UTF-8"?>'
        b"<article><front><article-meta>"
        b'<article-id pub-id-type="pmcid">PMC0000000</article-id>'
        b"</article-meta></front><body><sec><title>Methods</title>"
        b"<p>Plain prose paragraph without mathematical markup survives extraction.</p>"
        b"<p>Flight height used <inline-formula><tex-math>h = g t^2 / 8</tex-math>"
        b"</inline-formula> on a force plate.</p>"
        b"<disp-formula><tex-math>MDC_{95} = 1.96 \\times \\sqrt{2} \\times SEM"
        b"</tex-math></disp-formula>"
        b"<table-wrap><caption><p>Table 1. Synthetic Cohort Reliability</p></caption>"
        b"<table><tr><th>Metric</th><th>ICC</th></tr>"
        b"<tr><td>CMJ Height</td><td>0.94</td></tr></table></table-wrap>"
        b'<list list-type="bullet"><list-item>'
        b"<p>Quiet standing weighing window of at least 1.0 s.</p>"
        b"</list-item></list></sec></body></article>"
    )
    extracted = b2_raw.passages(synthetic_jats, "PMC0000000")
    texts = [text for _, _, text in extracted]
    assert len(texts) == 1
    assert "Plain prose paragraph" in texts[0]
    assert all("g t^2" not in t and "MDC" not in t and "0.94" not in t for t in texts)


def test_f04_support_spans_tautological_on_contradiction() -> None:
    """Reproduce F-04: 4-word lexical overlap selects verbatim spans for a direct contradiction."""
    passage = (
        "Countermovement jump flight-time height systematically overestimates center-of-mass "
        "apex displacement when athletes land with flexed knees and hips on contact."
    )
    contradictory_answer = (
        "Countermovement jump flight-time height never overestimates center-of-mass apex "
        "displacement; instead it underestimates jump height when athletes land with flexed knees."
    )
    spans = teacher_rows.support_spans(passage, contradictory_answer)
    assert spans == [passage]
    assert all(span in passage for span in spans)


def test_f05_prompt_and_corpus_impose_compression_and_heading_ban() -> None:
    """Reproduce F-05: 200-400 word prose-only rules reject structured native-style derivations."""
    assert "200 to 400 words" in teacher_prompts.TEACHER
    assert "No headings and no bullet lists" in teacher_prompts.TEACHER
    assert b2_corpus.MIN_ANSWER_WORDS == 150
    assert b2_corpus.MAX_ANSWER_WORDS == 900

    assert "comparison" not in teacher_prompts.OPEN_KINDS
    assert "counterfactual" not in teacher_prompts.OPEN_KINDS

    source_text = (
        "Impulse-momentum integration requires a quiet standing weighing interval before "
        "movement onset so total vertical system weight is unbiased."
    )
    structured_answer = (
        "### Physical Derivation\n\n"
        + (
            "Establishing accurate initial conditions is fundamental before integrating vertical "
            "ground reaction force across a countermovement jump propulsion sequence. " * 14
        )
        + "\n- Verify zero initial vertical velocity before onset.\n"
    )
    synthetic_row = {
        "id": "PMC0000001-01",
        "source": "PMC0000001",
        "kind": "calculation",
        "domain": "biomechanics",
        "concept": "cmj_impulse_momentum_synthetic",
        "messages": [
            {
                "role": "user",
                "content": "Explain why quiet standing is required before CMJ force integration.",
            },
            {"role": "assistant", "content": structured_answer},
        ],
        "support": [source_text],
        "beyond_source": "Connects quiet standing weighing error to drift in integrated velocity.",
    }
    failures = b2_corpus.check_row(synthetic_row, source_text)
    assert any("heading in answer" in failure for failure in failures)


def test_f06_worker_resets_seed_per_batch_and_omits_grad_accumulation() -> None:
    """Reproduce F-06: worker.py resets manual_seed inside batch loop and omits grad_accum."""
    gen_src = inspect.getsource(worker.generate)
    train_src = inspect.getsource(worker.train)

    assert "for start in range(0, len(rows), batch_size):" in gen_src
    loop_body = gen_src.split("for start in range(0, len(rows), batch_size):", 1)[1]
    assert "torch.manual_seed(SEED)" in loop_body
    assert "151643" not in gen_src
    assert "gradient_accumulation_steps" not in train_src


def test_f07_b0_calibration_omits_severe_error_controls() -> None:
    """Reproduce F-07: scoring.calibration_set contains zero severe-error test controls."""
    bank = benchmark.load()
    controls = scoring.calibration_set(bank)
    assert len(controls) == 192
    assert sum(1 for row in controls if row["expected"] == "positive") == 96
    assert sum(1 for row in controls if row["expected"] == "negative") == 96
    assert all("severe" not in key for row in controls for key in row)


def test_f08_benchmark_numeric_present_ignores_declared_unit_on_24_of_29_items() -> None:
    """Reproduce F-08: 24/29 numeric B0 items have unitless forms and match wrong-unit numbers."""
    bank = benchmark.load()
    numeric_items = [item for item in bank.items if item.numeric is not None]
    assert len(numeric_items) == 29
    unitless_forms = [item for item in numeric_items if (1.0, None) in item.forms]
    assert len(unitless_forms) == 24

    for sample in unitless_forms:
        assert sample.numeric is not None
        declared_unit = str(sample.numeric.get("unit", ""))
        wrong_unit = "kg" if declared_unit != "kg" else "Hz"
        wrong_unit_reply = " ".join(f"Result = {ref} {wrong_unit}." for ref in sample.references)
        assert (
            benchmark.numeric_present(
                wrong_unit_reply,
                sample.references,
                forms=sample.forms,
                magnitude=sample.magnitude,
            )
            is True
        )


def test_f09_screen_packets_delegate_to_unverified_teacher() -> None:
    """Reproduce F-09: teacher_run.plan_packets routes screen role to unverified teacher packets."""
    src = inspect.getsource(teacher_run.plan_packets)
    assert 'only=("calculation",) if role == "screen" else None' in src


def test_repair_ledger_and_deliverables_integrity() -> None:
    """Verify all RES-1048 deliverables exist and repair-ledger.json matches live AST symbols."""
    for filename in REQUIRED_REPORTS:
        path = PACKAGE_DIR / filename
        assert path.is_file(), f"Missing required RES-1048 deliverable: {path}"
        assert path.stat().st_size > 1000, f"Deliverable unexpectedly empty/short: {path}"

    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    assert ledger["schema"] == "RES1048-REPAIR-LEDGER-1"
    assert ledger["mission"] == "RES-1048"
    repairs = ledger["repairs"]
    ids = [item["id"] for item in repairs]
    assert ids == [f"F-{idx:02d}" for idx in range(1, 15)]

    known_ids = set(ids)
    for item in repairs:
        assert item["priority"] in {"P0", "P1", "P2"}
        assert set(item["dependencies"]).issubset(known_ids)
        assert item["id"] not in item["dependencies"]

        target_path = ROOT / item["path"]
        assert target_path.is_file(), f"{item['id']} references missing path {item['path']}"
        if target_path.suffix == ".py":
            tree = ast.parse(target_path.read_text(encoding="utf-8"))
            defined: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                    defined.add(node.name)
                elif isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            defined.add(target.id)
                elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    defined.add(node.target.id)
            missing = [sym for sym in item["symbols"] if sym not in defined]
            assert not missing, f"{item['id']} missing symbols in {item['path']}: {missing}"
