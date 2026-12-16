"""RES-947 opt-in steps-first and compact Reason representations.

These tests attempt to falsify losslessness, order compliance and the claim that expansion
never supplies reasoning. Scientific acceptance stays with the unchanged C06 decoder and C03
verifier.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from itertools import pairwise, permutations
from typing import Any

import pytest
from projects.reason.contracts import Quantity, WorkedSolution
from projects.reason.environments import Environment
from projects.reason.evaluation_scoring import score_case
from projects.reason.inference_protocol import InferenceArm, parse_response
from projects.reason.representation import (
    COMPACT_VERSION,
    REPRESENTATIONS,
    STEPS_FIRST_VERSION,
    compact_targets,
    dumps_ordered,
    expand_compact,
    expand_compact_answer,
    iter_spans,
    parse_compact,
    parse_steps_first,
    parse_steps_first_answer,
    representation_texts,
    require_emission_order,
    segment,
    steps_first_targets,
)
from projects.reason.supervision import VERSION as C04_VERSION
from projects.reason.supervision import _json, _targets
from projects.reason.supervision_structures import (
    development_cases,
    training_cases,
    verify_case,
)

from dynamislm.measurement.cmj.registry import METER, SECOND
from dynamislm.measurement.identity import RegistryReference, ScientificIdentifier, UnitReference
from dynamislm.serialization import canonical_hash

BASE = "synthetic-c04-shared-calibration-None-base"
WIDE = "synthetic-c04-shared-calibration-None-wide-residual"


def _derivations() -> Iterator[tuple[Environment, WorkedSolution]]:
    for case in (*training_cases(), *development_cases()):
        for solution in case.worked_solutions:
            yield case, solution


def _case(task_id: str) -> Environment:
    return next(case for case in development_cases() if case.task.id == task_id)


def _compact(task_id: str) -> tuple[Environment, dict[str, Any]]:
    case = _case(task_id)
    return case, json.loads(compact_targets(case.worked_solutions[0])[1])


def _rejected(case: Environment, raw: str) -> bool:
    try:
        verify_case(case, parse_compact(case.task, raw))
    except ValueError:
        return True
    return False


def test_public_derivation_inventory_is_twelve() -> None:
    assert sum(1 for _ in _derivations()) == 12
    assert REPRESENTATIONS == (C04_VERSION, STEPS_FIRST_VERSION, COMPACT_VERSION)


def test_c04_serializer_is_answer_first_and_unchanged() -> None:
    # Pin the reviewed finding: sorted keys put the answer, and claims, before derivations.
    for _, solution in _derivations():
        answer, worked = _targets(solution)
        text = _json(worked).decode()
        assert text.startswith('{"answer":{"claims":')
        assert text.index('"answer"') < text.index('"steps"')
        assert _json(answer).decode().startswith('{"claims":')


def test_steps_first_round_trip_reorders_only() -> None:
    for case, solution in _derivations():
        answer_text, worked_text = steps_first_targets(solution)
        parsed = parse_steps_first(case.task, worked_text)
        assert canonical_hash(parsed) == canonical_hash(solution)
        verify_case(case, parsed)
        original = _json(_targets(solution)[1]).decode()
        # Same objects and values; only emission order differs.
        assert _json(json.loads(worked_text)) == original.encode()
        assert sorted(worked_text) == sorted(original)
        assert parse_steps_first_answer(answer_text) == _json(_targets(solution)[0]).decode()
        value = json.loads(worked_text)
        assert list(value) == ["steps", "endpoint_bindings", "claim_bindings", "answer"]
        assert list(value["answer"]) == ["endpoints", "claims"]
        assert all(list(step)[-1] == "result" for step in value["steps"])


def test_steps_first_places_every_answer_after_its_derivation() -> None:
    for _, solution in _derivations():
        _, worked_text = steps_first_targets(solution)
        steps_end = worked_text.index('"endpoint_bindings"')
        for claim in solution.claims:
            if claim.statement is not None:
                assert worked_text.rindex(json.dumps(claim.statement)) > steps_end
        assert worked_text.index('"answer"') > steps_end


def test_steps_first_rejects_answer_first_order_the_c04_decoder_accepts() -> None:
    case = _case(BASE)
    original = _json(_targets(case.worked_solutions[0])[1]).decode()
    assert isinstance(parse_response(case.task, InferenceArm.DIRECT, original), WorkedSolution)
    with pytest.raises(ValueError, match="steps-first"):
        parse_steps_first(case.task, original)
    with pytest.raises(ValueError, match="steps-first answer"):
        parse_steps_first_answer(_json(_targets(case.worked_solutions[0])[0]).decode())


def test_compact_expands_to_exact_c04_bytes_and_verifies() -> None:
    for case, solution in _derivations():
        answer_text, worked_text = compact_targets(solution)
        answer, worked = _targets(solution)
        assert expand_compact(worked_text) == _json(worked).decode()
        assert expand_compact_answer(answer_text) == _json(answer).decode()
        parsed = parse_compact(case.task, worked_text)
        assert canonical_hash(parsed) == canonical_hash(solution)
        assert verify_case(case, parsed).verified_steps
        assert compact_targets(solution) == (answer_text, worked_text)
        # The C04 text itself sorts endpoint bindings, so its decoded identity can differ only in
        # endpoint order; steps, claims and endpoint content are identical.
        c04 = parse_response(case.task, InferenceArm.DIRECT, _json(worked).decode())
        assert isinstance(c04, WorkedSolution)
        assert c04.steps == parsed.steps and c04.claims == parsed.claims
        assert sorted(c04.endpoints, key=str) == sorted(parsed.endpoints, key=str)
        assert len(worked_text) < len(_json(worked))


def test_compact_answer_scores_like_c04_answer() -> None:
    for task_id in (BASE, WIDE):
        case = _case(task_id)
        compact_answer = compact_targets(case.worked_solutions[0])[0]
        expanded = score_case(case, expand_compact_answer(compact_answer), answer_only=True)
        original = score_case(
            case, _json(_targets(case.worked_solutions[0])[0]).decode(), answer_only=True
        )
        assert expanded == original
        endpoints = expanded.dimensions["endpoint_correctness"]
        joint = expanded.dimensions["final_answer_joint_correctness"]
        assert (endpoints.numerator, endpoints.denominator) == (3, 3)
        assert (joint.numerator, joint.denominator) == (1, 1)
        wrong_sign = json.loads(compact_answer)
        wrong_sign["endpoints"]["lower"][0] *= -1
        flipped = score_case(
            case, expand_compact_answer(dumps_ordered(wrong_sign)), answer_only=True
        )
        assert flipped.dimensions["endpoint_correctness"].numerator == 2
        assert flipped.dimensions["final_answer_joint_correctness"].numerator == 0


def test_compact_never_fills_missing_reasoning_or_answers() -> None:
    case, value = _compact(BASE)
    # Drop the derivation of the lower bound; its endpoint binding must not be satisfied.
    without_step = {**value, "steps": [s for s in value["steps"] if s["id"] != "lower"]}
    with pytest.raises(ValueError, match="emitted step"):
        expand_compact(dumps_ordered(without_step))
    # Drop the endpoint binding instead; the task still requests it.
    endpoints = {k: v for k, v in value["endpoints"].items() if k != "lower"}
    assert _rejected(case, dumps_ordered({**value, "endpoints": endpoints}))
    # Drop the requested claim; nothing is inferred from the task or references.
    assert _rejected(case, dumps_ordered({**value, "claims": []}))
    # A claim without a decision is not completed.
    bare = [{"id": "error"}]
    assert _rejected(case, dumps_ordered({**value, "claims": bare}))


@pytest.mark.parametrize(
    ("label", "mutate"),
    [
        ("magnitude", lambda v: v["steps"][2]["result"].__setitem__(0, 0.013)),
        ("sign", lambda v: v["steps"][2]["result"].__setitem__(0, -0.012)),
        ("unit", lambda v: v["steps"][2]["result"].__setitem__(1, "second")),
        ("operand", lambda v: v["steps"][2]["expr"][2].__setitem__(2, "r0")),
        ("operator", lambda v: v["steps"][2]["expr"].__setitem__(0, "add")),
        ("law", lambda v: v["steps"][0]["result"][2][2].__setitem__(1, "followup")),
        ("missing assumption", lambda v: v["steps"][2].pop("assume")),
        ("claim support", lambda v: v["claims"][0].__setitem__("support", ["center"])),
        ("unknown level", lambda v: v["claims"][0].__setitem__("level", "DETECTABLE_CHANGE")),
        ("wrong valid level", lambda v: v["claims"][0].__setitem__("level", "COMPARABLE_CHANGE")),
        ("dangling dependency", lambda v: v["steps"][2].__setitem__("after", ["nowhere"])),
    ],
)
def test_scientifically_invalid_compact_responses_are_rejected(label: str, mutate: Any) -> None:
    case, value = _compact(BASE)
    mutate(value)
    assert _rejected(case, dumps_ordered(value)), label


def test_claim_from_counterfactual_variant_is_rejected() -> None:
    # The two variants have identical readings; only the residual bound changes the claim.
    base_case, base = _compact(BASE)
    wide_case, wide = _compact(WIDE)
    assert base["steps"][1] == wide["steps"][1]
    assert base["claims"] != wide["claims"]
    assert _rejected(base_case, dumps_ordered({**base, "claims": wide["claims"]}))
    assert _rejected(wide_case, dumps_ordered({**wide, "claims": base["claims"]}))
    # The base-case sign under the wide residual is numerically wrong.
    wide["steps"][2]["result"][0] = 0.012
    assert _rejected(wide_case, dumps_ordered(wide))


def test_compact_response_is_bound_to_its_task() -> None:
    _, value = _compact(BASE)
    other = training_cases()[0]
    with pytest.raises(ValueError):
        parse_compact(other.task, dumps_ordered(value))


@pytest.mark.parametrize(
    "raw",
    [
        '{"steps":[],"endpoints":{},"claims":[]',
        '{"endpoints":{},"steps":[],"claims":[]}',
        '{"steps":[],"endpoints":{},"claims":[],"answer":{}}',
        '{"steps":[],"steps":[],"endpoints":{},"claims":[]}',
        '{"steps":[{"id":"a","kind":"computation","expr":"x","result":[NaN,"meter"]}],'
        '"endpoints":{},"claims":[]}',
        '{"steps":[{"id":"a","kind":"computation","expr":"x","result":[true,"meter"]}],'
        '"endpoints":{},"claims":[]}',
        '{"steps":[{"id":"a","kind":"computation","expr":"x","result":[1,"furlong"]}],'
        '"endpoints":{},"claims":[]}',
        '{"steps":[{"id":"a","kind":"computation","expr":"x","result":["equal","a","b"]}],'
        '"endpoints":{},"claims":[]}',
        '{"steps":[{"id":"a","kind":"derivation","result":[1,"meter"]}],'
        '"endpoints":{},"claims":[]}',
        '{"steps":[{"kind":"computation","id":"a","expr":"x","result":[1,"meter"]}],'
        '"endpoints":{},"claims":[]}',
        '{"steps":[{"id":"a","kind":"computation","after":[],"expr":"x","result":[1,"meter"]}],'
        '"endpoints":{},"claims":[]}',
        '{"steps":[{"id":"a","kind":"computation","expr":"x","result":[1,"meter"],'
        '"operation":{}}],"endpoints":{},"claims":[]}',
        '{"steps":[{"__type__":"x","id":"a","kind":"computation","expr":"x",'
        '"result":[1,"meter"]}],"endpoints":{},"claims":[]}',
        '{"steps":[{"id":"a","kind":"computation","expr":["root","x"],"result":[1,"meter"]}],'
        '"endpoints":{},"claims":[]}',
        '{"steps":[{"id":"a","kind":"computation","expr":["add","x"],"result":[1,"meter"]}],'
        '"endpoints":{},"claims":[]}',
        '{"steps":[{"id":"a","kind":"interpretation","result":"x"},'
        '{"id":"a","kind":"interpretation","result":"y"}],"endpoints":{},"claims":[]}',
        '{"steps":[],"endpoints":{"e":"missing"},"claims":[]}',
        '{"steps":[],"endpoints":{},"claims":[{"id":"c"},{"id":"c"}]}',
        '{"steps":[],"endpoints":{},"claims":[{"id":"c","refusal":{"status":"REFUSED"}}]}',
        '{"steps":[],"endpoints":{},"claims":[{"id":"c","statement":""}]}',
    ],
)
def test_malformed_compact_text_fails_closed(raw: str) -> None:
    with pytest.raises(ValueError):
        expand_compact(raw)


def test_compact_answer_decoding_is_syntactic_and_strict() -> None:
    with pytest.raises(ValueError):
        expand_compact_answer('{"claims":[],"endpoints":{}}')
    with pytest.raises(ValueError):
        expand_compact_answer('{"endpoints":{"x":[1]},"claims":[]}')
    with pytest.raises(ValueError):
        expand_compact_answer('{"endpoints":{"x":["root","a","b"]},"claims":[]}')
    decoded = json.loads(
        expand_compact_answer(
            '{"endpoints":{"q":[-1.5,"meter"],"f":"text","r":["equal","a","b"]},"claims":[]}'
        )
    )
    assert decoded["endpoints"]["q"]["magnitude"] == -1.5
    assert decoded["endpoints"]["f"] == {
        "__type__": "projects.reason.contracts.Finding",
        "statement": "text",
    }


def test_encoding_fails_closed_outside_the_compact_grammar() -> None:
    solution = training_cases()[0].worked_solutions[0]
    index = next(i for i, s in enumerate(solution.steps) if isinstance(s.result, Quantity))
    step = solution.steps[index]
    operation = RegistryReference(
        ScientificIdentifier("dynamislm", "registered-operation", "x", "1.0.0"), "x"
    )
    with_operation = replace(
        solution,
        steps=(
            *solution.steps[:index],
            replace(step, operation=operation),
            *solution.steps[index + 1 :],
        ),
    )
    with pytest.raises(ValueError, match="registered operations"):
        compact_targets(with_operation)
    assert isinstance(step.result, Quantity)
    relabeled = UnitReference(METER.identifier, "metre")
    odd_unit = replace(step, result=Quantity(step.result.magnitude, relabeled))
    out_of_scope = replace(
        solution, steps=(*solution.steps[:index], odd_unit, *solution.steps[index + 1 :])
    )
    with pytest.raises(ValueError, match="unit scope"):
        compact_targets(out_of_scope)
    assert SECOND != METER


def test_segments_cover_text_exactly_and_isolate_signs() -> None:
    for _, solution in _derivations():
        for answer_text, worked_text in representation_texts(solution).values():
            for text in (answer_text, worked_text):
                spans = tuple(iter_spans(text))
                assert spans[0].start == 0 and spans[-1].end == len(text)
                assert all(a.end == b.start for a, b in pairwise(spans))
    wide = _case(WIDE).worked_solutions[0]
    for answer_text, _ in representation_texts(wide).values():
        categories = [(answer_text[s.start : s.end], s.category) for s in iter_spans(answer_text)]
        assert ("-", "sign") in categories
        assert any(c == "statement" and "do not establish" in t for t, c in categories)
    with pytest.raises(ValueError):
        tuple(iter_spans('{"a": 1}'))
    assert segment({"b": 1, "a": [None]})[0] == '{"b":1,"a":[null]}'


@pytest.mark.parametrize(
    "raw",
    [
        '{"steps":[{"id":"a","kind":["x"],"result":"t"}],"endpoints":{},"claims":[]}',
        '{"steps":[{"id":"a","kind":"computation","expr":[["add"],"x","y"],'
        '"result":[1,"meter"]}],"endpoints":{},"claims":[]}',
        '{"steps":[{"id":"a","kind":"derivation","result":[{},"x","y"]}],'
        '"endpoints":{},"claims":[]}',
        '{"steps":[{"id":"a","kind":"computation","expr":"x","result":[1,["meter"]]}],'
        '"endpoints":{},"claims":[]}',
        '{"steps":[{"id":"a","kind":"interpretation","result":"x"}],'
        '"endpoints":{"e":["a"]},"claims":[]}',
        '{"steps":[{"id":"a","kind":"interpretation","result":"x"}],"endpoints":{},'
        '"claims":[{"id":"c","level":"COMPARABLE_CHANGE","statement":"s","support":["a"],'
        '"refusal":null}]}',
        '{"steps":' + "[" * 5000 + "]" * 5000 + ',"endpoints":{},"claims":[]}',
    ],
)
def test_adversarial_compact_structures_raise_only_value_error(raw: str) -> None:
    case = _case(BASE)
    with pytest.raises(ValueError):
        expand_compact(raw)
    with pytest.raises(ValueError):
        parse_compact(case.task, raw)


@pytest.mark.parametrize(
    "raw",
    [
        '{"endpoints":{"x":[[1],"a","b"]},"claims":[]}',
        '{"endpoints":{"x":[{},"a","b"]},"claims":[]}',
        '{"endpoints":{},"claims":[{"id":"c","statement":"s","support":["lower"]}]}',
        '{"endpoints":{},"claims":[{"id":"c","refusal":null}]}',
    ],
)
def test_compact_answer_rejects_support_nulls_and_bad_shapes(raw: str) -> None:
    with pytest.raises(ValueError):
        expand_compact_answer(raw)


def test_compact_answer_only_carries_no_derivation_identifiers() -> None:
    for _, solution in _derivations():
        answer_text, worked_text = compact_targets(solution)
        claims = json.loads(answer_text)["claims"]
        assert not any("support" in claim for claim in claims)
        if any(claim.support_ids for claim in solution.claims):
            assert any("support" in claim for claim in json.loads(worked_text)["claims"])


@pytest.mark.parametrize(
    "raw",
    ['{"endpoints":5,"claims":"x"}', '{"endpoints":{},"claims":{}}', "[]", '{"endpoints":{}}'],
)
def test_steps_first_answer_rejects_wrong_collections(raw: str) -> None:
    with pytest.raises(ValueError):
        parse_steps_first_answer(raw)


def _respects_dependencies(steps: Any) -> bool:
    emitted: set[str] = set()
    for step in steps:
        if not set(step.dependencies) <= emitted:
            return False
        emitted.add(step.id)
    return True


def _permuted(text: str, order: tuple[int, ...]) -> str:
    value = json.loads(text)
    value["steps"] = [value["steps"][index] for index in order]
    return dumps_ordered(value)


def _exhaustive(representation: str) -> dict[str, int]:
    counts = {"total": 0, "valid": 0, "accepted_valid": 0, "rejected_invalid": 0, "c04": 0}
    for case, solution in _derivations():
        if representation == STEPS_FIRST_VERSION:
            text, parse = steps_first_targets(solution)[1], parse_steps_first
        else:
            text, parse = compact_targets(solution)[1], parse_compact
        for order in permutations(range(len(solution.steps))):
            valid = _respects_dependencies(solution.steps[index] for index in order)
            raw = _permuted(text, order)
            try:
                parse(case.task, raw)
                accepted = True
            except ValueError:
                accepted = False
            # The historical C04 path is unchanged: its verifier sorts dependencies itself.
            c04 = replace(solution, steps=tuple(solution.steps[index] for index in order))
            decoded = parse_response(
                case.task, InferenceArm.DIRECT, _json(_targets(c04)[1]).decode()
            )
            assert isinstance(decoded, WorkedSolution)
            verify_case(case, decoded)  # C03 acceptance is order-insensitive and unchanged
            counts["total"] += 1
            counts["valid"] += valid
            counts["accepted_valid"] += valid and accepted
            counts["rejected_invalid"] += not valid and not accepted
            counts["c04"] += 1
            assert accepted == valid, (case.task.id, order)
    return counts


@pytest.mark.parametrize("representation", [STEPS_FIRST_VERSION, COMPACT_VERSION])
def test_exhaustive_step_permutations_enforce_causal_dependency_order(
    representation: str,
) -> None:
    counts = _exhaustive(representation)
    assert counts == {
        "total": 328,
        "valid": 43,
        "accepted_valid": 43,
        "rejected_invalid": 285,
        "c04": 328,
    }


def test_all_authored_derivations_are_emitted_in_dependency_order() -> None:
    solutions = [solution for _, solution in _derivations()]
    assert len(solutions) == 12
    assert all(_respects_dependencies(solution.steps) for solution in solutions)


def test_encoders_fail_closed_on_dependency_unordered_solutions() -> None:
    case = _case(BASE)
    solution = case.worked_solutions[0]
    assert any(step.dependencies for step in solution.steps)
    reordered = replace(solution, steps=tuple(reversed(solution.steps)))
    with pytest.raises(ValueError, match="not yet emitted"):
        steps_first_targets(reordered)
    with pytest.raises(ValueError, match="not yet emitted"):
        compact_targets(reordered)


def test_self_and_dangling_dependencies_are_rejected_before_verification() -> None:
    case, value = _compact(BASE)
    target = next(step for step in value["steps"] if "after" in step)
    target["after"] = [target["id"]]
    for function in (expand_compact, lambda raw: parse_compact(case.task, raw)):
        with pytest.raises(ValueError, match="not yet emitted"):
            function(dumps_ordered(value))
    steps = case.worked_solutions[0].steps
    with pytest.raises(ValueError):
        require_emission_order((replace(steps[0], dependencies=("absent",)),))
