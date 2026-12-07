from __future__ import annotations

import hashlib
import json

from scripts.a03_scientific_admission import BoundRequest
from scripts.research_ask import prepare_request
from scripts.research_scenarios import SyntheticScenario, packaged_scenario

from dynamislm.serialization import canonical_json, from_canonical_json


def test_action_v3_type_identifiers_and_roundtrip_remain_stable() -> None:
    values = (
        (SyntheticScenario("synthetic", None, ()), "scripts.research_scenarios.SyntheticScenario"),
        (BoundRequest("synthetic", None, ()), "scripts.a03_scientific_admission.BoundRequest"),
    )
    for value, expected_type in values:
        encoded = canonical_json(value)
        document = json.loads(encoded)
        assert document["serialization_version"] == 3
        assert document["type"] == document["payload"]["__type__"] == expected_type
        assert from_canonical_json(encoded, type(value)) == value


def test_nonempty_action_v3_envelopes_match_pre_migration_bytes() -> None:
    scenario = packaged_scenario("absolute-change")
    request = BoundRequest("Compare the two observations.", scenario.source, scenario.records)
    single = prepare_request(
        packaged_scenario("single-observation"), "Compare the two observations."
    )
    for value, expected in (
        (scenario, "2bd33df6f94b7809cdef33b44aceb065ffafb1cc3736f1c1cbee1a3582d2aabd"),
        (request, "89e15666848b6a0e257d0bcdbff210f81d241d2bccb7afde0bdded284ba54a48"),
        (single, "98fb5233485ff647e2e4064e3449a9fedb2982ccfb07e422bfbd9c44a441f0fe"),
    ):
        encoded = canonical_json(value)
        assert hashlib.sha256(encoded.encode()).hexdigest() == expected
        assert canonical_json(from_canonical_json(encoded, type(value))) == encoded
