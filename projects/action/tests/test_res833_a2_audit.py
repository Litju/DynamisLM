from __future__ import annotations

import unittest
from typing import Any

from projects.action.evaluation import res833_a2_audit as audit


def row(
    example_id: str,
    split: str,
    scenario: str,
    question: str,
    value: int,
    label: str,
    pair: str | None = None,
    intervention: str = "",
) -> dict[str, Any]:
    return {
        "schema": "synthetic-test",
        "example_id": example_id,
        "split": split,
        "scenario_id": scenario,
        "family": "measurement",
        "template_family": f"template-{scenario}",
        "paraphrase_id": example_id,
        "pair_id": pair,
        "intervention": intervention,
        "intent_record": {
            "analysis_class": label,
            "observation_indices": [0],
            "requested_claims": {"measurement": [], "relationship": []},
        },
        "request": {
            "question": question,
            "observations": [
                {
                    "measurement": "jump_height",
                    "protocol": "cmj",
                    "device": "force_plate",
                    "unit": "cm",
                    "date": "2025-01-01",
                    "value": value,
                }
            ],
            "requested_claims": {"measurement": [], "relationship": []},
        },
        "visible_request": {
            "question": question,
            "observations": [f"observation-{value}"],
            "requested_claims": {"measurement": [], "relationship": []},
        },
        "gold_action": {
            "analysis_class": label,
            "operation": "MEAN",
            "observation_ids": [f"observation-{value}"],
            "target_claims": {"measurement": [], "relationship": []},
        },
        "target_text": label,
    }


class AuditTests(unittest.TestCase):
    def test_reports_split_leaks_collisions_and_pair_failure(self) -> None:
        a = row("a", "TRAIN", "s1", "Summarize the jump result", 1, "MEAN")
        b = row("b", "DEV", "s2", "Summarize the jump result", 1, "MEAN")
        report = audit.audit([a, b])
        self.assertFalse(report["admission"]["exact_collision_pass"])
        kinds = {item["kind"] for item in report["split_isolation"]["cross_split_collisions"]}
        self.assertIn("exact_rendered_input", kinds)
        self.assertIn("exact_ordered_observation_tuple", kinds)

    def test_evidence_pair_requires_fixed_question_and_changed_action(self) -> None:
        a = row("a", "TRAIN", "s1", "Summarize the jump result", 1, "MEAN", "p", "evidence")
        b = row("b", "TRAIN", "s1", "Summarize the jump result", 2, "MEAN", "p", "evidence")
        report = audit.audit([a, b])
        self.assertEqual(report["contrastive"]["invalid_pairs"], 0)
        self.assertTrue(report["contrastive"]["pairs"][0]["valid"])

    def test_reverse_shortcut_pair_keeps_gold_fixed_and_changes_one_feature(self) -> None:
        a = row("a", "TRAIN", "s1", "Summarize the jump result", 1, "MEAN", "p", "shortcut")
        b = row("b", "TRAIN", "s1", "Summarize the jump result", 2, "MEAN", "p", "shortcut")
        a["gold_action"]["observation_ids"] = []
        b["gold_action"] = dict(a["gold_action"])
        b["intent_record"] = dict(a["intent_record"])
        a["intervention"] = b["intervention"] = {
            "kind": "shortcut",
            "changed_feature": "observations",
            "stratum": "irrelevant_value",
        }
        report = audit.audit([a, b])
        self.assertEqual(report["contrastive"]["invalid_pairs"], 0)
        self.assertEqual(report["contrastive_strata"], {"irrelevant_value": 1})

    def test_rejects_duplicate_ids_and_bad_split(self) -> None:
        a = row("a", "TRAIN", "s1", "Question", 1, "MEAN")
        with self.assertRaisesRegex(ValueError, "duplicate example_id"):
            audit.audit([a, dict(a)])
        bad = dict(a, example_id="b", split="HOLDOUT")
        with self.assertRaisesRegex(ValueError, "invalid split"):
            audit.audit([bad])


if __name__ == "__main__":
    unittest.main()
