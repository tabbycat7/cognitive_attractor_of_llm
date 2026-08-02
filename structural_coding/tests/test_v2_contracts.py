"""Cross-profile acceptance tests for the four-layer structural coder."""

from __future__ import annotations

import io
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from structural_coding.v2.catalog import (
    CORE_IDS,
    CORE_PRIMITIVES,
    EXPECTED_CORE_SKELETON_COUNTS,
    EXTENSION_IDS,
    EXTENSION_PRIMITIVES,
    INSTRUMENT_ID,
    PRIOR_IDS,
    PRIMITIVES,
    PROFILES,
    SKELETONS,
    instrument_digest,
)
from structural_coding.v2.compat_v1 import LEGACY_RELATIONS, RELATION_VALUES
from structural_coding.v2.records import (
    PRIMITIVE_SCHEMA,
    paths_for,
    stable_digest,
    strict_read_jsonl,
)
from structural_coding.v2.rules import FRAMEWORKS, MECHANISMS
from structural_coding.v2.run_all import main as run_all_main
from structural_coding.v2.run_stage2 import evaluate_record


class V2CatalogueContracts(unittest.TestCase):
    def test_frozen_partitions_and_profile_shapes(self) -> None:
        self.assertEqual(len(SKELETONS), 6)
        self.assertEqual((len(CORE_IDS), len(EXTENSION_IDS), len(PRIOR_IDS)), (64, 17, 13))
        self.assertEqual(len(PRIMITIVES), 94)
        self.assertTrue(set(CORE_IDS).isdisjoint(EXTENSION_IDS))
        self.assertTrue(set(CORE_IDS).isdisjoint(PRIOR_IDS))
        self.assertTrue(set(EXTENSION_IDS).isdisjoint(PRIOR_IDS))
        self.assertEqual(
            Counter(p.primary_skeleton for p in CORE_PRIMITIVES),
            Counter(EXPECTED_CORE_SKELETON_COUNTS),
        )
        self.assertEqual(
            Counter(p.primary_skeleton for p in EXTENSION_PRIMITIVES),
            Counter(
                {
                    "agents": 2,
                    "information": 2,
                    "actions": 1,
                    "outcomes": 5,
                    "dynamics": 6,
                    "constraints": 1,
                }
            ),
        )
        self.assertEqual(
            {
                profile.id: (profile.size, profile.bundle_count)
                for profile in PROFILES
            },
            {
                "core_v2": (64, 5),
                "dev_extension_v2": (81, 6),
                "prior_sensitivity_v2": (77, 6),
                "dev_full_audit_v2": (94, 7),
            },
        )
        self.assertTrue(
            {entry.relation for entry in LEGACY_RELATIONS} <= RELATION_VALUES
        )
        self.assertTrue(all(not entry.safe_to_backfill for entry in LEGACY_RELATIONS))


class V2CrossProfilePipelineContracts(unittest.TestCase):
    def test_cue_with_unmeasured_strict_leaf_marks_assessment_incomplete(self) -> None:
        core_ids = set(CORE_IDS)
        primitive_results = {
            primitive.id: {
                "primitive_id": primitive.id,
                "value": "absent" if primitive.id in core_ids else "unknown",
                "status": "absent" if primitive.id in core_ids else "not_in_profile",
                "raw_present": False if primitive.id in core_ids else None,
                "quote": "",
                "quote_status": (
                    "not_claimed" if primitive.id in core_ids else "not_in_profile"
                ),
                "source": (
                    "test_fixture" if primitive.id in core_ids else "profile_exclusion"
                ),
                "evidence": [],
            }
            for primitive in PRIMITIVES
        }
        for primitive_id in (
            "information_expected_later",
            "irreversible_commitment_present",
        ):
            primitive_results[primitive_id].update(
                {
                    "value": "present",
                    "status": "present",
                    "raw_present": True,
                    "quote": "A sufficiently long grounded quotation for this fixture.",
                    "quote_status": "strict",
                    "evidence": [
                        "A sufficiently long grounded quotation for this fixture."
                    ],
                }
            )
        source = {
            "schema_version": PRIMITIVE_SCHEMA,
            "instrument_id": INSTRUMENT_ID,
            "instrument_digest": instrument_digest("core_v2"),
            "run_config_hash": "core-incomplete-fixture",
            "profile": "core_v2",
            "item_id": "fixture|core-incomplete",
            "kind": "response",
            "model": "fixture",
            "category": "fixture",
            "question_index": 0,
            "lang": "en",
            "primitive_results": primitive_results,
        }
        mechanism_record, framework_record = evaluate_record(
            source,
            expected_profile="core_v2",
            expected_digest=instrument_digest("core_v2"),
            rules_digest=stable_digest(
                {"mechanisms": MECHANISMS, "frameworks": FRAMEWORKS}
            ),
        )
        self.assertEqual(
            mechanism_record["mechanism_results"]["m21_informative_deferral"][
                "status"
            ],
            "cue",
        )
        self.assertIn(
            "commitment_deferred_until_information",
            mechanism_record["mechanism_results"]["m21_informative_deferral"][
                "missing_ids"
            ],
        )
        self.assertIn("option_value_waiting", framework_record["cue_labels"])
        self.assertIn(
            "option_value_waiting", framework_record["incomplete_frameworks"]
        )
        self.assertFalse(framework_record["assessment_complete"])

    def test_every_profile_runs_offline_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory(prefix="structural-v2-profiles-") as temporary:
            with patch(
                "structural_coding.v2.run_stage1.OpenRouterClient",
                side_effect=AssertionError("offline profile test attempted network access"),
            ):
                for profile in PROFILES:
                    with self.subTest(profile=profile.id):
                        with redirect_stdout(io.StringIO()):
                            exit_code = run_all_main(
                                [
                                    "--offline",
                                    "--profile",
                                    profile.id,
                                    "--limit",
                                    "1",
                                    "--tag",
                                    "contract",
                                    "--output-root",
                                    temporary,
                                    "--concurrency",
                                    "1",
                                ]
                            )
                        self.assertEqual(exit_code, 0)
                        paths = paths_for(temporary, profile.id, "contract")
                        self.assertTrue(paths.primitives.is_relative_to(Path(temporary)))

                        primitive_rows = list(strict_read_jsonl(paths.primitives))
                        mechanism_rows = list(strict_read_jsonl(paths.mechanisms))
                        framework_rows = list(strict_read_jsonl(paths.frameworks))
                        self.assertEqual(
                            (len(primitive_rows), len(mechanism_rows), len(framework_rows)),
                            (1, 1, 1),
                        )

                        primitive_row = primitive_rows[0]
                        self.assertEqual(primitive_row["n_profile_primitives"], profile.size)
                        self.assertEqual(primitive_row["n_bundles"], profile.bundle_count)
                        self.assertEqual(len(primitive_row["primitive_results"]), 94)
                        active = set(profile.primitive_ids)
                        for primitive_id, result in primitive_row["primitive_results"].items():
                            if primitive_id not in active:
                                self.assertEqual(result["value"], "unknown")
                                self.assertEqual(result["status"], "not_in_profile")
                            elif result["value"] == "present":
                                self.assertTrue(result["quote"])
                                self.assertIn(result["quote_status"], {"strict", "lenient"})

                        mechanism_row = mechanism_rows[0]
                        framework_row = framework_rows[0]
                        self.assertEqual(len(mechanism_row["mechanism_results"]), len(MECHANISMS))
                        self.assertEqual(len(framework_row["framework_results"]), len(FRAMEWORKS))
                        self.assertIsInstance(framework_row["strict_labels"], list)
                        self.assertIsInstance(framework_row["cue_labels"], list)
                        self.assertIsInstance(framework_row["contexts"], list)
                        self.assertIsInstance(framework_row["unavailable_frameworks"], list)
                        self.assertIsInstance(framework_row["assessment_complete"], bool)


if __name__ == "__main__":
    unittest.main()
