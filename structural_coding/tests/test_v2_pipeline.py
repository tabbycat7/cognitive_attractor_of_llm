"""Offline contract and end-to-end tests for the parallel four-layer pipeline."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from structural_coding.v2.catalog import (
    INSTRUMENT_ID,
    PRIMITIVES,
    PROFILES_BY_ID,
    instrument_digest,
)
from structural_coding.v2.records import (
    FRAMEWORK_SCHEMA,
    MECHANISM_SCHEMA,
    PRIMITIVE_SCHEMA,
    paths_for,
    stable_digest,
    strict_read_jsonl,
)
from structural_coding.v2.rules import FRAMEWORKS, MECHANISMS
from structural_coding.v2.run_all import main as run_all_main
from structural_coding.v2.run_stage1 import (
    EXPECTED_PROFILE_SHAPES,
    bundles_for_item,
    main as stage1_main,
)
from structural_coding.v2.run_stage2 import evaluate_record


class FourLayerPipelineTests(unittest.TestCase):
    def test_profile_bundles_are_balanced_and_opaque(self) -> None:
        for profile_id, (size, bundle_count) in EXPECTED_PROFILE_SHAPES.items():
            profile = PROFILES_BY_ID[profile_id]
            self.assertEqual(profile.size, size)
            self.assertEqual(profile.bundle_count, bundle_count)
            bundles = bundles_for_item(718, profile_id)
            self.assertEqual(len(bundles), bundle_count)
            sizes = [len(bundle.probes) for bundle in bundles]
            self.assertEqual(sum(sizes), size)
            self.assertLessEqual(max(sizes) - min(sizes), 1)

            encountered: set[str] = set()
            for bundle in bundles:
                self.assertEqual(
                    set(bundle.key_to_primitive),
                    {probe["key"] for probe in bundle.probes},
                )
                for probe in bundle.probes:
                    self.assertRegex(probe["key"], r"^q[1-9][0-9]*$")
                    self.assertNotIn("id", probe)
                    self.assertNotIn("primitive_id", probe)
                encountered.update(bundle.key_to_primitive.values())
            self.assertEqual(encountered, set(profile.primitive_ids))

    def test_stage1_unknowns_and_resume_guard(self) -> None:
        with tempfile.TemporaryDirectory(prefix="structural-v2-test-") as temporary:
            argv = [
                "--offline",
                "--profile",
                "core_v2",
                "--limit",
                "1",
                "--tag",
                "resume",
                "--output-root",
                temporary,
                "--concurrency",
                "1",
            ]
            self.assertEqual(stage1_main(argv), 0)
            paths = paths_for(temporary, "core_v2", "resume")
            records = list(strict_read_jsonl(paths.primitives))
            self.assertEqual(len(records), 1)
            record = records[0]
            self.assertEqual(record["schema_version"], PRIMITIVE_SCHEMA)
            self.assertEqual(record["instrument_id"], INSTRUMENT_ID)
            self.assertEqual(len(record["primitive_results"]), 94)

            selected = set(PROFILES_BY_ID["core_v2"].primitive_ids)
            for primitive_id, result in record["primitive_results"].items():
                if primitive_id in selected:
                    self.assertIn(
                        result["status"],
                        {"present", "absent", "missing", "unverified"},
                    )
                else:
                    self.assertEqual(result["status"], "not_in_profile")
                    self.assertEqual(result["value"], "unknown")
                    self.assertIsNone(result["raw_present"])

            # An identical invocation resumes without duplicating the row.
            self.assertEqual(stage1_main(argv), 0)
            self.assertEqual(len(list(strict_read_jsonl(paths.primitives))), 1)

            # Reusing the same destination with a different salt is unsafe.
            with self.assertRaises(SystemExit):
                stage1_main([*argv, "--salt", "1"])

    def test_online_entry_refuses_draft_before_client_creation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="structural-v2-test-") as temporary:
            with patch(
                "structural_coding.v2.run_stage1.instrument_manifest",
                return_value={"status": "draft"},
            ), patch(
                "structural_coding.v2.run_stage1.OpenRouterClient",
                side_effect=AssertionError("network client must not be constructed"),
            ):
                with self.assertRaises(SystemExit) as caught:
                    stage1_main(
                        [
                            "--profile",
                            "core_v2",
                            "--limit",
                            "1",
                            "--tag",
                            "online-refused",
                            "--output-root",
                            temporary,
                        ]
                    )
            self.assertIn("manifest", str(caught.exception))
            self.assertIn("draft", str(caught.exception))

    def test_online_entry_requires_budget_before_client_creation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="structural-v2-test-") as temporary:
            with patch(
                "structural_coding.v2.run_stage1.OpenRouterClient",
                side_effect=AssertionError("network client must not be constructed"),
            ):
                with self.assertRaises(SystemExit) as caught:
                    stage1_main(
                        [
                            "--profile",
                            "core_v2",
                            "--limit",
                            "1",
                            "--tag",
                            "online-no-budget",
                            "--output-root",
                            temporary,
                        ]
                    )
            self.assertIn("--budget-usd", str(caught.exception))

    def test_framework_evidence_chain_and_context_contract(self) -> None:
        quote = "This is a sufficiently long verbatim evidence span."
        primitive_results = {
            primitive.id: {
                "primitive_id": primitive.id,
                "value": "present",
                "status": "present",
                "raw_present": True,
                "quote": quote,
                "quote_status": "strict",
                "source": "test_fixture",
                "evidence": [quote],
            }
            for primitive in PRIMITIVES
        }
        source = {
            "schema_version": PRIMITIVE_SCHEMA,
            "instrument_id": INSTRUMENT_ID,
            "instrument_digest": instrument_digest("dev_full_audit_v2"),
            "run_config_hash": "fixture-run-hash",
            "profile": "dev_full_audit_v2",
            "item_id": "fixture|all-present",
            "kind": "response",
            "model": "offline-fixture",
            "category": "fixture",
            "question_index": 0,
            "lang": "en",
            "primitive_results": primitive_results,
        }
        rules_digest = stable_digest(
            {"mechanisms": MECHANISMS, "frameworks": FRAMEWORKS}
        )
        mechanism_record, framework_record = evaluate_record(
            source,
            expected_profile="dev_full_audit_v2",
            expected_digest=instrument_digest("dev_full_audit_v2"),
            rules_digest=rules_digest,
        )
        self.assertEqual(mechanism_record["schema_version"], MECHANISM_SCHEMA)
        self.assertEqual(framework_record["schema_version"], FRAMEWORK_SCHEMA)
        self.assertTrue(framework_record["strict_labels"])
        self.assertEqual(
            framework_record["labels"],
            framework_record["strict_labels"],
        )
        self.assertIn("information_asymmetry_bare", framework_record["contexts"])
        self.assertNotIn(
            "information_asymmetry_bare",
            framework_record["strict_labels"],
        )
        self.assertIn(
            "information_asymmetry_bare",
            framework_record["context_details"],
        )

        first_id = framework_record["strict_labels"][0]
        framework = framework_record["framework_results"][first_id]
        self.assertTrue(framework["mechanism_evidence"])
        linked_mechanism = next(iter(framework["mechanism_evidence"].values()))
        self.assertTrue(linked_mechanism["primitive_evidence"])
        linked_primitive = next(iter(linked_mechanism["primitive_evidence"].values()))
        self.assertEqual(linked_primitive["quote"], quote)
        self.assertEqual(linked_primitive["quote_status"], "strict")

    def test_run_all_is_offline_and_writes_only_temp_namespace(self) -> None:
        with tempfile.TemporaryDirectory(prefix="structural-v2-test-") as temporary:
            with patch(
                "structural_coding.v2.run_stage1.OpenRouterClient",
                side_effect=AssertionError("offline run attempted network access"),
            ):
                exit_code = run_all_main(
                    [
                        "--offline",
                        "--profile",
                        "dev_full_audit_v2",
                        "--limit",
                        "3",
                        "--tag",
                        "smoke",
                        "--output-root",
                        temporary,
                        "--concurrency",
                        "2",
                    ]
                )
            self.assertEqual(exit_code, 0)
            paths = paths_for(temporary, "dev_full_audit_v2", "smoke")
            for path in (
                paths.primitives,
                paths.mechanisms,
                paths.frameworks,
                paths.stage1_summary,
                paths.stage2_summary,
            ):
                self.assertTrue(path.is_file(), path)
                self.assertTrue(
                    path.is_relative_to(Path(temporary)),
                    f"{path} escaped temporary output root",
                )

            primitive_rows = list(strict_read_jsonl(paths.primitives))
            mechanism_rows = list(strict_read_jsonl(paths.mechanisms))
            framework_rows = list(strict_read_jsonl(paths.frameworks))
            self.assertEqual(len(primitive_rows), 3)
            self.assertEqual(len(mechanism_rows), 3)
            self.assertEqual(len(framework_rows), 3)
            self.assertTrue(
                all(len(row["primitive_results"]) == 94 for row in primitive_rows)
            )
            self.assertTrue(
                all(
                    row["instrument_id"] == INSTRUMENT_ID
                    for row in primitive_rows + mechanism_rows + framework_rows
                )
            )
            context_only_ids = {
                framework.id
                for framework in FRAMEWORKS
                if framework.context_only
            }
            for row in framework_rows:
                self.assertFalse(context_only_ids & set(row["strict_labels"]))
                self.assertFalse(context_only_ids & set(row["cue_labels"]))
                self.assertEqual(row["labels"], row["strict_labels"])
                self.assertEqual(
                    row["no_strict_or_cue_label"],
                    not row["strict_labels"] and not row["cue_labels"],
                )

            summary = json.loads(
                paths.stage2_summary.read_text(encoding="utf-8")
            )
            self.assertEqual(summary["instrument_id"], INSTRUMENT_ID)
            self.assertEqual(summary["n_items"]["response"], 3)
            self.assertNotIn(
                "information_asymmetry_bare",
                summary["framework_rate_response"],
            )
            self.assertIn(
                "information_asymmetry_bare",
                summary["context_rate_response"],
            )


if __name__ == "__main__":
    unittest.main()
