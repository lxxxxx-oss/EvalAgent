import json
import ast
import copy
import os
import tempfile
import unittest

from evalagent.evaluation_harness import dataset_fingerprint, load_jsonl
from evalagent.repository_context_benchmark import (
    generate_repository_context_cases,
    validate_repository_context_case,
    validate_repository_context_dataset,
    _commit_sha,
)
from evalagent.diff_parser import parse_unified_diff
from evalagent.repository_context import RepositoryContextSession
from evalagent.repository_context_evaluation import SnapshotRepositoryClient


class RepositoryContextBenchmarkTests(unittest.TestCase):
    def test_dataset_is_balanced_paired_and_repository_disjoint(self):
        cases = generate_repository_context_cases()
        self.assertEqual(24, len(cases))
        self.assertEqual(12, sum(case["variant"] == "risk" for case in cases))
        self.assertEqual(12, sum(case["variant"] == "clean" for case in cases))
        self.assertEqual(16, sum(case["split"] == "validation" for case in cases))
        self.assertEqual(8, sum(case["split"] == "holdout" for case in cases))
        validation_repositories = {
            case["repository"] for case in cases if case["split"] == "validation"
        }
        holdout_repositories = {
            case["repository"] for case in cases if case["split"] == "holdout"
        }
        self.assertEqual(4, len(validation_repositories))
        self.assertEqual(2, len(holdout_repositories))
        self.assertFalse(validation_repositories & holdout_repositories)
        validate_repository_context_dataset(cases)

        pairs = {}
        for case in cases:
            pairs.setdefault(case["pair_id"], []).append(case)
            validate_repository_context_case(case)
        self.assertEqual(12, len(pairs))
        for pair in pairs.values():
            self.assertEqual({"risk", "clean"}, {case["variant"] for case in pair})
            self.assertEqual(pair[0]["diff"], pair[1]["diff"])
            self.assertNotEqual(pair[0]["head_sha"], pair[1]["head_sha"])
            self.assertEqual(1, sum(bool(case["expected_findings"]) for case in pair))

    def test_all_snapshots_are_syntax_valid_and_related_files_are_reachable(self):
        for case in generate_repository_context_cases():
            with self.subTest(case=case["id"]):
                for path, content in case["repository_files"].items():
                    ast.parse(content, filename=path)
                client = SnapshotRepositoryClient(
                    case["repository"], case["head_sha"], case["repository_files"],
                )
                session = RepositoryContextSession(
                    client, case["repository"], case["head_sha"],
                    parse_unified_diff(case["diff"]).files,
                )
                result = session.read_file(case["context_expectation"]["related_path"])
                self.assertTrue(result["found"])
                self.assertEqual(case["head_sha"], result["ref"])

    def test_rejects_snapshot_corruption_mislabelling_and_split_leakage(self):
        original = generate_repository_context_cases()
        for edit in (
            lambda case: case.update(head_sha="x" * 64),
            lambda case: case["repository_files"].update({"app/user_store.py": "altered"}),
            lambda case: case.update(expected_findings=[]),
        ):
            damaged = copy.deepcopy(original[0])
            edit(damaged)
            with self.assertRaises(ValueError):
                validate_repository_context_case(damaged)
        for damaged in (original[:-1], original + [original[0]]):
            with self.assertRaises(ValueError):
                validate_repository_context_dataset(damaged)
        leaked = copy.deepcopy(original)
        for case in leaked[2:4]:
            case["split"] = "holdout"
        with self.assertRaisesRegex(ValueError, "both validation and holdout"):
            validate_repository_context_dataset(leaked)

    def test_rejects_diff_and_snapshot_disagreement_even_with_valid_digest(self):
        case = copy.deepcopy(generate_repository_context_cases()[0])
        path = case["context_expectation"]["changed_path"]
        case["repository_files"][path] = case["repository_files"][path].replace(
            "from app.user_store", "from app.different_store",
        )
        case["head_sha"] = _commit_sha(
            case["repository"], case["pair_id"], case["variant"], case["repository_files"],
        )
        with self.assertRaisesRegex(ValueError, "Diff context"):
            validate_repository_context_case(case)

    def test_checked_in_dataset_matches_generator(self):
        path = os.path.join(os.path.dirname(__file__), "..", "evaluation_data", "repository_context_24.jsonl")
        loaded = load_jsonl(path)
        validate_repository_context_dataset(loaded)
        self.assertEqual(dataset_fingerprint(generate_repository_context_cases()), dataset_fingerprint(loaded))

    def test_dataset_round_trip_has_stable_fingerprint(self):
        cases = generate_repository_context_cases()
        handle, path = tempfile.mkstemp(suffix=".jsonl")
        os.close(handle)
        try:
            with open(path, "w", encoding="utf-8") as output:
                for case in cases:
                    output.write(json.dumps(case, ensure_ascii=False) + "\n")
            loaded = load_jsonl(path)
            self.assertEqual(dataset_fingerprint(cases), dataset_fingerprint(loaded))
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
