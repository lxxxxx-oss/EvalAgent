import json
import unittest
from unittest.mock import patch

from evalagent.models import Finding, Severity
from evalagent.repository_context_benchmark import generate_repository_context_cases
from evalagent.repository_context_evaluation import (
    ContextEvaluationOptions, ContextInspectionProbe,
    RepositoryContextEvaluationHarness, SnapshotRepositoryClient,
)


class SQLFixtureSpecialist(ContextInspectionProbe):
    """Unit-test double reading tool output, never benchmark truth labels."""

    name = "sql-fixture-test-double"
    rule_id = "CWE-89"
    invalid_evidence = False

    def agent_step(self, state):
        forbidden = {"expected_findings", "repository_files", "pair_id", "variant", "context_expectation"}
        assert not forbidden.intersection(state)
        observations = state.get("observations") or []
        if len(observations) < 2:
            return super().agent_step(state)
        content = json.loads(observations[-1]["result"])
        lines = content["content"].splitlines()
        target = next((i for i, line in enumerate(lines, 1) if ' + user_id' in line), None)
        if target is None:
            return {"action": "final", "findings": []}
        changed = state["parsed"].added_lines[0]
        return {"action": "final", "findings": [Finding(
            self.rule_id, Severity.HIGH, "Untrusted user ID reaches SQL concatenation",
            "The newly added call passes user_id to a query built by string concatenation.",
            changed.path, changed.line, changed.content.strip(),
            "Parameterize the query in the imported helper.",
            "Add a regression test for a user ID containing quotes.", .9,
            [{"path": content["path"], "line": target,
              "content": "not present in snapshot" if self.invalid_evidence else lines[target - 1].strip()},
             {"path": content["path"], "line": target + 1, "content": lines[target].strip()}],
        )]}


class ContextEvaluationTests(unittest.TestCase):
    def test_snapshot_transport_checks_ref_and_copies_source(self):
        files = {"a.py": "original"}
        client = SnapshotRepositoryClient("org/repo", "a" * 64, files)
        files["a.py"] = "changed"
        self.assertEqual("original", client.get_file("org/repo", "a.py", "a" * 64)["decoded_content"])
        with self.assertRaises(ValueError):
            client.get_file("org/repo", "a.py", "b" * 64)
        with self.assertRaises(ValueError):
            client.get_file("other/repo", "a.py", "a" * 64)
        with self.assertRaises(FileNotFoundError):
            client.get_file("org/repo", "missing.py", "a" * 64)

    def test_smoke_exercises_real_tools_without_quality_claims_or_network(self):
        with patch("urllib.request.urlopen", side_effect=AssertionError("network forbidden")):
            report = RepositoryContextEvaluationHarness(ContextInspectionProbe, "smoke").run(
                generate_repository_context_cases(), split="all",
            )
        self.assertFalse(report["effectiveness_evaluated"])
        self.assertIsNone(report["metric_deltas"])
        baseline = report["arms"]["diff_only"]["overall"]
        candidate = report["arms"]["repository_context"]["overall"]
        self.assertEqual(0, baseline["tool_calls"])
        self.assertEqual(0, baseline["related_context_executions"])
        self.assertEqual(24, candidate["related_context_executions"])
        self.assertEqual(24, candidate["execution_successes"])
        self.assertNotIn("metrics", candidate)
        self.assertIsNone(candidate["provider_tokens"])

    def test_paired_scoring_uses_the_same_coordinator_and_isolated_sessions(self):
        created = []

        def factory():
            value = SQLFixtureSpecialist()
            created.append(value)
            return value

        report = RepositoryContextEvaluationHarness(factory).run(
            generate_repository_context_cases()[:2], repeats=2,
        )
        self.assertEqual(8, len({id(value) for value in created}))
        baseline = report["arms"]["diff_only"]["overall"]["metrics"]
        candidate = report["arms"]["repository_context"]["overall"]["metrics"]
        self.assertEqual(0, baseline["tp"])
        self.assertEqual(2, candidate["tp"])
        self.assertEqual(0, candidate["fp"])
        self.assertEqual(1, candidate["pair_accuracy"])
        for result in report["arms"]["repository_context"]["case_results"]:
            self.assertEqual(2, result["context"]["files_loaded"])
            self.assertEqual(
                1 if result["variant"] == "risk" else 0,
                result["collaboration"]["approved_findings"],
            )
        self.assertFalse(report["production_effectiveness_proven"])

    def test_invalid_auxiliary_evidence_is_rejected_by_production_quality_gate(self):
        class InvalidEvidence(SQLFixtureSpecialist):
            invalid_evidence = True

        report = RepositoryContextEvaluationHarness(InvalidEvidence).run(generate_repository_context_cases()[:2])
        candidate = report["arms"]["repository_context"]
        self.assertEqual(0, candidate["overall"]["metrics"]["tp"])
        risk = next(item for item in candidate["case_results"] if item["variant"] == "risk")
        self.assertEqual(1, risk["collaboration"]["rejected_findings"])

    def test_wrong_risk_category_is_a_false_positive_and_a_miss(self):
        class WrongCategory(SQLFixtureSpecialist):
            rule_id = "CWE-78"

        report = RepositoryContextEvaluationHarness(WrongCategory).run(generate_repository_context_cases()[:2])
        metrics = report["arms"]["repository_context"]["overall"]["metrics"]
        self.assertEqual((0, 1, 1), (metrics["tp"], metrics["fp"], metrics["fn"]))

    def test_existing_sql_rule_id_also_passes_with_verified_dependency_evidence(self):
        class ExistingRule(SQLFixtureSpecialist):
            rule_id = "SEC-SQL-CONCAT"

        report = RepositoryContextEvaluationHarness(ExistingRule).run(generate_repository_context_cases()[:2])
        self.assertEqual(1, report["arms"]["repository_context"]["overall"]["metrics"]["tp"])

    def test_model_failure_fallback_does_not_count_as_a_correct_clean_case(self):
        class FailingSpecialist(ContextInspectionProbe):
            def agent_step(self, state):
                raise RuntimeError("secret-token-do-not-persist")

        report = RepositoryContextEvaluationHarness(
            FailingSpecialist, options=ContextEvaluationOptions(agent_retries=0),
        ).run(generate_repository_context_cases()[:2])
        for arm in report["arms"].values():
            self.assertEqual(0, arm["overall"]["execution_successes"])
            self.assertEqual(0, arm["overall"]["metrics"]["clean_accuracy"])
        self.assertNotIn("secret-token-do-not-persist", json.dumps(report))

    def test_step_exhaustion_is_not_a_successful_empty_result(self):
        report = RepositoryContextEvaluationHarness(
            ContextInspectionProbe, options=ContextEvaluationOptions(
                agent_retries=0, agent_loop_max_steps=1,
            ),
        ).run(generate_repository_context_cases()[:2])
        self.assertEqual(0, report["arms"]["repository_context"]["overall"]["execution_successes"])
        self.assertEqual(2, report["arms"]["diff_only"]["overall"]["execution_successes"])

    def test_holdout_only_has_aggregates_and_no_credentials(self):
        report = RepositoryContextEvaluationHarness(
            ContextInspectionProbe, "smoke", model_metadata={"api_key": "do-not-persist"},
        ).run(generate_repository_context_cases(), split="holdout")
        for arm in report["arms"].values():
            self.assertEqual([], arm["case_results"])
            self.assertEqual({"holdout"}, set(arm["by_split"]))
        self.assertNotIn("do-not-persist", json.dumps(report))


if __name__ == "__main__":
    unittest.main()
