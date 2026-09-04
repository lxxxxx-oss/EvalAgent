import os
import tempfile
import unittest

from evalagent.agents import EvidenceAgent, MultiAgentCoordinator
from evalagent.config import Settings
from evalagent.diff_parser import parse_unified_diff
from evalagent.models import Finding, Severity
from evalagent.repository_context import RepositoryContextSession
from evalagent.service import ReviewService


REF = "a" * 40
DIFF = (
    "--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-old\n"
    "+execute_command(user_input)\n"
)


class FakeGitHubClient:
    def __init__(self, files):
        self.files = files
        self.calls = []

    def get_file(self, repository, path, ref):
        self.calls.append((repository, path, ref))
        if path not in self.files:
            raise RuntimeError("not found")
        return {"decoded_content": self.files[path]}


class RepositoryContextTests(unittest.TestCase):
    def session(self, **overrides):
        files = {
            "app.py": (
                "from utils.command import execute_command\n\n"
                "result = execute_command(user_input)\n"
            ),
            "utils/command.py": (
                "def execute_command(value):\n"
                "    subprocess.run(value, shell=True)\n"
            ),
        }
        options = {
            "changed_paths": ["app.py"], "max_files": 4,
            "max_total_bytes": 8192, "max_file_bytes": 4096,
            "max_lines": 100, "max_results": 20,
        }
        options.update(overrides)
        client = FakeGitHubClient(files)
        return RepositoryContextSession(
            client, "org/repo", REF, **options
        ), client

    def test_reads_only_safe_source_paths_at_the_pinned_commit(self):
        context, client = self.session()

        result = context.read_file("app.py", 1, 2)
        traversal = context.read_file("../.env", 1, 1)
        secret = context.read_file("config/.env.production", 1, 1)
        unrelated = context.read_file("unrelated.py", 1, 1)

        self.assertTrue(result["found"])
        self.assertEqual(REF, result["ref"])
        self.assertIn("execute_command", result["content"])
        self.assertFalse(traversal["found"])
        self.assertFalse(secret["found"])
        self.assertFalse(unrelated["found"])
        self.assertEqual([("org/repo", "app.py", REF)], client.calls)

    def test_definition_and_references_follow_one_direct_import(self):
        context, client = self.session()

        definition = context.find_definition("execute_command", "app.py")
        references = context.find_references("execute_command", "app.py")

        self.assertTrue(definition["found"])
        self.assertEqual("utils/command.py", definition["matches"][0]["path"])
        self.assertEqual(1, definition["matches"][0]["line"])
        self.assertGreaterEqual(len(references["matches"]), 3)
        self.assertTrue(all(call[2] == REF for call in client.calls))
        self.assertLessEqual(context.stats()["files_loaded"], 4)

    def test_context_enforces_returned_byte_and_line_budgets(self):
        context, _client = self.session(
            max_total_bytes=24, max_file_bytes=24, max_lines=1
        )

        result = context.read_file("app.py", 1, 50)

        self.assertTrue(result["truncated"])
        self.assertLessEqual(len(result["content"].encode("utf-8")), 24)
        self.assertLessEqual(context.stats()["bytes_returned"], 24)

    def test_supporting_evidence_is_rechecked_against_repository_context(self):
        context, _client = self.session()
        parsed = parse_unified_diff(DIFF)
        finding = Finding(
            "SEC-WRAPPER-CALL", Severity.HIGH, "Dangerous wrapper",
            "The added call forwards untrusted data to a shell-enabled wrapper.",
            "app.py", 1, "execute_command(user_input)",
            "Use an allow-listed command without a shell.",
            "Add a regression test with shell metacharacters.", 0.9,
            [{
                "path": "utils/command.py", "line": 2,
                "content": "subprocess.run(value, shell=True)",
            }],
        )

        valid = EvidenceAgent().reproduce(finding, parsed, context)
        finding.supporting_evidence[0]["content"] = "shell=False"
        invalid = EvidenceAgent().reproduce(finding, parsed, context)

        self.assertTrue(valid.reproducible)
        self.assertFalse(invalid.reproducible)

    def test_agent_loop_can_use_repository_definition_tool(self):
        context, _client = self.session()
        parsed = parse_unified_diff(DIFF)

        class ContextSpecialist:
            name = "context-specialist"
            domains = ("security",)

            def review(self, _diff, _parsed):
                return []

            def agent_step(self, state):
                if not state.get("observations"):
                    names = {item["name"] for item in state["available_tools"]}
                    if "find_definition" not in names:
                        raise AssertionError("repository context tools are unavailable")
                    return {
                        "action": "tool", "tool": "find_definition",
                        "arguments": {
                            "symbol": "execute_command", "from_path": "app.py",
                        },
                    }
                return {"action": "final", "findings": [Finding(
                    "SEC-WRAPPER-CALL", Severity.HIGH, "Dangerous wrapper",
                    "The added call forwards untrusted data to a shell-enabled wrapper.",
                    "app.py", 1, "execute_command(user_input)",
                    "Use an allow-listed command without a shell.",
                    "Add a regression test with shell metacharacters.", 0.9,
                    [{
                        "path": "utils/command.py", "line": 2,
                        "content": "subprocess.run(value, shell=True)",
                    }],
                )]}

        coordinator = MultiAgentCoordinator([ContextSpecialist()])
        findings = coordinator.review_with_context(
            "context-task", DIFF, parsed, repository="org/repo",
            repository_context=context,
        )
        summary = coordinator.collaboration_summary("context-task")

        self.assertEqual(["SEC-WRAPPER-CALL"], [item.rule_id for item in findings])
        self.assertEqual(1, summary["repository_context"]["tool_calls"])
        self.assertEqual(2, summary["agent_loop_steps"])

    def test_known_shell_rule_can_use_pinned_auxiliary_signature_but_still_needs_anchor(self):
        context, _client = self.session()
        finding = Finding(
            "SEC-SUBPROCESS-SHELL", Severity.HIGH, "Cross-file shell call",
            "The added wrapper call reaches a shell-enabled subprocess.",
            "app.py", 1, "execute_command(user_input)",
            "Replace the shell call with a constrained argument list.",
            "Add a test with shell metacharacters.", .9,
        )
        parsed = parse_unified_diff(DIFF)
        self.assertFalse(EvidenceAgent().reproduce(finding, parsed, context).reproducible)
        finding.supporting_evidence = [{
            "path": "utils/command.py", "line": 2,
            "content": "subprocess.run(value, shell=True)",
        }]
        self.assertTrue(EvidenceAgent().reproduce(finding, parsed, context).reproducible)
        self.assertFalse(EvidenceAgent().reproduce(finding, parsed).reproducible)
        finding.evidence = "an invented changed line"
        self.assertFalse(EvidenceAgent().reproduce(finding, parsed, context).reproducible)
        finding.evidence = "execute_command(user_input)"
        finding.supporting_evidence[0]["content"] = 1
        self.assertFalse(EvidenceAgent().reproduce(finding, parsed, context).reproducible)


class RepositoryContextServiceTests(unittest.TestCase):
    def setUp(self):
        handle, self.path = tempfile.mkstemp(suffix=".db")
        os.close(handle)
        self.settings = Settings(
            host="127.0.0.1", port=8080, db_path=self.path,
            max_diff_bytes=10000, max_steps=8, timeout_seconds=10,
            llm_base_url="", llm_api_key="", llm_model="",
            github_webhook_secret="secret", github_token="",
            auto_post_review=False,
        )

    def tearDown(self):
        os.unlink(self.path)

    def test_webhook_persists_head_and_base_commit_for_later_context(self):
        service = ReviewService(self.settings)
        submissions = []
        service.queue.submit = lambda payload, message_id="": submissions.append(
            (payload, message_id)
        ) or message_id
        payload = {
            "action": "opened", "number": 7,
            "repository": {"full_name": "org/repo"},
            "pull_request": {
                "diff_url": "https://example.invalid/pr.diff",
                "issue_url": "https://api.github.invalid/issues/7",
                "head": {"sha": "a" * 40}, "base": {"sha": "b" * 40},
            },
        }
        try:
            result = service.handle_github_pull_request(
                payload, "delivery-context", "c" * 64
            )
            task = service.store.get(result["task_id"])
        finally:
            service.queue.close()

        self.assertEqual("a" * 40, task["input"]["head_sha"])
        self.assertEqual("b" * 40, task["input"]["base_sha"])
        self.assertEqual(result["task_id"], submissions[0][1])

    def test_worker_fetches_diff_by_immutable_compare_refs(self):
        service = ReviewService(self.settings)

        class PinnedClient:
            def __init__(self):
                self.comparisons = []

            def ensure_repository_access(self, _repository):
                return None

            def fetch_comparison_diff(self, repository, base_sha, head_sha):
                self.comparisons.append((repository, base_sha, head_sha))
                return DIFF

            def fetch_diff(self, _url):
                raise AssertionError("moving PR diff URL must not be used")

        client = PinnedClient()
        service.github = client
        task_id = service._create_deferred_task(
            "org/repo", 7, "github-webhook", "default",
            {
                "diff_url": "https://example.invalid/pr.diff",
                "head_sha": "a" * 40, "base_sha": "b" * 40,
            },
        )
        try:
            service._process_queued({
                "task_id": task_id, "repository": "org/repo",
                "pull_request": 7, "tenant_id": "default",
                "diff_url": "https://example.invalid/pr.diff",
            })
            task = service.store.get(task_id)
        finally:
            service.queue.close()

        self.assertEqual("SUCCESS", task["state"])
        self.assertEqual(
            [("org/repo", "b" * 40, "a" * 40)], client.comparisons
        )
        self.assertEqual("a" * 40, task["input"]["head_sha"])

    def test_moving_diff_fallback_disables_mismatched_repository_context(self):
        service = ReviewService(self.settings)

        class FallbackClient:
            def ensure_repository_access(self, _repository):
                return None

            def fetch_comparison_diff(self, _repository, _base_sha, _head_sha):
                raise RuntimeError("compare endpoint unavailable")

            def fetch_diff(self, _url):
                return DIFF

        service.github = FallbackClient()
        task_id = service._create_deferred_task(
            "org/repo", 7, "github-webhook", "default",
            {
                "diff_url": "https://example.invalid/pr.diff",
                "head_sha": "a" * 40, "base_sha": "b" * 40,
            },
        )
        try:
            service._process_queued({
                "task_id": task_id, "repository": "org/repo",
                "pull_request": 7, "tenant_id": "default",
                "diff_url": "https://example.invalid/pr.diff",
            })
            task = service.store.get(task_id)
        finally:
            service.queue.close()

        self.assertEqual("SUCCESS", task["state"])
        self.assertEqual("", task["input"]["head_sha"])
        self.assertIn("pinned Diff unavailable", task["input"]["repository_context_fallback"])


if __name__ == "__main__":
    unittest.main()
