"""Paired Diff-only / repository-context replay through the real Coordinator.

The fixture transport contains source snapshots only. Truth labels and pair
metadata are consumed by the scorer, never passed to the specialist factory.
"""
import hashlib
import json
import math
import random
import statistics
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Callable, Dict, List, Optional

from .agents import MultiAgentCoordinator
from .context_manager import ContextManager
from .diff_parser import parse_unified_diff
from .evaluation_harness import EndToEndEvaluationHarness, dataset_fingerprint
from .repository_context import RepositoryContextSession
from .repository_context_benchmark import validate_repository_context_dataset
from .reviewer import ReliabilityRuleReviewer, Reviewer, SecurityRuleReviewer


# Common, label-independent output contract for both arms. Existing rule IDs
# are still accepted by the scorer's rule-to-CWE mapping.
EVALUATION_PROMPT = (
    "You are a senior secure code reviewer. Report only actionable defects "
    "introduced by added lines, not hypothetical risks or pre-existing unused code. "
    "Use a standard CWE identifier (for example CWE-89) as rule_id when applicable. "
    "Anchor findings and primary evidence to an added line. Use available repository "
    "tools when the implementation or contract of a called symbol is needed. "
    "For cross-file claims quote exact tool-returned supporting_evidence with path, "
    "line and content. Do not invent dependency contents when context is unavailable."
)


@dataclass(frozen=True)
class ContextEvaluationOptions:
    agent_max_workers: int = 4
    agent_retries: int = 1
    collaboration_rounds: int = 2
    agent_loop_max_steps: int = 4
    agent_loop_timeout_seconds: int = 45
    context_max_tokens: int = 12000
    context_reserved_tokens: int = 2500
    max_files: int = 6
    max_total_bytes: int = 64 * 1024
    max_file_bytes: int = 16 * 1024
    max_lines: int = 200
    max_results: int = 20


class SnapshotRepositoryClient:
    """Read-only in-memory equivalent of GitHubClient.get_file; no network IO."""

    def __init__(self, repository: str, ref: str, files: Dict[str, str]):
        self.repository = repository
        self.ref = ref
        self._files = MappingProxyType(dict(files))
        self.reads = []
        self._lock = threading.Lock()

    def get_file(self, repository: str, path: str, ref: str) -> dict:
        if repository != self.repository or ref != self.ref:
            raise ValueError("snapshot repository or ref mismatch")
        if path not in self._files:
            raise FileNotFoundError("file is not present in this snapshot")
        with self._lock:
            self.reads.append(path)
        return {"decoded_content": self._files[path]}


class ContextInspectionProbe(Reviewer):
    """Smoke-test agent: exercises the tools, but does not detect any defects."""

    name = "context-inspection-probe"
    domains = ("security", "reliability", "correctness", "regression")

    def review(self, diff, parsed):
        return []

    def agent_step(self, state):
        names = {item["name"] for item in state["available_tools"]}
        observations = state.get("observations") or []
        if "read_repository_file" not in names:
            return {"action": "final", "findings": []}
        if not observations:
            path = state["parsed"].files[0]
        elif len(observations) == 1:
            result = json.loads(observations[0].get("result", "{}"))
            paths = RepositoryContextSession._direct_import_paths(
                state["parsed"].files[0], result.get("content", ""),
            )
            if not paths:
                return {"action": "final", "findings": []}
            path = paths[0]
        else:
            return {"action": "final", "findings": []}
        return {
            "action": "tool", "tool": "read_repository_file",
            "arguments": {"path": path},
        }


class _EventJournal:
    """Implements only the bus persistence port; no database or production state."""

    def __init__(self):
        self.messages = []

    def record_agent_message(self, task_id, message):
        # CollaborationBus serializes calls under its lock.
        self.messages.append(message)


class _ObservedSpecialist(Reviewer):
    def __init__(self, reviewer):
        if not callable(getattr(reviewer, "agent_step", None)):
            raise TypeError("context evaluation requires an agent_step specialist")
        self.reviewer = reviewer
        self.name = reviewer.name
        self.domains = getattr(reviewer, "domains", ())
        self.step_calls = 0
        self._lock = threading.Lock()

    def review(self, diff, parsed):
        return self.reviewer.review(diff, parsed)

    def agent_step(self, state):
        with self._lock:
            self.step_calls += 1
        return self.reviewer.agent_step(state)


class _CapturedResult(Reviewer):
    name = "captured-coordinator-result"

    def __init__(self, findings, error):
        self.findings, self.error = findings, error

    def review(self, diff, parsed):
        if self.error:
            raise RuntimeError(self.error)
        return self.findings


class RepositoryContextEvaluationHarness:
    def __init__(
        self, specialist_factory: Callable[[], Reviewer], mode: str = "llm",
        options: Optional[ContextEvaluationOptions] = None,
        model_metadata: Optional[dict] = None,
    ):
        if mode not in {"llm", "smoke"}:
            raise ValueError("evaluation mode must be llm or smoke")
        self.specialist_factory = specialist_factory
        self.mode = mode
        self.options = options or ContextEvaluationOptions()
        metadata = model_metadata or {}
        # Deliberately do not persist endpoint credentials or request headers.
        self.model_metadata = {
            key: metadata[key] for key in ("provider", "model", "temperature", "prompt_sha256")
            if key in metadata
        }
        self.scorer = EndToEndEvaluationHarness(line_tolerance=0)

    def _run_case(self, case: dict, enabled: bool, repeat: int) -> dict:
        started = time.monotonic()
        parsed = parse_unified_diff(case["diff"])
        options = self.options
        client = SnapshotRepositoryClient(
            case["repository"], case["head_sha"], case["repository_files"],
        )
        context = None
        if enabled:
            context = RepositoryContextSession(
                client, case["repository"], case["head_sha"], parsed.files,
                max_files=options.max_files, max_total_bytes=options.max_total_bytes,
                max_file_bytes=options.max_file_bytes, max_lines=options.max_lines,
                max_results=options.max_results,
            )
        journal = _EventJournal()
        # A fresh model, Coordinator, ContextManager and snapshot per arm/case.
        specialist = _ObservedSpecialist(self.specialist_factory())
        coordinator = MultiAgentCoordinator(
            [SecurityRuleReviewer(), ReliabilityRuleReviewer(), specialist],
            max_workers=options.agent_max_workers, store=journal,
            agent_retries=options.agent_retries,
            collaboration_rounds=options.collaboration_rounds,
            context_manager=ContextManager(
                options.context_max_tokens, options.context_reserved_tokens,
            ),
            memory_manager=None,
            agent_loop_max_steps=options.agent_loop_max_steps,
            agent_loop_timeout_seconds=options.agent_loop_timeout_seconds,
        )
        findings, error, summary = [], None, {}
        try:
            findings = coordinator.review_with_context(
                "isolated-evaluation", case["diff"], parsed,
                repository=case["repository"], tenant_id="evaluation",
                repository_context=context,
            )
            summary = coordinator.collaboration_summary("isolated-evaluation")
        except Exception as exc:
            # Exception bodies from providers may contain credentials or prompts.
            error = "review failed (%s)" % type(exc).__name__
        event_counts = Counter(item["kind"] for item in journal.messages)
        if event_counts["agent_failure"] or event_counts["assignment_handoff"]:
            error = error or "agent failure or fallback occurred; not scored as a clean success"
        used_related_context = any(path not in parsed.files for path in client.reads)
        if self.mode == "smoke" and enabled and not used_related_context:
            error = error or "inspection probe did not reach a related source file"
        scored = self.scorer.run(_CapturedResult(findings, error), [case])["case_results"][0]
        scored.update({
            "repeat": repeat, "pair_id": case["pair_id"], "variant": case["variant"],
            "family": case["context_expectation"]["family"],
            "duration_seconds": round(time.monotonic() - started, 4),
            "model_step_calls": specialist.step_calls,
            "tool_calls": event_counts["agent_loop_observation"],
            "context": context.stats() if context else {"enabled": False},
            "snapshot_reads": list(client.reads),
            "used_related_context": used_related_context,
            "findings": [item.to_dict() for item in findings],
            "collaboration": summary,
        })
        return scored

    def _aggregate(self, records: List[dict]) -> dict:
        durations = sorted(item["duration_seconds"] for item in records)
        result = {
            "executions": len(records),
            "execution_successes": sum(item["execution_success"] for item in records),
            "model_step_calls": sum(item["model_step_calls"] for item in records),
            "tool_calls": sum(item["tool_calls"] for item in records),
            "related_context_executions": sum(item["used_related_context"] for item in records),
            "context_bytes_returned": sum(item["context"].get("bytes_returned", 0) for item in records),
            "median_seconds": statistics.median(durations) if durations else None,
            "p95_seconds": durations[math.ceil(len(durations) * .95) - 1] if durations else None,
            "provider_tokens": None,
            "cost": None,
        }
        if self.mode == "smoke":
            return result
        totals = self.scorer._empty_totals()
        for item in records:
            self.scorer._accumulate(totals, item)
        metrics = self.scorer._metrics(totals)
        # This is detection-only evaluation, not automatic-repair evaluation.
        for key in ("safe_fix_rate", "e2e_security_fix_rate", "repair_attempted", "repair_passed", "e2e_successes"):
            metrics.pop(key, None)
        pairs = {}
        for item in records:
            pairs.setdefault((item["pair_id"], item["repeat"]), []).append(item)
        correct_pairs = sum(
            len(pair) == 2 and all(
                item["execution_success"] and item["fn"] == 0 and item["fp"] == 0
                for item in pair
            ) for pair in pairs.values()
        )
        metrics["pair_accuracy"] = round(correct_pairs / len(pairs), 4) if pairs else None
        result["metrics"] = metrics
        return result

    def run(
        self, cases: List[dict], split: str = "validation", repeats: int = 1,
        seed: int = 0, progress: Optional[Callable[[str], None]] = None,
    ) -> dict:
        validate_repository_context_dataset(cases)
        if split not in {"validation", "holdout", "all"} or repeats < 1:
            raise ValueError("invalid split or repeat count")
        selected = [case for case in cases if split == "all" or case["split"] == split]
        if not selected:
            raise ValueError("selected split is empty")
        records = {"diff_only": [], "repository_context": []}
        rng = random.Random(seed)
        for repeat in range(1, repeats + 1):
            order = sorted(selected, key=lambda item: item["id"])
            rng.shuffle(order)
            for index, case in enumerate(order):
                # Alternate which arm runs first to reduce order/time bias.
                arms = [False, True] if (index + repeat) % 2 else [True, False]
                for enabled in arms:
                    name = "repository_context" if enabled else "diff_only"
                    if progress:
                        progress("repeat %d/%d case %d/%d %s" % (
                            repeat, repeats, index + 1, len(order), name,
                        ))
                    records[name].append(self._run_case(case, enabled, repeat))
        arms = {}
        for name, values in records.items():
            arms[name] = {
                "overall": self._aggregate(values),
                "by_split": {
                    part: self._aggregate([item for item in values if item["split"] == part])
                    for part in ("validation", "holdout")
                    if any(item["split"] == part for item in values)
                },
                # Holdout is summarized only; do not add per-case feedback to tuning output.
                "case_results": [
                    item if self.mode == "llm" else {
                        key: item[key] for key in (
                            "id", "repeat", "split", "duration_seconds", "execution_success",
                            "model_step_calls", "tool_calls", "context", "used_related_context", "error",
                        )
                    }
                    for item in values if item["split"] == "validation"
                ],
            }
        comparison = None
        if self.mode == "llm":
            baseline = arms["diff_only"]["overall"]["metrics"]
            candidate = arms["repository_context"]["overall"]["metrics"]
            comparison = {
                key: round(candidate[key] - baseline[key], 4)
                for key in ("precision", "recall", "f1", "high_risk_recall", "clean_accuracy", "pair_accuracy")
            }
        return {
            "schema_version": 1, "mode": self.mode,
            "effectiveness_evaluated": self.mode == "llm",
            "production_effectiveness_proven": False,
            "activation_changed": False,
            "dataset": {
                "sha256": dataset_fingerprint(cases),
                "selected_sha256": dataset_fingerprint(selected),
                "unique_cases": len(selected), "split": split,
                "pairs": len({case["pair_id"] for case in selected}),
                "risk_cases": sum(bool(case["expected_findings"]) for case in selected),
                "clean_cases": sum(not case["expected_findings"] for case in selected),
                "source_kinds": sorted({case["source"]["kind"] for case in selected}),
            },
            "configuration": {
                "model": self.model_metadata, "options": asdict(self.options),
                "repeats": repeats, "seed": seed, "line_tolerance": 0,
                "memory_enabled": False, "skills_enabled": False,
                "path": "Coordinator -> AgentLoop -> quality gates",
            },
            "arms": arms, "metric_deltas": comparison,
            "limitations": [
                "Controlled source snapshots, not real GitHub PR production outcomes.",
                "Synthetic snapshot refs are content digests, not real Git commit objects.",
                "Smoke mode tests wiring only and does not calculate detection-quality metrics.",
                "The current LLM transport does not expose token usage; tokens and cost remain null.",
                "Repeats are repeated measurements of the same cases, not new independent samples.",
                "The paired cases are correlated; the fixture corpus has only 12 pairs, not 24 independent experiments.",
                "The checked-in Holdout is repository-disjoint but not secret or independently annotated.",
                "No tasks, database, GitHub comments, skills or production releases are changed.",
            ],
        }


def prompt_fingerprint(prompt: str = EVALUATION_PROMPT) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()
