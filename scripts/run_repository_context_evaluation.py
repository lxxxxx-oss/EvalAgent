"""Validate, smoke-test, or run an explicit real-model context A/B evaluation."""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evalagent.evaluation_harness import dataset_fingerprint, load_jsonl  # noqa: E402
from evalagent.repository_context_benchmark import validate_repository_context_dataset  # noqa: E402
from evalagent.repository_context_evaluation import (  # noqa: E402
    ContextEvaluationOptions, ContextInspectionProbe, EVALUATION_PROMPT,
    RepositoryContextEvaluationHarness, prompt_fingerprint,
)


def markdown_report(report):
    dataset = report["dataset"]
    lines = [
        "# 仓库上下文 A/B 评测", "",
        "- 模式：`%s`" % report["mode"],
        "- 数据：%s，%d 条案例（%d 风险 / %d 干净）" % (
            dataset["split"], dataset["unique_cases"], dataset["risk_cases"], dataset["clean_cases"],
        ),
        "- 配对数：%d；每对内样本相关，不能当作相互独立的实验。" % dataset["pairs"],
        "- 重复次数：%d；重复运行不是新增样本。" % report["configuration"]["repeats"],
        "- 数据指纹：`%s`" % dataset["sha256"],
        "- 受控合成仓库快照，不是生产效果或自动上线依据。", "",
    ]
    if not report["effectiveness_evaluated"]:
        lines.extend([
            "本次只验证文件读取、预算和协作链路，没有调用真实 LLM，也不计算检测 F1。", "",
        ])
    for split in ("validation", "holdout"):
        baseline = report["arms"]["diff_only"]["by_split"].get(split)
        candidate = report["arms"]["repository_context"]["by_split"].get(split)
        if baseline is None:
            continue
        lines.extend([
            "## %s" % split.title(), "",
            "| 指标 | 只看 Diff | 带仓库上下文 |", "|---|---:|---:|",
        ])
        for key, label in (
            ("executions", "执行数"), ("execution_successes", "无失败/兜底的执行数"),
            ("model_step_calls", "Agent 决策调用数"), ("tool_calls", "工具调用数"),
            ("related_context_executions", "实际读取关联文件的执行数"),
            ("context_bytes_returned", "上下文返回字节"),
            ("median_seconds", "耗时中位数/秒"), ("p95_seconds", "耗时 P95/秒"),
        ):
            lines.append("| %s | %s | %s |" % (label, baseline[key], candidate[key]))
        if report["effectiveness_evaluated"]:
            for key in ("precision", "recall", "f1", "high_risk_recall", "clean_accuracy", "pair_accuracy"):
                lines.append("| %s | %.1f%% | %.1f%% |" % (
                    key, baseline["metrics"][key] * 100, candidate["metrics"][key] * 100,
                ))
        lines.append("")
    lines.extend([
        "## 边界", "",
        "- Token 和金额：当前传输层未暴露服务商 usage，因此留空，不能用调用次数冒充。",
        "- 复用 Coordinator 与质检，但不经过 Webhook、队列、数据库、GitHub 回写或自动修复。",
        "- 使用同一模型、Prompt、温度和预算；每次创建独立会话，关闭记忆及进化 Skill。",
        "- 判分按新增行精确位置及 CWE 一对一匹配；错误类别、重复 Finding 都不算命中。",
        "- Pair accuracy 要求一对中的风险检出且对应干净案例无误报。",
        "- 模型异常、预算耗尽或兜底按失败计分，不能当作正确的空结果。",
        "- Holdout 只输出聚合结果；数据本身仍是公开的合成样本，不是真正保密的盲测集。",
        "- 验证阶段只运行 Validation；冻结配置后再显式运行 Holdout。", "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(ROOT / "evaluation_data" / "repository_context_24.jsonl"))
    parser.add_argument("--mode", choices=("validate", "smoke", "llm"), default="validate")
    parser.add_argument("--split", choices=("validation", "holdout", "all"), default="validation")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default=str(ROOT / "output" / "repository-context-evaluation"))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    cases = load_jsonl(args.dataset)
    validate_repository_context_dataset(cases)
    if args.mode == "validate":
        print("validated: %d cases; sha256=%s" % (len(cases), dataset_fingerprint(cases)))
        return
    options = ContextEvaluationOptions()
    factory, metadata = ContextInspectionProbe, {}
    if args.mode == "llm":
        # Only this explicit mode resolves credentials or makes model requests.
        from evalagent.config import Settings
        from evalagent.reviewer import OpenAICompatibleReviewer

        settings = Settings.from_env()
        try:
            config = settings.resolved_llm()
        except ValueError as exc:
            parser.error(str(exc))
        if not config:
            parser.error("no LLM configured; set EVALAGENT_LLM_* or a named provider first")
        if config["model"] in {"openrouter/free", "openrouter/auto"}:
            parser.error("A/B evaluation requires a fixed model ID, not an automatic model router")
        options = ContextEvaluationOptions(
            agent_max_workers=settings.agent_max_workers,
            agent_retries=settings.agent_retries,
            collaboration_rounds=settings.collaboration_rounds,
            agent_loop_max_steps=settings.agent_loop_max_steps,
            agent_loop_timeout_seconds=settings.agent_loop_timeout_seconds,
            context_max_tokens=settings.context_max_tokens,
            context_reserved_tokens=settings.context_reserved_tokens,
            max_files=settings.repository_context_max_files,
            max_total_bytes=settings.repository_context_max_bytes,
            max_file_bytes=settings.repository_context_max_file_bytes,
            max_lines=settings.repository_context_max_lines,
            max_results=settings.repository_context_max_results,
        )
        request_timeout = min(settings.timeout_seconds, settings.agent_loop_timeout_seconds)

        def factory():
            return OpenAICompatibleReviewer(
                str(config["base_url"]), str(config["api_key"]), str(config["model"]),
                timeout=request_timeout, system_prompt=EVALUATION_PROMPT,
                provider=str(config["provider"]), extra_headers=dict(config.get("headers") or {}),
            )

        metadata = {
            "provider": config["provider"], "model": config["model"],
            "temperature": 0, "prompt_sha256": prompt_fingerprint(),
        }
    runner = RepositoryContextEvaluationHarness(factory, args.mode, options, metadata)
    report = runner.run(
        cases, args.split, args.repeats, args.seed,
        progress=lambda message: print(message, flush=True),
    )
    report["configuration"]["source_sha256"] = {
        name: hashlib.sha256((ROOT / "evalagent" / name).read_bytes()).hexdigest()
        for name in (
            "agents.py", "runtime.py", "context_manager.py", "reviewer.py",
            "repository_context.py", "repository_context_evaluation.py", "evaluation_harness.py",
        )
    }
    if args.mode == "llm":
        report["configuration"]["request_timeout_seconds"] = request_timeout
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output = Path(args.output_dir) / (stamp + "-" + args.mode)
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    (output / "report.md").write_text(markdown_report(report), encoding="utf-8")
    print("report:", output / "report.json")
    print("effectiveness_evaluated:", report["effectiveness_evaluated"])
    if any(
        arm["overall"]["execution_successes"] != arm["overall"]["executions"]
        for arm in report["arms"].values()
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
