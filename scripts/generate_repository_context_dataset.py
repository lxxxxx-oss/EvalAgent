"""Generate the controlled 24-case repository-context JSONL dataset."""
import argparse
import json
import os
import sys


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from evalagent.evaluation_harness import dataset_fingerprint  # noqa: E402
from evalagent.repository_context_benchmark import (  # noqa: E402
    generate_repository_context_cases,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        default=os.path.join(
            ROOT, "evaluation_data", "repository_context_24.jsonl",
        ),
    )
    args = parser.parse_args()
    cases = generate_repository_context_cases()
    os.makedirs(os.path.dirname(os.path.abspath(args.dataset)), exist_ok=True)
    with open(args.dataset, "w", encoding="utf-8", newline="\n") as handle:
        for case in cases:
            handle.write(json.dumps(case, ensure_ascii=False, sort_keys=True) + "\n")
    print("dataset:", args.dataset)
    print("cases:", len(cases))
    print("sha256:", dataset_fingerprint(cases))


if __name__ == "__main__":
    main()
