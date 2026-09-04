"""Controlled cross-file cases for repository-context evaluation.

Every pair has the same PR diff.  Only the directly imported repository file
changes between the risky and clean variants, so a reviewer that sees only the
diff cannot distinguish them reliably.
"""
import difflib
import hashlib
import json
import re
from typing import Dict, List

from .diff_parser import HUNK, parse_unified_diff
from .evaluation_harness import validate_case
from .repository_context import REPOSITORY, RepositoryContextSession, normalize_source_path


def _unified_diff(path: str, before: str, after: str) -> str:
    return "".join(difflib.unified_diff(
        before.splitlines(True), after.splitlines(True),
        fromfile="a/" + path, tofile="b/" + path, n=3,
    ))


def _pair_specs() -> List[dict]:
    return [
        {
            "key": "sql-helper", "repository": "fixture/context-validation-api",
            "split": "validation", "family": "cross-file-input-flow",
            "changed_path": "app/api.py", "related_path": "app/user_store.py",
            "before": (
                "from app.user_store import find_user\n\n"
                "def get_user(user_id):\n    return {'id': user_id}\n"
            ),
            "after": (
                "from app.user_store import find_user\n\n"
                "def get_user(user_id):\n    return find_user(user_id)\n"
            ),
            "needle": "return find_user(user_id)", "symbol": "find_user",
            "risk_related": (
                "def find_user(user_id):\n"
                "    query = \"SELECT * FROM users WHERE id=\" + user_id\n"
                "    return db.execute(query).fetchone()\n"
            ),
            "clean_related": (
                "def find_user(user_id):\n"
                "    return db.execute(\n"
                "        \"SELECT * FROM users WHERE id=?\", (user_id,)\n"
                "    ).fetchone()\n"
            ),
            "rule_id": "SEC-SQL-CONCAT", "cwe": "CWE-89", "severity": "high",
        },
        {
            "key": "nullable-profile", "repository": "fixture/context-validation-api",
            "split": "validation", "family": "cross-file-return-contract",
            "changed_path": "app/profile_api.py", "related_path": "app/profile_store.py",
            "before": (
                "from app.profile_store import load_profile\n\n"
                "def email_for(user_id):\n    return user_id\n"
            ),
            "after": (
                "from app.profile_store import load_profile\n\n"
                "def email_for(user_id):\n    return load_profile(user_id).email\n"
            ),
            "needle": "return load_profile(user_id).email", "symbol": "load_profile",
            "risk_related": (
                "def load_profile(user_id):\n"
                "    return profiles.get(user_id)  # Missing users return None.\n"
            ),
            "clean_related": (
                "from types import SimpleNamespace\n\n"
                "def load_profile(user_id):\n"
                "    return SimpleNamespace(email=emails.get(user_id, ''))\n"
            ),
            "rule_id": "REL-NULL-DEREFERENCE", "cwe": "CWE-476",
            "severity": "medium",
        },
        {
            "key": "project-authorization",
            "repository": "fixture/context-validation-auth", "split": "validation",
            "family": "cross-file-authorization", "changed_path": "app/projects.py",
            "related_path": "app/project_service.py",
            "before": (
                "from app.project_service import remove_project\n\n"
                "def delete_project(project_id, actor):\n    return False\n"
            ),
            "after": (
                "from app.project_service import remove_project\n\n"
                "def delete_project(project_id, actor):\n"
                "    return remove_project(project_id, actor)\n"
            ),
            "needle": "return remove_project(project_id, actor)",
            "symbol": "remove_project",
            "risk_related": (
                "def remove_project(project_id, actor):\n"
                "    projects.delete(project_id)\n    return True\n"
            ),
            "clean_related": (
                "def remove_project(project_id, actor):\n"
                "    if not actor.can_admin(project_id):\n"
                "        raise PermissionError(project_id)\n"
                "    projects.delete(project_id)\n    return True\n"
            ),
            "rule_id": "SEC-MISSING-AUTH", "cwe": "CWE-862", "severity": "high",
        },
        {
            "key": "invoice-ownership",
            "repository": "fixture/context-validation-auth", "split": "validation",
            "family": "cross-file-authorization", "changed_path": "app/invoices.py",
            "related_path": "app/invoice_service.py",
            "before": (
                "from app.invoice_service import download_invoice\n\n"
                "def download(invoice_id, actor):\n    return None\n"
            ),
            "after": (
                "from app.invoice_service import download_invoice\n\n"
                "def download(invoice_id, actor):\n"
                "    return download_invoice(invoice_id, actor)\n"
            ),
            "needle": "return download_invoice(invoice_id, actor)",
            "symbol": "download_invoice",
            "risk_related": (
                "def download_invoice(invoice_id, actor):\n"
                "    return invoices.read(invoice_id)\n"
            ),
            "clean_related": (
                "def download_invoice(invoice_id, actor):\n"
                "    invoice = invoices.read(invoice_id)\n"
                "    if invoice.owner_id != actor.id:\n"
                "        raise PermissionError(invoice_id)\n"
                "    return invoice\n"
            ),
            "rule_id": "SEC-BROKEN-OBJECT-AUTH", "cwe": "CWE-862",
            "severity": "high",
        },
        {
            "key": "file-handle", "repository": "fixture/context-validation-runtime",
            "split": "validation", "family": "cross-file-resource-lifecycle",
            "changed_path": "app/importer.py", "related_path": "app/file_reader.py",
            "before": (
                "from app.file_reader import read_header\n\n"
                "def import_file(path):\n    return path\n"
            ),
            "after": (
                "from app.file_reader import read_header\n\n"
                "def import_file(path):\n    return read_header(path)\n"
            ),
            "needle": "return read_header(path)", "symbol": "read_header",
            "risk_related": (
                "open_handles = []\n\n"
                "def read_header(path):\n"
                "    handle = open(path, encoding='utf-8')\n"
                "    open_handles.append(handle)\n"
                "    return handle.readline()\n"
            ),
            "clean_related": (
                "def read_header(path):\n"
                "    with open(path, encoding='utf-8') as handle:\n"
                "        return handle.readline()\n"
            ),
            "rule_id": "REL-RESOURCE-LEAK", "cwe": "CWE-772",
            "severity": "medium",
        },
        {
            "key": "timeout-unit", "repository": "fixture/context-validation-runtime",
            "split": "validation", "family": "cross-file-configuration",
            "changed_path": "app/client.py", "related_path": "app/config.py",
            "before": (
                "import app.config as config\nimport requests\n\n"
                "def fetch(url):\n    return requests.get(url)\n"
            ),
            "after": (
                "import app.config as config\nimport requests\n\n"
                "def fetch(url):\n"
                "    return requests.get(url, timeout=config.REQUEST_TIMEOUT)\n"
            ),
            "needle": "return requests.get(url, timeout=config.REQUEST_TIMEOUT)",
            "symbol": "REQUEST_TIMEOUT",
            "risk_related": "# Value copied from a millisecond-based client.\nREQUEST_TIMEOUT = 5000\n",
            "clean_related": "# requests timeout is expressed in seconds.\nREQUEST_TIMEOUT = 5\n",
            "rule_id": "REL-CONFIG-UNIT-MISMATCH", "cwe": "CWE-400",
            "severity": "medium",
        },
        {
            "key": "required-locale",
            "repository": "fixture/context-validation-contract", "split": "validation",
            "family": "cross-file-call-contract", "changed_path": "app/orders.py",
            "related_path": "app/receipts.py",
            "before": (
                "from app.receipts import queue_receipt\n\n"
                "def complete(order):\n    return order\n"
            ),
            "after": (
                "from app.receipts import queue_receipt\n\n"
                "def complete(order):\n    return queue_receipt(order)\n"
            ),
            "needle": "return queue_receipt(order)", "symbol": "queue_receipt",
            "risk_related": (
                "def queue_receipt(order, locale):\n"
                "    return jobs.enqueue(order, locale)\n"
            ),
            "clean_related": (
                "def queue_receipt(order, locale='en'):\n"
                "    return jobs.enqueue(order, locale)\n"
            ),
            "rule_id": "REL-CALL-CONTRACT", "cwe": "CWE-628",
            "severity": "medium",
        },
        {
            "key": "missing-flag",
            "repository": "fixture/context-validation-contract", "split": "validation",
            "family": "cross-file-return-contract", "changed_path": "app/features.py",
            "related_path": "app/flag_store.py",
            "before": (
                "from app.flag_store import load_flags\n\n"
                "def review_enabled():\n    return False\n"
            ),
            "after": (
                "from app.flag_store import load_flags\n\n"
                "def review_enabled():\n"
                "    return load_flags()['review_enabled']\n"
            ),
            "needle": "return load_flags()['review_enabled']", "symbol": "load_flags",
            "risk_related": "def load_flags():\n    return {'autofix_enabled': False}\n",
            "clean_related": "def load_flags():\n    return {'review_enabled': False}\n",
            "rule_id": "REL-RETURN-CONTRACT", "cwe": "CWE-248",
            "severity": "medium",
        },
        {
            "key": "report-command",
            "repository": "fixture/context-holdout-security", "split": "holdout",
            "family": "cross-file-input-flow", "changed_path": "handlers/reports.py",
            "related_path": "handlers/exporter.py",
            "before": (
                "from handlers.exporter import export_report\n\n"
                "def report(request):\n    return request.query['name']\n"
            ),
            "after": (
                "from handlers.exporter import export_report\n\n"
                "def report(request):\n"
                "    return export_report(request.query['name'])\n"
            ),
            "needle": "return export_report(request.query['name'])",
            "symbol": "export_report",
            "risk_related": (
                "import subprocess\n\n"
                "def export_report(name):\n"
                "    return subprocess.run('report ' + name, shell=True)\n"
            ),
            "clean_related": (
                "import subprocess\n\n"
                "def export_report(name):\n"
                "    return subprocess.run(['report', name], check=True)\n"
            ),
            "rule_id": "SEC-SUBPROCESS-SHELL", "cwe": "CWE-78", "severity": "high",
        },
        {
            "key": "document-path",
            "repository": "fixture/context-holdout-security", "split": "holdout",
            "family": "cross-file-input-flow", "changed_path": "handlers/documents.py",
            "related_path": "handlers/document_store.py",
            "before": (
                "from handlers.document_store import read_document\n\n"
                "def document(request):\n    return request.query['name']\n"
            ),
            "after": (
                "from handlers.document_store import read_document\n\n"
                "def document(request):\n"
                "    return read_document(request.query['name'])\n"
            ),
            "needle": "return read_document(request.query['name'])",
            "symbol": "read_document",
            "risk_related": (
                "from pathlib import Path\nBASE = Path('/srv/documents')\n\n"
                "def read_document(name):\n    return (BASE / name).read_text()\n"
            ),
            "clean_related": (
                "from pathlib import Path\nBASE = Path('/srv/documents').resolve()\n\n"
                "def read_document(name):\n"
                "    target = (BASE / name).resolve()\n"
                "    if BASE not in target.parents:\n        raise ValueError(name)\n"
                "    return target.read_text()\n"
            ),
            "rule_id": "SEC-PATH-TRAVERSAL", "cwe": "CWE-22", "severity": "high",
        },
        {
            "key": "balance-transfer",
            "repository": "fixture/context-holdout-reliability", "split": "holdout",
            "family": "cross-file-transaction", "changed_path": "jobs/payments.py",
            "related_path": "jobs/ledger.py",
            "before": (
                "from jobs.ledger import transfer_balance\n\n"
                "def transfer(source, target, amount):\n    return False\n"
            ),
            "after": (
                "from jobs.ledger import transfer_balance\n\n"
                "def transfer(source, target, amount):\n"
                "    return transfer_balance(source, target, amount)\n"
            ),
            "needle": "return transfer_balance(source, target, amount)",
            "symbol": "transfer_balance",
            "risk_related": (
                "# Each ledger operation commits immediately; credit may fail.\n"
                "def transfer_balance(source, target, amount):\n"
                "    ledger.debit(source, amount)\n"
                "    ledger.credit(target, amount)\n    return True\n"
            ),
            "clean_related": (
                "# transaction() rolls back both operations if either raises.\n"
                "def transfer_balance(source, target, amount):\n"
                "    with ledger.transaction():\n"
                "        ledger.debit(source, amount)\n"
                "        ledger.credit(target, amount)\n    return True\n"
            ),
            "rule_id": "REL-NONATOMIC-TRANSFER", "cwe": "CWE-755",
            "severity": "high",
        },
        {
            "key": "delivery-retry",
            "repository": "fixture/context-holdout-reliability", "split": "holdout",
            "family": "cross-file-retry", "changed_path": "jobs/delivery.py",
            "related_path": "jobs/retry.py",
            "before": (
                "from jobs.retry import deliver_with_retry\n\n"
                "def deliver(message):\n    return False\n"
            ),
            "after": (
                "from jobs.retry import deliver_with_retry\n\n"
                "def deliver(message):\n    return deliver_with_retry(message)\n"
            ),
            "needle": "return deliver_with_retry(message)",
            "symbol": "deliver_with_retry",
            "risk_related": (
                "def deliver_with_retry(message):\n    while True:\n"
                "        if transport.send(message):\n            return True\n"
            ),
            "clean_related": (
                "def deliver_with_retry(message):\n    for attempt in range(3):\n"
                "        if transport.send(message):\n            return True\n"
                "    return False\n"
            ),
            "rule_id": "REL-UNBOUNDED-RETRY", "cwe": "CWE-835",
            "severity": "medium",
        },
    ]


def _commit_sha(repository: str, key: str, variant: str, files: Dict[str, str]) -> str:
    # Synthetic immutable snapshot identifier, not an actual Git commit object.
    payload = json.dumps([repository, key, variant, files], sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_repository_context_case(case: dict) -> None:
    validate_case(case)
    if case.get("schema_version") != 1:
        raise ValueError("unsupported repository context schema version")
    if (case.get("source") or {}).get("kind") != "synthetic-controlled-cross-file":
        raise ValueError("repository context fixture must declare its synthetic provenance")
    if not REPOSITORY.fullmatch(str(case["repository"])):
        raise ValueError("repository must be owner/name")
    if not isinstance(case.get("pair_id"), str) or not case["pair_id"]:
        raise ValueError("pair_id is required")
    files = case.get("repository_files")
    if not isinstance(files, dict) or len(files) < 2:
        raise ValueError("repository context case requires at least two repository files")
    if not re.fullmatch(r"[0-9a-f]{64}", str(case.get("head_sha", ""))):
        raise ValueError("repository context case requires a SHA-256 snapshot id")
    for path, content in files.items():
        if not isinstance(path, str) or normalize_source_path(path) != path:
            raise ValueError("repository file paths must be normalized safe paths")
        if not isinstance(content, str):
            raise ValueError("repository file content must be text")
    if case["head_sha"] != _commit_sha(
        case["repository"], case["pair_id"], case.get("variant", ""), files,
    ):
        raise ValueError("snapshot id does not match repository content")
    parsed = parse_unified_diff(case["diff"])
    changed_paths = set(parsed.files)
    if not changed_paths or not changed_paths.issubset(files):
        raise ValueError("repository context case must include every changed file")
    for line in parsed.added_lines:
        snapshot_lines = files[line.path].splitlines()
        if not (1 <= line.line <= len(snapshot_lines)) or snapshot_lines[line.line - 1] != line.content:
            raise ValueError("Diff added line does not match the repository snapshot")
    current_path, cursor = "", None
    for raw in case["diff"].splitlines():
        if raw.startswith("+++ b/"):
            current_path, cursor = raw[6:], None
        elif HUNK.match(raw):
            cursor = int(HUNK.match(raw).group(1))
        elif cursor is not None and raw.startswith((" ", "+")):
            lines = files.get(current_path, "").splitlines()
            if not (1 <= cursor <= len(lines)) or lines[cursor - 1] != raw[1:]:
                raise ValueError("Diff context does not match the repository snapshot")
            cursor += 1
    expectation = case.get("context_expectation") or {}
    related_path = expectation.get("related_path")
    if related_path not in files or related_path in changed_paths:
        raise ValueError("repository context case requires an unchanged related file")
    direct_imports = set()
    for changed_path in changed_paths:
        direct_imports.update(RepositoryContextSession._direct_import_paths(
            changed_path, files[changed_path],
        ))
    if related_path not in direct_imports:
        raise ValueError("related file must be a direct local import of the changed file")
    if case.get("variant") not in {"risk", "clean"}:
        raise ValueError("repository context case variant must be risk or clean")
    if bool(case["expected_findings"]) != (case["variant"] == "risk"):
        raise ValueError("variant does not match expected findings")


def validate_repository_context_dataset(cases: List[dict]) -> None:
    """Validate pair integrity and split isolation, including loaded JSONL data."""
    if not cases:
        raise ValueError("repository context dataset must not be empty")
    ids, repositories, pairs = set(), {}, {}
    for case in cases:
        validate_repository_context_case(case)
        if case["id"] in ids:
            raise ValueError("duplicate case id")
        ids.add(case["id"])
        previous = repositories.setdefault(case["repository"], case["split"])
        if previous != case["split"]:
            raise ValueError("repository appears in both validation and holdout")
        pairs.setdefault(case["pair_id"], []).append(case)
    for pair in pairs.values():
        if len(pair) != 2 or {item["variant"] for item in pair} != {"risk", "clean"}:
            raise ValueError("each pair requires exactly one risk and one clean case")
        left, right = pair
        for key in ("diff", "repository", "split", "context_expectation"):
            if left[key] != right[key]:
                raise ValueError("paired cases disagree on %s" % key)
        related = left["context_expectation"]["related_path"]
        left_files, right_files = left["repository_files"], right["repository_files"]
        if left_files.keys() != right_files.keys() or {
            path for path in left_files if left_files[path] != right_files[path]
        } != {related}:
            raise ValueError("paired snapshots must differ only in the related file")


def generate_repository_context_cases() -> List[dict]:
    """Return 24 paired cases: 16 Validation and 8 repository-disjoint Holdout."""
    cases = []
    sequence = 1
    for spec in _pair_specs():
        diff = _unified_diff(spec["changed_path"], spec["before"], spec["after"])
        added = parse_unified_diff(diff).added_lines
        target = next(
            item for item in added if item.content.strip() == spec["needle"]
        )
        for variant, related in (
            ("risk", spec["risk_related"]), ("clean", spec["clean_related"]),
        ):
            files = {
                spec["changed_path"]: spec["after"],
                spec["related_path"]: related,
            }
            expected = []
            if variant == "risk":
                expected = [{
                    "path": spec["changed_path"],
                    "start_line": target.line, "end_line": target.line,
                    "rule_id": spec["rule_id"], "cwe": spec["cwe"],
                    "severity": spec["severity"],
                }]
            case = {
                "schema_version": 1,
                "id": "context-%04d" % sequence,
                "pair_id": spec["key"], "variant": variant,
                "repository": spec["repository"],
                "pull_request": 2000 + sequence,
                "split": spec["split"],
                "head_sha": _commit_sha(
                    spec["repository"], spec["key"], variant, files,
                ),
                "source": {
                    "kind": "synthetic-controlled-cross-file",
                    "generator": "evalagent-repository-context-v1",
                    "public_url": None,
                },
                "diff": diff, "repository_files": files,
                "context_expectation": {
                    "changed_path": spec["changed_path"],
                    "related_path": spec["related_path"],
                    "symbol": spec["symbol"], "family": spec["family"],
                },
                "expected_findings": expected, "repair_validation": {},
            }
            validate_repository_context_case(case)
            cases.append(case)
            sequence += 1
    if len(cases) != 24:
        raise AssertionError("repository context benchmark must contain 24 cases")
    validate_repository_context_dataset(cases)
    return cases
