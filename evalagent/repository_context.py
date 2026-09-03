"""Bounded, commit-pinned repository context for model-driven reviewers.

The context session deliberately exposes source text rather than a checkout or
shell.  It reads a small number of files at one immutable commit, follows only
direct local imports, and accounts for every byte returned to an agent.
"""
import os
import posixpath
import re
import threading
from typing import Any, Dict, Iterable, List, Optional, Tuple


REPOSITORY = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
COMMIT_REF = re.compile(r"^[0-9a-fA-F]{7,64}$")
SYMBOL = re.compile(r"^[A-Za-z_$][A-Za-z0-9_$]{0,127}$")
SOURCE_SUFFIXES = frozenset({
    ".c", ".cc", ".cpp", ".cs", ".go", ".h", ".hpp", ".java", ".js",
    ".jsx", ".json", ".kt", ".kts", ".php", ".properties", ".py", ".rb",
    ".rs", ".scala", ".sh", ".sql", ".swift", ".toml", ".ts", ".tsx",
    ".xml", ".yaml", ".yml",
})
SOURCE_NAMES = frozenset({"dockerfile", "gemfile", "makefile", "procfile"})
BLOCKED_DIRECTORIES = frozenset({
    ".git", ".idea", ".venv", ".vscode", "__pycache__", "build", "dist",
    "node_modules", "target", "vendor", "venv",
})
BLOCKED_SUFFIXES = frozenset({
    ".cer", ".crt", ".der", ".key", ".p12", ".pem", ".pfx",
})
BLOCKED_NAMES = frozenset({
    ".env", "id_dsa", "id_ecdsa", "id_ed25519", "id_rsa",
})


def normalize_source_path(path: str) -> str:
    """Return a safe repository-relative source path or raise ValueError."""
    value = str(path or "").strip().replace("\\", "/")
    if not value or "\x00" in value or value.startswith("/"):
        raise ValueError("repository context path must be relative")
    normalized = posixpath.normpath(value)
    if normalized in {"", ".", ".."} or normalized.startswith("../"):
        raise ValueError("repository context path escapes the repository")
    parts = normalized.split("/")
    lowered = [item.lower() for item in parts]
    basename = lowered[-1]
    if any(item in BLOCKED_DIRECTORIES for item in lowered[:-1]):
        raise ValueError("repository context path is in an excluded directory")
    if (
        basename in BLOCKED_NAMES
        or basename.startswith(".env.")
        or os.path.splitext(basename)[1] in BLOCKED_SUFFIXES
    ):
        raise ValueError("repository context path is sensitive")
    suffix = os.path.splitext(basename)[1]
    if suffix not in SOURCE_SUFFIXES and basename not in SOURCE_NAMES:
        raise ValueError("repository context supports source and configuration files only")
    return normalized


def _truncate_utf8(value: str, limit: int) -> Tuple[str, bool]:
    encoded = value.encode("utf-8")
    if len(encoded) <= limit:
        return value, False
    clipped = encoded[:max(0, limit)]
    while clipped:
        try:
            return clipped.decode("utf-8"), True
        except UnicodeDecodeError:
            clipped = clipped[:-1]
    return "", True


class RepositoryContextSession:
    """A thread-safe, budgeted view of one repository commit."""

    def __init__(
        self, client: Any, repository: str, ref: str,
        changed_paths: Iterable[str] = (), max_files: int = 6,
        max_total_bytes: int = 64 * 1024, max_file_bytes: int = 16 * 1024,
        max_lines: int = 200, max_results: int = 20,
    ):
        if not REPOSITORY.fullmatch(str(repository or "")):
            raise ValueError("repository context requires an owner/repository name")
        if not COMMIT_REF.fullmatch(str(ref or "")):
            raise ValueError("repository context requires an immutable commit SHA")
        if min(max_files, max_total_bytes, max_file_bytes, max_lines, max_results) < 1:
            raise ValueError("repository context budgets must be positive")
        self.client = client
        self.repository = repository
        self.ref = ref
        self.max_files = max_files
        self.max_total_bytes = max_total_bytes
        self.max_file_bytes = min(max_file_bytes, max_total_bytes)
        self.max_lines = max_lines
        self.max_results = max_results
        self.max_source_bytes = max(256 * 1024, self.max_file_bytes * 8)
        self.max_fetch_attempts = max_files * 3
        self.changed_paths = []
        for raw in changed_paths:
            try:
                path = normalize_source_path(raw)
            except ValueError:
                continue
            if path not in self.changed_paths:
                self.changed_paths.append(path)
        self._cache: Dict[str, str] = {}
        self._errors: Dict[str, str] = {}
        self._direct_imports = set()
        self._imports_discovered = set()
        self._fetch_attempts = 0
        self._bytes_returned = 0
        self._tool_calls = 0
        self._failures = 0
        self._truncations = 0
        self._lock = threading.RLock()

    def read_file(
        self, path: str, start_line: int = 1, end_line: int = 0,
    ) -> Dict[str, Any]:
        with self._lock:
            self._tool_calls += 1
            try:
                normalized = normalize_source_path(path)
            except ValueError as exc:
                return self._failure(path, str(exc))
            if not self._ensure_allowed(normalized):
                return self._failure(
                    normalized,
                    "path is outside changed files and their direct local imports",
                )
            content, error = self._load(normalized)
            if content is None:
                return self._failure(normalized, error)
            lines = content.splitlines()
            start = max(1, int(start_line))
            requested_end = int(end_line)
            end = len(lines) if requested_end <= 0 else min(len(lines), requested_end)
            end = min(end, start + self.max_lines - 1)
            if start > len(lines) or end < start:
                return self._failure(normalized, "requested line range is outside the file")
            rendered = "\n".join(lines[start - 1:end])
            rendered, truncated = self._bounded(rendered, self.max_file_bytes)
            if requested_end > end or (requested_end <= 0 and end < len(lines)):
                truncated = True
            if truncated:
                self._truncations += 1
            return {
                "found": True, "repository": self.repository, "ref": self.ref,
                "path": normalized, "start_line": start, "end_line": end,
                "content": rendered, "truncated": truncated,
            }

    def find_definition(self, symbol: str, from_path: str = "") -> Dict[str, Any]:
        with self._lock:
            self._tool_calls += 1
            name = str(symbol or "").strip()
            if not SYMBOL.fullmatch(name):
                return self._failure(from_path, "symbol has an invalid format")
            paths = self._scope_paths(from_path)
            patterns = [
                re.compile(r"^\s*(?:async\s+def|def|class)\s+%s\b" % re.escape(name)),
                re.compile(r"^\s*(?:export\s+)?(?:async\s+)?function\s+%s\b" % re.escape(name)),
                re.compile(r"^\s*(?:export\s+)?(?:const|let|var|class)\s+%s\b" % re.escape(name)),
                re.compile(r"^\s*(?:public\s+|private\s+|protected\s+|static\s+|final\s+)*"
                           r"(?:[A-Za-z_$][\w.$<>\[\],?]*\s+)+%s\s*\(" % re.escape(name)),
            ]
            matches = []
            for path in paths:
                content = self._cache.get(path, "")
                lines = content.splitlines()
                for index, line in enumerate(lines):
                    if any(pattern.search(line) for pattern in patterns):
                        matches.append(self._location(path, lines, index))
                        if len(matches) >= self.max_results:
                            break
                if len(matches) >= self.max_results:
                    break
            return {
                "found": bool(matches), "repository": self.repository,
                "ref": self.ref, "symbol": name, "matches": matches,
                "searched_files": paths, "truncated": len(matches) >= self.max_results,
            }

    def find_references(self, symbol: str, from_path: str = "") -> Dict[str, Any]:
        with self._lock:
            self._tool_calls += 1
            name = str(symbol or "").strip()
            if not SYMBOL.fullmatch(name):
                return self._failure(from_path, "symbol has an invalid format")
            paths = self._scope_paths(from_path)
            pattern = re.compile(r"(?<![A-Za-z0-9_$])%s(?![A-Za-z0-9_$])" % re.escape(name))
            matches = []
            for path in paths:
                for index, line in enumerate(self._cache.get(path, "").splitlines()):
                    if pattern.search(line):
                        rendered, truncated = self._bounded(line.strip(), 500)
                        if truncated:
                            self._truncations += 1
                        matches.append({
                            "path": path, "line": index + 1, "content": rendered,
                        })
                        if len(matches) >= self.max_results:
                            break
                if len(matches) >= self.max_results:
                    break
            return {
                "found": bool(matches), "repository": self.repository,
                "ref": self.ref, "symbol": name, "matches": matches,
                "searched_files": paths, "truncated": len(matches) >= self.max_results,
            }

    def verify_evidence(self, path: str, line: int, evidence: str) -> bool:
        """Verify auxiliary evidence without granting a new kind of access."""
        with self._lock:
            try:
                normalized = normalize_source_path(path)
            except ValueError:
                return False
            if not self._ensure_allowed(normalized):
                return False
            content, _error = self._load(normalized)
            lines = content.splitlines() if content is not None else []
            try:
                number = int(line)
            except (TypeError, ValueError):
                return False
            value = str(evidence or "").strip()
            return bool(
                value and 1 <= number <= len(lines)
                and value in lines[number - 1].strip()
            )

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "enabled": True, "repository": self.repository, "ref": self.ref,
                "scope": "changed-files-and-direct-imports",
                "files_loaded": len(self._cache),
                "fetch_attempts": self._fetch_attempts,
                "bytes_returned": self._bytes_returned,
                "tool_calls": self._tool_calls, "failures": self._failures,
                "truncations": self._truncations,
                "limits": {
                    "files": self.max_files, "bytes": self.max_total_bytes,
                    "file_bytes": self.max_file_bytes, "lines": self.max_lines,
                    "results": self.max_results,
                },
            }

    def _load(self, path: str) -> Tuple[Optional[str], str]:
        if path in self._cache:
            return self._cache[path], ""
        if path in self._errors:
            return None, self._errors[path]
        if len(self._cache) >= self.max_files:
            return None, "repository context file budget is exhausted"
        if self._fetch_attempts >= self.max_fetch_attempts:
            return None, "repository context fetch-attempt budget is exhausted"
        self._fetch_attempts += 1
        try:
            result = self.client.get_file(self.repository, path, self.ref)
            content = result.get("decoded_content")
            if not isinstance(content, str):
                raise ValueError("repository file is not UTF-8 text")
            if len(content.encode("utf-8")) > self.max_source_bytes:
                raise ValueError("repository source file exceeds the inspection limit")
        except Exception as exc:
            error = "repository context fetch failed: %s" % str(exc)[:300]
            self._errors[path] = error
            return None, error
        self._cache[path] = content
        return content, ""

    def _scope_paths(self, from_path: str) -> List[str]:
        seeds = []
        if from_path:
            try:
                candidate = normalize_source_path(from_path)
                if self._ensure_allowed(candidate):
                    seeds.append(candidate)
            except ValueError:
                pass
        seeds.extend(path for path in self.changed_paths if path not in seeds)
        for path in list(seeds):
            if len(self._cache) >= self.max_files:
                break
            self._load(path)
        for path in list(seeds):
            self._discover_imports(path)
        for path in sorted(self._direct_imports):
            if len(self._cache) >= self.max_files:
                break
            self._load(path)
        allowed = set(self.changed_paths) | self._direct_imports
        return [path for path in self._cache if path in allowed]

    def _ensure_allowed(self, path: str) -> bool:
        if path in self.changed_paths or path in self._direct_imports:
            return True
        for changed in self.changed_paths:
            self._discover_imports(changed)
            if path in self._direct_imports:
                return True
        return False

    def _discover_imports(self, path: str) -> None:
        if path in self._imports_discovered:
            return
        self._imports_discovered.add(path)
        if path not in self.changed_paths:
            return
        content, _error = self._load(path)
        if content:
            self._direct_imports.update(self._direct_import_paths(path, content))

    @staticmethod
    def _direct_import_paths(path: str, content: str) -> List[str]:
        candidates = []
        directory = posixpath.dirname(path)
        if path.lower().endswith(".py"):
            imports = re.findall(
                r"^\s*(?:from\s+([.A-Za-z_][\w.]*)\s+import|import\s+([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*))",
                content, re.MULTILINE,
            )
            for left, right in imports:
                module = left or right
                level = len(module) - len(module.lstrip("."))
                module = module.lstrip(".")
                base = directory
                for _ in range(max(0, level - 1)):
                    base = posixpath.dirname(base)
                module_path = module.replace(".", "/")
                raw = posixpath.join(base, module_path) if level else module_path
                candidates.extend([raw + ".py", posixpath.join(raw, "__init__.py")])
        if path.lower().endswith((".js", ".jsx", ".ts", ".tsx")):
            imports = re.findall(
                r"(?:from\s+|require\s*\(\s*)['\"](\.[^'\"]+)['\"]",
                content,
            )
            for module in imports:
                raw = posixpath.normpath(posixpath.join(directory, module))
                candidates.extend(
                    raw + suffix for suffix in (".ts", ".tsx", ".js", ".jsx")
                )
                candidates.extend(
                    posixpath.join(raw, "index" + suffix)
                    for suffix in (".ts", ".tsx", ".js", ".jsx")
                )
        values = []
        for raw in candidates:
            try:
                normalized = normalize_source_path(raw)
            except ValueError:
                continue
            if normalized not in values:
                values.append(normalized)
        return values

    def _location(self, path: str, lines: List[str], index: int) -> Dict[str, Any]:
        start = max(0, index - 2)
        end = min(len(lines), index + 3)
        rendered = "\n".join(lines[start:end])
        rendered, truncated = self._bounded(rendered, 1500)
        if truncated:
            self._truncations += 1
        return {
            "path": path, "line": index + 1, "start_line": start + 1,
            "end_line": end, "content": rendered,
        }

    def _bounded(self, value: str, per_result_limit: int) -> Tuple[str, bool]:
        remaining = max(0, self.max_total_bytes - self._bytes_returned)
        limit = min(per_result_limit, remaining)
        rendered, truncated = _truncate_utf8(value, limit)
        self._bytes_returned += len(rendered.encode("utf-8"))
        return rendered, truncated

    def _failure(self, path: str, error: str) -> Dict[str, Any]:
        self._failures += 1
        return {
            "found": False, "repository": self.repository, "ref": self.ref,
            "path": str(path or "")[:300], "error": str(error)[:500],
        }
