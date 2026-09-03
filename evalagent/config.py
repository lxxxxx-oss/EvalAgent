import os
import re
from dataclasses import dataclass
from typing import Dict, Iterable, Optional


_DOTENV_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def load_dotenv(paths: Optional[Iterable[str]] = None) -> None:
    """Load local dotenv files without overriding real process environment values.

    The project-root file has priority over ``evalagent/.env``.  This allows the
    latter to remain compatible with existing local setups while keeping the
    conventional root-level ``.env`` as the recommended location.
    """
    package_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(package_dir)
    candidates = list(paths) if paths is not None else [
        os.path.join(project_root, ".env"),
        os.path.join(package_dir, ".env"),
    ]
    for path in candidates:
        try:
            with open(path, "r", encoding="utf-8-sig") as handle:
                lines = handle.readlines()
        except OSError:
            continue
        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].lstrip()
            if "=" not in line:
                continue
            key, value = (part.strip() for part in line.split("=", 1))
            if not _DOTENV_KEY.fullmatch(key):
                continue
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            os.environ.setdefault(key, value)


load_dotenv()


def _int(name: str, default: int) -> int:
    value = int(os.getenv(name, str(default)))
    if value <= 0:
        raise ValueError("%s must be positive" % name)
    return value


def _bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _non_negative_int(name: str, default: int) -> int:
    value = int(os.getenv(name, str(default)))
    if value < 0:
        raise ValueError("%s must be non-negative" % name)
    return value


@dataclass(frozen=True)
class Settings:
    host: str
    port: int
    db_path: str
    max_diff_bytes: int
    max_steps: int
    timeout_seconds: int
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    github_webhook_secret: str
    github_token: str
    auto_post_review: bool
    database_url: str = ""
    redis_url: str = ""
    async_workers: int = 2
    agent_max_workers: int = 4
    agent_retries: int = 1
    collaboration_rounds: int = 2
    agent_loop_max_steps: int = 4
    agent_loop_timeout_seconds: int = 45
    context_max_tokens: int = 12000
    context_reserved_tokens: int = 2500
    memory_enabled: bool = True
    memory_recall_limit: int = 6
    memory_working_ttl_seconds: int = 86400
    skills_dir: str = "skills"
    github_app_id: str = ""
    github_app_slug: str = ""
    github_private_key_path: str = ""
    public_base_url: str = "http://127.0.0.1:8080"
    llm_provider: str = "local"
    deepseek_api_key: str = ""
    openrouter_api_key: str = ""
    openrouter_site_url: str = ""
    openrouter_app_name: str = "EvalAgent"
    eval_max_cases: int = 5
    eval_min_cases: int = 3
    eval_min_improvement: float = 0.01
    eval_min_holdout_cases: int = 2
    eval_max_metric_regression: float = 0.0
    auth_required: bool = False
    auth_secret: str = ""
    bootstrap_admin_username: str = ""
    bootstrap_admin_password: str = ""
    default_tenant_id: str = "default"
    session_ttl_seconds: int = 3600
    webhook_max_age_seconds: int = 600
    queue_max_attempts: int = 3
    queue_lease_seconds: Optional[int] = None
    skill_timeout_seconds: int = 30
    skill_memory_mb: int = 256
    skill_sandbox: bool = True
    skill_signing_key: str = ""
    skill_container_image: str = ""
    repair_test_command: str = ""
    repair_verify_timeout_seconds: int = 120
    otel_endpoint: str = ""
    otel_service_name: str = "evalagent"
    alert_failure_rate: float = 0.20
    alert_min_samples: int = 10
    alert_window_seconds: int = 900
    alert_webhook_url: str = ""
    alert_smtp_host: str = ""
    alert_email_to: str = ""
    continuous_eval_seconds: int = 0
    repository_context_enabled: bool = True
    repository_context_max_files: int = 6
    repository_context_max_bytes: int = 64 * 1024
    repository_context_max_file_bytes: int = 16 * 1024
    repository_context_max_lines: int = 200
    repository_context_max_results: int = 20

    def __post_init__(self) -> None:
        """Keep the Redis delivery lease aligned with the Harness runtime budget."""
        lease_seconds = (
            self.timeout_seconds
            if self.queue_lease_seconds is None
            else self.queue_lease_seconds
        )
        if lease_seconds < self.timeout_seconds:
            raise ValueError(
                "EVALAGENT_QUEUE_LEASE_SECONDS cannot be smaller than "
                "EVALAGENT_TIMEOUT_SECONDS"
            )
        object.__setattr__(self, "queue_lease_seconds", lease_seconds)

    def resolved_llm(self) -> Dict[str, object]:
        """Resolve a named provider to the existing OpenAI-compatible transport."""
        provider = self.llm_provider.strip().lower()
        if provider in {"", "local", "none"}:
            if self.llm_base_url or self.llm_api_key or self.llm_model:
                provider = "custom"
            else:
                return {}

        if provider == "deepseek":
            api_key = self.deepseek_api_key or self.llm_api_key
            if not api_key:
                raise ValueError("DeepSeek requires EVALAGENT_DEEPSEEK_API_KEY")
            return {
                "provider": "deepseek",
                "base_url": self.llm_base_url or "https://api.deepseek.com",
                "api_key": api_key,
                "model": self.llm_model or "deepseek-v4-flash",
                "headers": {},
            }

        if provider in {"openrouter-deepseek-free", "openrouter_deepseek_free"}:
            api_key = self.openrouter_api_key or self.llm_api_key
            if not api_key:
                raise ValueError("OpenRouter requires EVALAGENT_OPENROUTER_API_KEY")
            headers = {}
            if self.openrouter_site_url:
                headers["HTTP-Referer"] = self.openrouter_site_url
            if self.openrouter_app_name:
                headers["X-Title"] = self.openrouter_app_name
            return {
                "provider": "openrouter-deepseek-free",
                "base_url": self.llm_base_url or "https://openrouter.ai/api/v1",
                "api_key": api_key,
                "model": self.llm_model or "deepseek/deepseek-chat-v3-0324:free",
                "headers": headers,
            }

        if provider == "openrouter-free":
            api_key = self.openrouter_api_key or self.llm_api_key
            if not api_key:
                raise ValueError("OpenRouter requires EVALAGENT_OPENROUTER_API_KEY")
            headers = {}
            if self.openrouter_site_url:
                headers["HTTP-Referer"] = self.openrouter_site_url
            if self.openrouter_app_name:
                headers["X-Title"] = self.openrouter_app_name
            return {
                "provider": "openrouter-free",
                "base_url": self.llm_base_url or "https://openrouter.ai/api/v1",
                "api_key": api_key,
                "model": self.llm_model or "openrouter/free",
                "headers": headers,
            }

        if provider == "custom":
            if not (self.llm_base_url and self.llm_api_key and self.llm_model):
                raise ValueError(
                    "Custom LLM requires EVALAGENT_LLM_BASE_URL, "
                    "EVALAGENT_LLM_API_KEY and EVALAGENT_LLM_MODEL"
                )
            return {
                "provider": "custom",
                "base_url": self.llm_base_url,
                "api_key": self.llm_api_key,
                "model": self.llm_model,
                "headers": {},
            }
        raise ValueError("unsupported EVALAGENT_LLM_PROVIDER: %s" % self.llm_provider)

    def validate_evolution(self) -> None:
        if self.eval_min_cases > self.eval_max_cases:
            raise ValueError("EVALAGENT_EVAL_MIN_CASES cannot exceed EVALAGENT_EVAL_MAX_CASES")
        if not 0.0 <= self.eval_min_improvement <= 1.0:
            raise ValueError("EVALAGENT_EVAL_MIN_IMPROVEMENT must be between 0 and 1")
        if self.eval_min_holdout_cases > self.eval_max_cases:
            raise ValueError("EVALAGENT_EVAL_MIN_HOLDOUT_CASES cannot exceed EVALAGENT_EVAL_MAX_CASES")
        if not 0.0 <= self.eval_max_metric_regression <= 1.0:
            raise ValueError("EVALAGENT_EVAL_MAX_METRIC_REGRESSION must be between 0 and 1")
        if self.auth_required and len(self.auth_secret.encode("utf-8")) < 32:
            raise ValueError(
                "EVALAGENT_AUTH_SECRET must contain at least 32 bytes when authentication is enabled"
            )
        if bool(self.bootstrap_admin_username) != bool(self.bootstrap_admin_password):
            raise ValueError("bootstrap admin username and password must be configured together")
        if not 0.0 <= self.alert_failure_rate <= 1.0:
            raise ValueError("EVALAGENT_ALERT_FAILURE_RATE must be between 0 and 1")
        if self.agent_max_workers < 1:
            raise ValueError("EVALAGENT_AGENT_MAX_WORKERS must be at least 1")
        if self.agent_retries < 0:
            raise ValueError("EVALAGENT_AGENT_RETRIES cannot be negative")
        if self.collaboration_rounds < 1:
            raise ValueError("EVALAGENT_COLLABORATION_ROUNDS must be at least 1")
        if self.agent_loop_max_steps < 1:
            raise ValueError("EVALAGENT_AGENT_LOOP_MAX_STEPS must be at least 1")
        if self.context_max_tokens < 512:
            raise ValueError("EVALAGENT_CONTEXT_MAX_TOKENS must be at least 512")
        if not 0 <= self.context_reserved_tokens < self.context_max_tokens:
            raise ValueError(
                "EVALAGENT_CONTEXT_RESERVED_TOKENS must be smaller than the context budget"
            )
        if self.repository_context_max_file_bytes > self.repository_context_max_bytes:
            raise ValueError(
                "EVALAGENT_REPOSITORY_CONTEXT_MAX_FILE_BYTES cannot exceed "
                "EVALAGENT_REPOSITORY_CONTEXT_MAX_BYTES"
            )

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            host=os.getenv("EVALAGENT_HOST", "127.0.0.1"),
            port=_int("EVALAGENT_PORT", 8080),
            db_path=os.getenv("EVALAGENT_DB_PATH", "evalagent.db"),
            max_diff_bytes=_int("EVALAGENT_MAX_DIFF_BYTES", 1024 * 1024),
            max_steps=_int("EVALAGENT_MAX_STEPS", 8),
            timeout_seconds=_int("EVALAGENT_TIMEOUT_SECONDS", 120),
            llm_base_url=os.getenv("EVALAGENT_LLM_BASE_URL", "").rstrip("/"),
            llm_api_key=os.getenv("EVALAGENT_LLM_API_KEY", ""),
            llm_model=os.getenv("EVALAGENT_LLM_MODEL", ""),
            github_webhook_secret=os.getenv("EVALAGENT_GITHUB_WEBHOOK_SECRET", ""),
            github_token=os.getenv("EVALAGENT_GITHUB_TOKEN", ""),
            auto_post_review=_bool("EVALAGENT_AUTO_POST_REVIEW"),
            database_url=os.getenv("EVALAGENT_DATABASE_URL", ""),
            redis_url=os.getenv("EVALAGENT_REDIS_URL", ""),
            async_workers=_int("EVALAGENT_ASYNC_WORKERS", 2),
            agent_max_workers=_int("EVALAGENT_AGENT_MAX_WORKERS", 4),
            agent_retries=_non_negative_int("EVALAGENT_AGENT_RETRIES", 1),
            collaboration_rounds=_int("EVALAGENT_COLLABORATION_ROUNDS", 2),
            agent_loop_max_steps=_int("EVALAGENT_AGENT_LOOP_MAX_STEPS", 4),
            agent_loop_timeout_seconds=_int("EVALAGENT_AGENT_LOOP_TIMEOUT_SECONDS", 45),
            context_max_tokens=_int("EVALAGENT_CONTEXT_MAX_TOKENS", 12000),
            context_reserved_tokens=_non_negative_int(
                "EVALAGENT_CONTEXT_RESERVED_TOKENS", 2500
            ),
            memory_enabled=_bool("EVALAGENT_MEMORY_ENABLED", True),
            memory_recall_limit=_int("EVALAGENT_MEMORY_RECALL_LIMIT", 6),
            memory_working_ttl_seconds=_int(
                "EVALAGENT_MEMORY_WORKING_TTL_SECONDS", 86400
            ),
            skills_dir=os.getenv("EVALAGENT_SKILLS_DIR", "skills"),
            github_app_id=os.getenv("EVALAGENT_GITHUB_APP_ID", ""),
            github_app_slug=os.getenv("EVALAGENT_GITHUB_APP_SLUG", ""),
            github_private_key_path=os.getenv("EVALAGENT_GITHUB_PRIVATE_KEY_PATH", ""),
            public_base_url=os.getenv("EVALAGENT_PUBLIC_BASE_URL", "http://127.0.0.1:8080").rstrip("/"),
            llm_provider=os.getenv("EVALAGENT_LLM_PROVIDER", "local"),
            deepseek_api_key=os.getenv("EVALAGENT_DEEPSEEK_API_KEY", ""),
            openrouter_api_key=os.getenv("EVALAGENT_OPENROUTER_API_KEY", ""),
            openrouter_site_url=os.getenv("EVALAGENT_OPENROUTER_SITE_URL", ""),
            openrouter_app_name=os.getenv("EVALAGENT_OPENROUTER_APP_NAME", "EvalAgent"),
            eval_max_cases=_int("EVALAGENT_EVAL_MAX_CASES", 5),
            eval_min_cases=_int("EVALAGENT_EVAL_MIN_CASES", 3),
            eval_min_improvement=float(os.getenv("EVALAGENT_EVAL_MIN_IMPROVEMENT", "0.01")),
            eval_min_holdout_cases=_non_negative_int("EVALAGENT_EVAL_MIN_HOLDOUT_CASES", 2),
            eval_max_metric_regression=float(
                os.getenv("EVALAGENT_EVAL_MAX_METRIC_REGRESSION", "0")
            ),
            auth_required=_bool("EVALAGENT_AUTH_REQUIRED", False),
            auth_secret=os.getenv("EVALAGENT_AUTH_SECRET", ""),
            bootstrap_admin_username=os.getenv("EVALAGENT_BOOTSTRAP_ADMIN_USERNAME", ""),
            bootstrap_admin_password=os.getenv("EVALAGENT_BOOTSTRAP_ADMIN_PASSWORD", ""),
            default_tenant_id=os.getenv("EVALAGENT_DEFAULT_TENANT_ID", "default"),
            session_ttl_seconds=_int("EVALAGENT_SESSION_TTL_SECONDS", 3600),
            webhook_max_age_seconds=_int("EVALAGENT_WEBHOOK_MAX_AGE_SECONDS", 600),
            queue_max_attempts=_int("EVALAGENT_QUEUE_MAX_ATTEMPTS", 3),
            queue_lease_seconds=(
                _int("EVALAGENT_QUEUE_LEASE_SECONDS", 120)
                if os.getenv("EVALAGENT_QUEUE_LEASE_SECONDS", "").strip()
                else None
            ),
            skill_timeout_seconds=_int("EVALAGENT_SKILL_TIMEOUT_SECONDS", 30),
            skill_memory_mb=_int("EVALAGENT_SKILL_MEMORY_MB", 256),
            skill_sandbox=_bool("EVALAGENT_SKILL_SANDBOX", True),
            skill_signing_key=os.getenv("EVALAGENT_SKILL_SIGNING_KEY", ""),
            skill_container_image=os.getenv("EVALAGENT_SKILL_CONTAINER_IMAGE", ""),
            repair_test_command=os.getenv("EVALAGENT_REPAIR_TEST_COMMAND", ""),
            repair_verify_timeout_seconds=_int("EVALAGENT_REPAIR_VERIFY_TIMEOUT_SECONDS", 120),
            otel_endpoint=os.getenv("EVALAGENT_OTEL_ENDPOINT", ""),
            otel_service_name=os.getenv("EVALAGENT_OTEL_SERVICE_NAME", "evalagent"),
            alert_failure_rate=float(os.getenv("EVALAGENT_ALERT_FAILURE_RATE", "0.20")),
            alert_min_samples=_int("EVALAGENT_ALERT_MIN_SAMPLES", 10),
            alert_window_seconds=_int("EVALAGENT_ALERT_WINDOW_SECONDS", 900),
            alert_webhook_url=os.getenv("EVALAGENT_ALERT_WEBHOOK_URL", ""),
            alert_smtp_host=os.getenv("EVALAGENT_ALERT_SMTP_HOST", ""),
            alert_email_to=os.getenv("EVALAGENT_ALERT_EMAIL_TO", ""),
            continuous_eval_seconds=_non_negative_int(
                "EVALAGENT_CONTINUOUS_EVAL_SECONDS", 0
            ),
            repository_context_enabled=_bool(
                "EVALAGENT_REPOSITORY_CONTEXT_ENABLED", True
            ),
            repository_context_max_files=_int(
                "EVALAGENT_REPOSITORY_CONTEXT_MAX_FILES", 6
            ),
            repository_context_max_bytes=_int(
                "EVALAGENT_REPOSITORY_CONTEXT_MAX_BYTES", 64 * 1024
            ),
            repository_context_max_file_bytes=_int(
                "EVALAGENT_REPOSITORY_CONTEXT_MAX_FILE_BYTES", 16 * 1024
            ),
            repository_context_max_lines=_int(
                "EVALAGENT_REPOSITORY_CONTEXT_MAX_LINES", 200
            ),
            repository_context_max_results=_int(
                "EVALAGENT_REPOSITORY_CONTEXT_MAX_RESULTS", 20
            ),
        )
