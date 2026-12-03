"""Conservative, session-scoped controls for a limited-access portfolio demo.

These are NOT production authentication, durable quotas or data retention controls.
"""

from __future__ import annotations

import hmac
import os
from collections.abc import Mapping, MutableMapping

from scripts.deployment_preflight import check_deployment

MAX_DEMO_UPLOAD_BYTES = 2 * 1024 * 1024
MAX_DEMO_UPLOADS_PER_SESSION = 1
MAX_DEMO_QUESTIONS_PER_SESSION = 5
MAX_DEMO_QUESTION_CHARS = 400

_SECRET_KEYS = ("OPENAI_API_KEY", "OPENAI_BASE_URL", "RAG_LLM_MODEL", "RAG_DEMO_ACCESS_CODE")


def load_streamlit_secrets(
    secrets: Mapping[str, object],
    environ: MutableMapping[str, str] | None = None,
) -> None:
    """Bridge a fixed allowlist of Streamlit secrets to existing env-based clients.

    Streamlit raises FileNotFoundError when no secrets file exists locally.
    Local .env remains authoritative when there are no Streamlit secrets.
    """
    if environ is None:
        environ = os.environ
    try:
        for name in _SECRET_KEYS:
            if name in secrets and secrets[name] is not None:
                environ[name] = str(secrets[name])
    except (FileNotFoundError, OSError):
        return


def hosted_demo_enabled(environ: Mapping[str, str] | None = None) -> bool:
    if environ is None:
        environ = os.environ
    return environ.get("RAG_HOSTED_DEMO") == "1"


def hosted_demo_issues(environ: Mapping[str, str]) -> list[str]:
    """Fail closed if a hosted demo has unsafe/missing configuration."""
    if not hosted_demo_enabled(environ):
        return []
    issues = check_deployment(environ, hosted=True, require_llm=True)
    if environ.get("OPENAI_API_KEY", "").strip().lower() in {
        "replace_with_private_provider_key", "replace_with_your_api_key"
    }:
        issues.append("Configure a real hosted LLM key in Streamlit secrets.")
    if environ.get("RAG_LLM_MODEL", "").strip() == "provider-supported-tool-calling-model":
        issues.append("Choose a real provider model name, not the example placeholder.")
    code = environ.get("RAG_DEMO_ACCESS_CODE", "")
    if len(code) < 12 or not code.isascii() or code.lower() in {
        "replace_with_a_long_random_access_code", "replace_me", "changeme",
        "password", "your-access-code",
    }:
        issues.append("Configure a long private RAG_DEMO_ACCESS_CODE in hosted secrets.")
    return issues


def valid_access_code(candidate: str, environ: Mapping[str, str]) -> bool:
    """Constant-time comparison; missing or misconfigured codes never unlock."""
    if not hosted_demo_enabled(environ) or hosted_demo_issues(environ):
        return False
    secret = environ.get("RAG_DEMO_ACCESS_CODE", "")
    return (
        isinstance(candidate, str)
        and candidate.isascii()
        and hmac.compare_digest(candidate, secret)
    )


def permitted_upload(size_bytes: int, used: int) -> bool:
    return (
        type(size_bytes) is int
        and 0 < size_bytes <= MAX_DEMO_UPLOAD_BYTES
        and type(used) is int
        and 0 <= used < MAX_DEMO_UPLOADS_PER_SESSION
    )


def permitted_question(question: str, used: int) -> bool:
    return (
        isinstance(question, str)
        and 0 < len(question.strip()) <= MAX_DEMO_QUESTION_CHARS
        and type(used) is int
        and 0 <= used < MAX_DEMO_QUESTIONS_PER_SESSION
    )
