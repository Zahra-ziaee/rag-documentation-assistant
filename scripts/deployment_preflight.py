"""Safe, offline configuration checks before a portfolio demo deployment.

This preflight does not contact the LLM, guarantee security, or print secrets.
"""

import argparse
import ipaddress
import os
from urllib.parse import urlsplit

from dotenv import load_dotenv

from scripts.serve_streamlit import resolve_port


_PLACEHOLDER_KEYS = {
    "", "replace_with_your_api_key", "your_api_key", "your-key-here", "changeme",
}


def llm_configuration_issues(env: dict[str, str], *, hosted: bool) -> list[str]:
    """Report safe diagnostics without embedding credential values."""
    issues: list[str] = []
    key = env.get("OPENAI_API_KEY", "").strip()
    model = env.get("RAG_LLM_MODEL", "").strip()
    base_url = env.get("OPENAI_BASE_URL", "").strip()

    if key.lower() in _PLACEHOLDER_KEYS:
        issues.append("A non-placeholder OPENAI_API_KEY is required for LLM modes.")
    if not model:
        issues.append("RAG_LLM_MODEL must name an available model.")
    if base_url:
        try:
            parsed = urlsplit(base_url)
            port = parsed.port  # triggers ValueError on an invalid port
            host = (parsed.hostname or "").lower().rstrip(".")
        except ValueError:
            issues.append("OPENAI_BASE_URL is not a valid endpoint URL.")
        else:
            if not host or parsed.scheme not in {"http", "https"} or not parsed.netloc:
                issues.append("OPENAI_BASE_URL must be an HTTP(S) URL with a hostname.")
            if parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment:
                issues.append("OPENAI_BASE_URL must not contain credentials, query, or fragment.")
            if hosted:
                loopback = host in {"localhost", "host.docker.internal"}
                try:
                    loopback = loopback or ipaddress.ip_address(host).is_loopback
                except ValueError:
                    pass
                if loopback:
                    issues.append("A hosted deployment cannot reach a local LLM via localhost.")
                if parsed.scheme != "https":
                    issues.append("A hosted external LLM endpoint must use HTTPS.")
    if hosted and key == "ollama" and not base_url:
        issues.append("Ollama placeholder credentials need an explicit reachable endpoint.")
    return issues


def check_deployment(env: dict[str, str], *, hosted: bool, require_llm: bool) -> list[str]:
    issues: list[str] = []
    try:
        resolve_port(env.get("PORT"))
    except ValueError as exc:
        issues.append(str(exc))
    if require_llm:
        issues.extend(llm_configuration_issues(env, hosted=hosted))
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline deployment configuration preflight")
    parser.add_argument("--hosted", action="store_true", help="Check public/hosted endpoint settings")
    parser.add_argument("--require-llm", action="store_true", help="Require Generative/Agent credentials")
    args = parser.parse_args()
    load_dotenv()
    issues = check_deployment(dict(os.environ), hosted=args.hosted, require_llm=args.require_llm)
    if issues:
        print("Deployment preflight FAILED (configuration only):")
        for issue in issues:
            print(" - " + issue)
        return 1
    print("Deployment configuration preflight passed. No connectivity or security guarantee.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
