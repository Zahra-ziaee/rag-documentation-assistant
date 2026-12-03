"""Offline deployment validation: no Docker daemon, Ollama or API requests."""

from pathlib import Path
import unittest

from scripts.deployment_preflight import check_deployment, llm_configuration_issues
from scripts.serve_streamlit import resolve_port, streamlit_command


class TestStreamlitEntrypoint(unittest.TestCase):
    def test_default_port(self):
        self.assertEqual(resolve_port(None), 8501)

    def test_render_port(self):
        self.assertEqual(resolve_port("10000"), 10000)
        self.assertIn("--server.port=10000", streamlit_command(10000))
        self.assertIn("--server.address=0.0.0.0", streamlit_command(10000))

    def test_invalid_ports(self):
        for value in ("", "0", "65536", "-1", "abc", " 8501", "80;cat", "１２３"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                resolve_port(value)

    def test_command_is_argument_vector_not_shell(self):
        command = streamlit_command(8501)
        self.assertEqual(command[1:5], ["-m", "streamlit", "run", "app/streamlit_app.py"])
        self.assertIn("--server.headless=true", command)
        with self.assertRaises(ValueError):
            streamlit_command(True)


class TestDeploymentPreflight(unittest.TestCase):
    def test_extract_only_needs_no_llm_key(self):
        self.assertEqual(check_deployment({}, hosted=True, require_llm=False), [])

    def test_placeholder_or_missing_secret_rejected_without_leakage(self):
        env = {"OPENAI_API_KEY": "replace_with_your_api_key", "RAG_LLM_MODEL": "gpt-4o-mini"}
        issues = check_deployment(env, hosted=True, require_llm=True)
        self.assertTrue(issues)
        self.assertNotIn(env["OPENAI_API_KEY"], str(issues))

    def test_hosted_local_ollama_rejected(self):
        env = {"OPENAI_API_KEY": "ollama", "RAG_LLM_MODEL": "qwen2.5:3b",
               "OPENAI_BASE_URL": "http://localhost:11434/v1"}
        issues = llm_configuration_issues(env, hosted=True)
        self.assertTrue(any("local LLM" in issue for issue in issues))
        self.assertTrue(any("HTTPS" in issue for issue in issues))

    def test_hosted_loopback_ipv4_rejected(self):
        env = {"OPENAI_API_KEY": "a-private-value", "RAG_LLM_MODEL": "some-model",
               "OPENAI_BASE_URL": "https://127.0.0.1:11434/v1"}
        self.assertTrue(llm_configuration_issues(env, hosted=True))

    def test_hosted_secure_external_endpoint_accepted(self):
        env = {"OPENAI_API_KEY": "a-private-value", "RAG_LLM_MODEL": "some-model",
               "OPENAI_BASE_URL": "https://example.org/v1", "PORT": "10000"}
        self.assertEqual(check_deployment(env, hosted=True, require_llm=True), [])

    def test_hosted_openai_default_endpoint_accepted(self):
        env = {"OPENAI_API_KEY": "a-private-value", "RAG_LLM_MODEL": "a-model"}
        self.assertEqual(llm_configuration_issues(env, hosted=True), [])

    def test_reject_url_with_embedded_credentials(self):
        env = {"OPENAI_API_KEY": "a-private-value", "RAG_LLM_MODEL": "a-model",
               "OPENAI_BASE_URL": "https://username:secret@example.org/v1"}
        issues = llm_configuration_issues(env, hosted=True)
        self.assertTrue(issues)
        self.assertNotIn("secret", str(issues))

    def test_reject_malformed_url_port(self):
        env = {"OPENAI_API_KEY": "a-private-value", "RAG_LLM_MODEL": "a-model",
               "OPENAI_BASE_URL": "https://example.org:invalid/v1"}
        self.assertTrue(llm_configuration_issues(env, hosted=True))

    def test_packaging_excludes_secrets_and_uses_nonroot_user(self):
        root = Path(__file__).resolve().parents[1]
        dockerignore = (root / ".dockerignore").read_text()
        dockerfile = (root / "Dockerfile").read_text()
        self.assertIn(".env", dockerignore.splitlines())
        self.assertIn("**/secrets.toml", dockerignore)
        self.assertIn("USER appuser", dockerfile)
        self.assertIn("_stcore/health", dockerfile)
        self.assertIn("scripts.serve_streamlit", dockerfile)


if __name__ == "__main__":
    unittest.main()
