"""Offline tests for hosted demo configuration; no API calls or credentials."""

import unittest
from pathlib import Path
from src.hosted_demo import (
    MAX_DEMO_UPLOAD_BYTES,
    MAX_DEMO_QUESTIONS_PER_SESSION,
    hosted_demo_enabled,
    hosted_demo_issues,
    load_streamlit_secrets,
    permitted_question,
    permitted_upload,
    valid_access_code,
)


class MissingSecrets(dict):
    def __contains__(self, _):
        raise FileNotFoundError("no local secrets")


class HostedDemoTests(unittest.TestCase):
    def setUp(self):
        self.valid = {
            "RAG_HOSTED_DEMO": "1",
            "RAG_DEMO_ACCESS_CODE": "this-is-a-test-only-long-random-code",
            "OPENAI_API_KEY": "test-nonsecret-placeholder-used-in-unit-test",
            "RAG_LLM_MODEL": "test-model",
            "OPENAI_BASE_URL": "https://example.org/v1",
        }

    def test_local_mode_is_off_by_default(self):
        self.assertFalse(hosted_demo_enabled({}))
        self.assertEqual(hosted_demo_issues({}), [])
        self.assertFalse(valid_access_code("", {}))

    def test_hosted_mode_requires_private_configuration(self):
        self.assertTrue(hosted_demo_enabled(self.valid))
        self.assertEqual(hosted_demo_issues(self.valid), [])
        self.assertTrue(hosted_demo_issues({"RAG_HOSTED_DEMO": "1"}))

    def test_reject_short_or_default_access_code(self):
        for value in ("", "password", "replace_with_a_long_random_access_code", "abc"):
            with self.subTest(value=value):
                env = {**self.valid, "RAG_DEMO_ACCESS_CODE": value}
                self.assertTrue(hosted_demo_issues(env))
                self.assertFalse(valid_access_code(value, env))

    def test_reject_example_credentials_and_model(self):
        env = {**self.valid, "OPENAI_API_KEY": "replace_with_private_provider_key",
               "RAG_LLM_MODEL": "provider-supported-tool-calling-model"}
        issues = hosted_demo_issues(env)
        self.assertTrue(issues)
        self.assertNotIn(env["OPENAI_API_KEY"], str(issues))

    def test_reject_insecure_local_ollama_endpoint(self):
        env = {**self.valid, "OPENAI_BASE_URL": "http://localhost:11434/v1"}
        self.assertTrue(hosted_demo_issues(env))

    def test_access_code_comparison(self):
        self.assertTrue(valid_access_code(self.valid["RAG_DEMO_ACCESS_CODE"], self.valid))
        self.assertFalse(valid_access_code("wrong", self.valid))
        self.assertFalse(valid_access_code("رمز اشتباه", self.valid))
        self.assertFalse(valid_access_code("abcdefghijkl", {**self.valid, "RAG_DEMO_ACCESS_CODE": "رمزخصوصیطولانی"}))

    def test_secret_values_never_appear_in_configuration_errors(self):
        env = {**self.valid, "RAG_DEMO_ACCESS_CODE": "short"}
        self.assertNotIn(env["RAG_DEMO_ACCESS_CODE"], str(hosted_demo_issues(env)))

    def test_only_allowlisted_secrets_are_imported(self):
        target = {"UNCHANGED": "yes"}
        load_streamlit_secrets({"OPENAI_API_KEY": "dummy", "OTHER": "not-imported"}, target)
        self.assertEqual(target["OPENAI_API_KEY"], "dummy")
        self.assertNotIn("OTHER", target)
        self.assertEqual(target["UNCHANGED"], "yes")

    def test_missing_local_secrets_file_is_ok(self):
        target = {"OPENAI_API_KEY": "local"}
        load_streamlit_secrets(MissingSecrets(), target)
        self.assertEqual(target["OPENAI_API_KEY"], "local")

    def test_upload_size_and_session_count(self):
        self.assertTrue(permitted_upload(MAX_DEMO_UPLOAD_BYTES, 0))
        self.assertFalse(permitted_upload(MAX_DEMO_UPLOAD_BYTES + 1, 0))
        self.assertFalse(permitted_upload(0, 0))
        self.assertFalse(permitted_upload(100, 1))
        self.assertFalse(permitted_upload(True, 0))

    def test_question_length_and_session_count(self):
        self.assertTrue(permitted_question("What is SQL?", 0))
        self.assertTrue(permitted_question("What is SQL?", MAX_DEMO_QUESTIONS_PER_SESSION - 1))
        self.assertFalse(permitted_question("What is SQL?", MAX_DEMO_QUESTIONS_PER_SESSION))
        self.assertFalse(permitted_question(" ", 0))
        self.assertFalse(permitted_question("a" * 401, 0))

    def test_cloud_entrypoint_forces_gate(self):
        root = Path(__file__).resolve().parents[1]
        code = (root / "app" / "streamlit_cloud.py").read_text(encoding="utf-8")
        self.assertIn('os.environ["RAG_HOSTED_DEMO"] = "1"', code)

    def test_cloud_dependency_list_pins_cpu_wheels(self):
        root = Path(__file__).resolve().parents[1]
        req = (root / "app" / "requirements.txt").read_text(encoding="utf-8")
        self.assertIn("torch==2.12.0+cpu", req)
        self.assertIn("torchvision==0.27.0+cpu", req)
        self.assertIn("--extra-index-url https://download.pytorch.org/whl/cpu", req)

    def test_secrets_toml_is_gitignored(self):
        root = Path(__file__).resolve().parents[1]
        self.assertIn(".streamlit/secrets.toml", (root / ".gitignore").read_text())


if __name__ == "__main__":
    unittest.main()
