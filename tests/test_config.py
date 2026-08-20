import os
import tempfile
import unittest
from unittest.mock import patch

from evalagent.config import Settings, load_dotenv


class DotenvTests(unittest.TestCase):
    def test_loads_valid_assignments_and_quoted_values(self):
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as handle:
            handle.write("# comment\n")
            handle.write("export EVALAGENT_LLM_PROVIDER=deepseek\n")
            handle.write('EVALAGENT_DEEPSEEK_API_KEY="test-key"\n')
            handle.write("invalid line\n")
            path = handle.name
        try:
            with patch.dict(os.environ, {}, clear=True):
                load_dotenv([path])
                self.assertEqual("deepseek", os.environ["EVALAGENT_LLM_PROVIDER"])
                self.assertEqual("test-key", os.environ["EVALAGENT_DEEPSEEK_API_KEY"])
        finally:
            os.unlink(path)
    def test_process_environment_has_priority(self):
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as handle:
            handle.write("EVALAGENT_LLM_PROVIDER=deepseek\n")
            path = handle.name
        try:
            with patch.dict(os.environ, {"EVALAGENT_LLM_PROVIDER": "custom"}, clear=True):
                load_dotenv([path])
                self.assertEqual("custom", os.environ["EVALAGENT_LLM_PROVIDER"])
        finally:
            os.unlink(path)


class QueueLeaseSettingsTests(unittest.TestCase):
    def test_queue_lease_defaults_to_harness_timeout(self):
        with patch.dict(
            os.environ, {"EVALAGENT_TIMEOUT_SECONDS": "90"}, clear=True
        ):
            settings = Settings.from_env()
        self.assertEqual(90, settings.timeout_seconds)
        self.assertEqual(90, settings.queue_lease_seconds)

    def test_queue_lease_can_explicitly_exceed_harness_timeout(self):
        with patch.dict(os.environ, {
            "EVALAGENT_TIMEOUT_SECONDS": "90",
            "EVALAGENT_QUEUE_LEASE_SECONDS": "120",
        }, clear=True):
            settings = Settings.from_env()
        self.assertEqual(120, settings.queue_lease_seconds)

    def test_queue_lease_cannot_be_shorter_than_harness_timeout(self):
        with patch.dict(os.environ, {
            "EVALAGENT_TIMEOUT_SECONDS": "120",
            "EVALAGENT_QUEUE_LEASE_SECONDS": "60",
        }, clear=True):
            with self.assertRaisesRegex(
                ValueError, "cannot be smaller than EVALAGENT_TIMEOUT_SECONDS"
            ):
                Settings.from_env()
