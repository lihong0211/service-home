"""AI 配置从项目 .env 加载，并保留启动环境的优先级。"""
import os
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch


CONFIG_SOURCE = Path(__file__).resolve().parents[1] / "config" / "ai.py"
VALUES = {
    "DASHSCOPE_BASE_URL": "https://example.invalid/compatible-mode/v1",
    "DEFAULT_CHAT_MODEL": "test-chat",
    "DEFAULT_EMBEDDING_MODEL": "test-embedding",
    "DEFAULT_RERANK_MODEL": "test-rerank",
    "DASHSCOPE_API_KEY": "test-key-not-a-secret",
}


class AIConfigTests(unittest.TestCase):
    def load(self, env=None):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config").mkdir()
            config = root / "config" / "ai.py"
            config.write_text(CONFIG_SOURCE.read_text())
            (root / ".env").write_text("\n".join(f"{k}={v}" for k, v in VALUES.items()))
            with patch.dict(os.environ, env or {}, clear=True):
                return runpy.run_path(str(config))

    def test_project_env_loaded_without_relying_on_cwd(self):
        config = self.load()
        for name in ("DASHSCOPE_BASE_URL", "DEFAULT_CHAT_MODEL", "DEFAULT_EMBEDDING_MODEL", "DEFAULT_RERANK_MODEL"):
            self.assertEqual(config[name], VALUES[name], name)

    def test_existing_environment_takes_priority(self):
        config = self.load({"DEFAULT_CHAT_MODEL": "deployment-chat"})
        self.assertEqual(config["DEFAULT_CHAT_MODEL"], "deployment-chat")
        self.assertEqual(config["DEFAULT_EMBEDDING_MODEL"], "test-embedding")

    def test_api_key_is_still_read_at_call_time(self):
        config = self.load()
        with patch.dict(os.environ, {"DASHSCOPE_API_KEY": "updated-test-key"}):
            self.assertEqual(config["dashscope_api_key"](), "updated-test-key")


if __name__ == "__main__":
    unittest.main()
