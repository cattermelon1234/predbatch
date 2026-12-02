import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serving_tests import common


class ScriptInterpreterTest(unittest.TestCase):
    def write(self, text: str) -> Path:
        path = Path(self.tmp.name) / "vllm"
        path.write_text(text)
        return path

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        common.vllm_executable.cache_clear()
        common.vllm_python.cache_clear()

    def tearDown(self):
        self.tmp.cleanup()
        common.vllm_executable.cache_clear()
        common.vllm_python.cache_clear()

    def test_plain_and_long_path_shebangs(self):
        self.assertEqual(
            common.script_interpreter(self.write("#!/venv/bin/python3\nimport x\n")),
            "/venv/bin/python3",
        )
        long_form = "#!/bin/sh\n'''exec' \"/very/long/venv/bin/python\" \"$0\" \"$@\"\n' '''\n"
        self.assertEqual(
            common.script_interpreter(self.write(long_form)), "/very/long/venv/bin/python"
        )
        self.assertIsNone(common.script_interpreter(self.write("echo hi\n")))

    def test_stale_venv_is_reported(self):
        script = self.write("#!/gone/node/uv-python/bin/python3.12\n")
        with (
            mock.patch.object(common.shutil, "which", return_value=str(script)),
            self.assertRaises(SystemExit) as caught,
        ):
            common.vllm_executable()
        self.assertIn("setup_node.sh", str(caught.exception))

    def test_vllm_python_and_resolve_use_the_venv(self):
        script = self.write(f"#!{sys.executable}\n")
        with mock.patch.object(common.shutil, "which", return_value=str(script)):
            self.assertEqual(common.vllm_python(), sys.executable)
            resolved = common.resolve(["vllm", "bench", "serve"])
        self.assertTrue(os.path.isabs(resolved[0]))
        self.assertEqual(resolved[1:], ["bench", "serve"])
        self.assertEqual(common.resolve(["python", "x.py"]), ["python", "x.py"])


if __name__ == "__main__":
    unittest.main()
