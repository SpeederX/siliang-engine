"""Check the real parser with a built server. No GGUF or GPU is needed."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import unittest


class HybridServerOptions(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        binary = os.environ.get("SILIANG_TEST_SERVER")
        if not binary:
            raise unittest.SkipTest("set SILIANG_TEST_SERVER to exercise the server CLI")
        cls.binary = Path(binary).resolve(strict=True)

    def invoke(self, *args: str) -> tuple[int, str]:
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("LLAMA_", "GGML_", "SILIANG_"))}
        result = subprocess.run([self.binary, *args], env=env, capture_output=True, timeout=60)
        return result.returncode, (result.stderr + result.stdout).decode(errors="replace")

    def test_server_options(self) -> None:
        code, output = self.invoke("--help")
        self.assertEqual(code, 0)
        for option in ("l2-lazy", "l2-preload", "decode-l2-retain", "hybrid-gpu-skip-cpu",
                       "hybrid-activation-only", "hybrid-activation-warmup",
                       "hybrid-pinned-cpu-pct", "hybrid-stream-miss"):
            self.assertIn("--expert-cache-" + option, output)

    def test_incompatible_options(self) -> None:
        cases = [
            (["--expert-cache-l2-mib", "0", "--expert-cache-l2-preload"], "L2 preload needs"),
            (["--expert-cache-l2-lazy"], "lazy L2 needs"),
            (["--expert-cache-hybrid-stream-miss"], "streaming a miss requires"),
            (["--expert-cache-hybrid-activation-warmup", "1"], "activation-only requires"),
            (["--expert-cache-hybrid-pinned-cpu-pct", "40"], "pinned CPU percentage requires"),
            (["--expert-cache-hybrid-pinned-cpu-pct", "-1"], "pinned CPU percentage must"),
            (["--expert-cache-hybrid-pinned-cpu-pct", "101"], "pinned CPU percentage must"),
        ]
        for options, message in cases:
            with self.subTest(options=options):
                code, output = self.invoke(
                    "--model", "unused.gguf", "--expert-cache", "--expert-cache-l2-mib", "32",
                    "--expert-cache-l1-k", "10", "--expert-cache-exchange-r", "20",
                    "--expert-cache-elevator-p", "20", *options)
                self.assertNotEqual(code, 0)
                self.assertIn(message, output[:2400])


if __name__ == "__main__":
    unittest.main()
