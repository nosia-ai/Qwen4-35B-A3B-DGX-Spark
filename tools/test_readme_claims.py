#!/usr/bin/env python3
"""Published Qwen4 examples must address the same server as a default launch."""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]


class OperatorDocs(unittest.TestCase):
    def test_examples_use_qwen4_on_the_default_port(self):
        for path in ("README.md", "docs/serving.md", "docs/qwen4-fp8.md"):
            with self.subTest(path=path):
                text = (ROOT / path).read_text()
                self.assertIn("Qwen4-35B-A3B-FP8", text)
                self.assertIn("http://127.0.0.1:8888/v1/models", text)
                self.assertIn("524,288", text)
                self.assertIn("1,048,576", text)
                ports = re.findall(r"http://(?:127\.0\.0\.1|localhost|<spark-address>):([0-9]+)", text)
                self.assertEqual(set(ports), {"8888"})


if __name__ == "__main__":
    unittest.main()
