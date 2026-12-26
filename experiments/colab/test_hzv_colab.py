"""Connection tests run without OAuth, network, or allocating a Colab runtime."""
import contextlib
import io
import json
import unittest
from unittest.mock import patch

from experiments.colab import hzv_colab as h


class ColabTests(unittest.TestCase):
    def test_default_action_never_allocates(self):
        with patch.object(h.sys, "argv", ["hzv_colab.py"]), patch.object(h, "cli", return_value=["colab"]), \
                patch.object(h.subprocess, "call", return_value=0) as invoke, self.assertRaises(SystemExit):
            h.main()
        invoke.assert_called_once_with(["colab", "usage"])

    def test_device_gate(self):
        with patch.object(h.shutil, "which", return_value="nvidia-smi"), patch.object(h, "run") as query:
            query.return_value = "NVIDIA A100-SXM4-40GB, 8.0, 570.00, 40960\n"
            self.assertEqual(h.identify_gpu("A100")["architecture"], "80")
            with self.assertRaises(RuntimeError):
                h.identify_gpu("H100")
            query.return_value = "NVIDIA H100 80GB HBM3, 9.0, 570.00, 81920\n"
            self.assertEqual(h.identify_gpu()["architecture"], "90")
            query.return_value = "Tesla T4, 7.5, 570.00, 16384\n"
            with self.assertRaises(RuntimeError):
                h.identify_gpu()

    def test_missing_gpu_is_an_error(self):
        with patch.object(h.shutil, "which", return_value=None), self.assertRaises(RuntimeError):
            h.verify("A100")

    def test_wrong_device_or_skipped_kernels_are_an_error(self):
        record = dict(device="cpu", bit_depth=8, frames=12, gpu_kernel_ms=0)
        with self.assertRaises(RuntimeError):
            h.check_engine(record, "cuda", 8, 12)
        record["device"] = "cuda"
        with self.assertRaises(RuntimeError):
            h.check_engine(record, "cuda", 8, 12)

    def test_interactive_output_and_cpu_result(self):
        output = io.StringIO()
        incomplete = {"status": "cpu_only"}
        stream = io.StringIO("Prompt> HZV · CPU\n" + h.MARKER + json.dumps(incomplete) + "\nEnd")
        with contextlib.redirect_stdout(output):
            parsed = h.read_report(stream)
        self.assertEqual(output.getvalue(), "Prompt> HZV · CPU\nEnd")
        with self.assertRaises(RuntimeError):
            h.validate_report(parsed, "A100")


if __name__ == "__main__":
    unittest.main()
