"""Offline NVIDIA discovery/build tests. Never allocate a Colab runtime."""
import ctypes
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from experiments.colab import hzv_colab as h


H100 = "NVIDIA H100 80GB HBM3, 9.0, 570.00, 81559\n"


class DeviceTests(unittest.TestCase):
    def query(self, values, expected=None):
        with patch.object(h.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
                patch.object(h, "run", side_effect=values) as run:
            result = h.identify_gpu(expected)
        return result, run

    def test_real_model_names(self):
        for name in ("NVIDIA H100 80GB HBM3", "NVIDIA H100 PCIe", "NVIDIA H100 NVL", "NVIDIA H100-SXM5-80GB"):
            result, _ = self.query([f"{name}, 9.0, 570.00, 81559\n"], "H100")
            self.assertEqual((result["model"], result["architecture"]), ("H100", "90"))
        for name in ("NVIDIA A100-SXM4-40GB", "NVIDIA A100 80GB PCIe"):
            result, _ = self.query([f"{name}, 8.0, 570.00, 40960\n"], "A100")
            self.assertEqual(result["architecture"], "80")

    def test_reject_other_gpu_or_wrong_capability(self):
        for row in ("Tesla T4, 7.5, 570.00, 16384\n", "NVIDIA H200, 9.0, 570.00, 141312\n",
                    "NVIDIA H100 80GB HBM3, 8.0, 570.00, 81559\n",
                    "NVIDIA H100 80GB HBM3, N/A, 570.00, 81559\n"):
            with self.subTest(row=row), self.assertRaises(RuntimeError):
                self.query([row], "H100")

    def test_retries_empty_once(self):
        result, run = self.query(["\n", H100])
        self.assertEqual(result["architecture"], "90")
        self.assertEqual(run.call_count, 2)
        self.assertTrue(all(c.kwargs["timeout"] == 15 for c in run.call_args_list))

    def test_retries_timeout_once(self):
        result, run = self.query([subprocess.TimeoutExpired(["nvidia-smi"], 15), H100])
        self.assertEqual(result["architecture"], "90")
        self.assertEqual(run.call_count, 2)

    def test_stops_after_two_empty_or_timeout_results(self):
        for values in (["", ""], [subprocess.TimeoutExpired(["nvidia-smi"], 15)] * 2):
            with patch.object(h.shutil, "which", return_value="nvidia-smi"), \
                    patch.object(h, "run", side_effect=values) as run, \
                    self.assertRaisesRegex(RuntimeError, "dos intentos"):
                h.identify_gpu()
            self.assertEqual(run.call_count, 2)

    def test_legacy_field_falls_back_to_same_gpu_driver(self):
        unsupported = RuntimeError('Field "compute_cap" is not a valid field to query.')
        row = "NVIDIA H100 80GB HBM3, 00000000:00:1E.0, 570.00, 81559\n"
        with patch.object(h, "_driver_compute_capability", return_value="9.0") as capability:
            result, run = self.query([unsupported, row], "H100")
        self.assertEqual(result["architecture"], "90")
        capability.assert_called_once_with("00000000:00:1E.0")
        self.assertIn("--query-gpu=name,pci.bus_id,driver_version,memory.total", run.call_args.args[0])

    def test_driver_fallback_failure_is_not_inferred_from_name(self):
        unsupported = RuntimeError('Field "compute_cap" is not a valid field to query.')
        row = "NVIDIA H100 80GB HBM3, 00000000:00:1E.0, 570.00, 81559\n"
        with patch.object(h, "_driver_compute_capability", side_effect=RuntimeError("driver unavailable")), \
                self.assertRaisesRegex(RuntimeError, "driver unavailable"):
            self.query([unsupported, row], "H100")

    def test_real_driver_query_binds_gpu_by_pci_id(self):
        def get_device(output, pci):
            self.assertEqual(pci, b"00000000:00:1E.0")
            output._obj.value = 2
            return 0
        def get_attribute(output, attribute, device):
            self.assertEqual(device.value, 2)
            output._obj.value = {75: 9, 76: 0}[attribute]
            return 0
        driver = SimpleNamespace(cuInit=MagicMock(return_value=0),
            cuDeviceGetByPCIBusId=MagicMock(side_effect=get_device),
            cuDeviceGetAttribute=MagicMock(side_effect=get_attribute))
        with patch.object(ctypes, "CDLL", return_value=driver):
            self.assertEqual(h._driver_compute_capability("00000000:00:1E.0"), "9.0")
        driver.cuInit.assert_called_once_with(0)
        self.assertEqual(driver.cuDeviceGetAttribute.call_count, 2)

    def test_driver_failure_remains_error(self):
        driver = SimpleNamespace(cuInit=MagicMock(return_value=35),
            cuDeviceGetByPCIBusId=MagicMock(), cuDeviceGetAttribute=MagicMock())
        with patch.object(ctypes, "CDLL", return_value=driver), self.assertRaisesRegex(RuntimeError, "código 35"):
            h._driver_compute_capability("00000000:00:1E.0")
        driver.cuDeviceGetByPCIBusId.assert_not_called()

    def test_other_driver_errors_are_not_retried_or_hidden(self):
        with patch.object(h.shutil, "which", return_value="nvidia-smi"), \
                patch.object(h, "run", side_effect=RuntimeError("Failed to initialize NVML: Driver/library version mismatch")) as run, \
                patch.object(h, "_driver_compute_capability") as fallback, \
                self.assertRaisesRegex(RuntimeError, "Driver/library version mismatch"):
            h.identify_gpu()
        self.assertEqual(run.call_count, 1)
        fallback.assert_not_called()

    def test_malformed_rows_are_actionable(self):
        for row in ("NVIDIA H100\n", H100 + H100,
                    "NVIDIA H100, 9.0, 570.00, [N/A]\n"):
            with self.subTest(row=row), self.assertRaises(RuntimeError):
                self.query([row])


class CompilerTests(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory(prefix="hzv-device-test-")
        self.addCleanup(self.scratch.cleanup)
        self.folder = Path(self.scratch.name)
        self.nvcc = self.folder / "nvcc"
        self.nvcc.touch()
        (self.folder / "kernels").mkdir()
        self.names = [f"kernel_{i}" for i in range(14)]
        (self.folder / "kernels/hzv_sm75.cu").write_text("\n".join(
            f'extern "C" __global__ void {name}() {{}}' for name in self.names))

    def invoke(self, behavior, cc="90"):
        with patch.object(h.shutil, "which", return_value=str(self.nvcc)), \
                patch.object(h, "run", side_effect=behavior) as run:
            result = h.build_gpu(self.folder, cc)
        return result, run

    def test_version_checked_before_compile_and_all_symbols_required(self):
        def behavior(args, *pos, **kwargs):
            if args[-1] == "--version":
                return "Cuda compilation tools, release 13.0, V13.0.88\n"
            self.assertIn("--gpu-architecture=sm_90", args)
            self.assertEqual(kwargs["timeout"], 150)
            Path(args[-1]).write_bytes(b"\0".join(n.encode() for n in self.names) + b"\0")
            return ""
        result, run = self.invoke(behavior)
        self.assertEqual(result["kernels"], 14)
        self.assertEqual(run.call_args_list[0].args[0][-1], "--version")
        self.assertTrue((self.folder / "build/hzv_sm75.cubin").is_file())
        self.assertEqual(list((self.folder / "build").glob(".*.cubin")), [])

    def test_too_old_nvcc_rejected_before_compile(self):
        with patch.object(h.shutil, "which", return_value=str(self.nvcc)), \
                patch.object(h, "run", return_value="Cuda compilation tools, release 11.7, V11.7.99\n") as run, \
                self.assertRaisesRegex(RuntimeError, "11.8"):
            h.build_gpu(self.folder, "90")
        self.assertEqual(run.call_count, 1)

    def test_missing_symbol_does_not_replace_good_binary(self):
        (self.folder / "build").mkdir()
        target = self.folder / "build/hzv_sm75.cubin"
        target.write_bytes(b"previous verified binary")
        def behavior(args, *pos, **kwargs):
            if args[-1] == "--version":
                return "Cuda compilation tools, release 13.0, V13.0.88\n"
            Path(args[-1]).write_bytes(b"kernel_0\0")
            return ""
        with self.assertRaisesRegex(RuntimeError, "14 kernels"):
            self.invoke(behavior)
        self.assertEqual(target.read_bytes(), b"previous verified binary")
        self.assertEqual(list((self.folder / "build").glob(".*.cubin")), [])

    def test_timeout_names_compile_stage_and_architecture(self):
        def behavior(args, *pos, **kwargs):
            if args[-1] == "--version":
                return "Cuda compilation tools, release 13.0, V13.0.88\n"
            raise subprocess.TimeoutExpired(args, 150)
        with self.assertRaisesRegex(RuntimeError, "compilación CUDA sm_90"):
            self.invoke(behavior)


if __name__ == "__main__":
    unittest.main()
