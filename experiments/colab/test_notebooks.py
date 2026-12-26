"""Run the supplied cells offline and exercise the mobile failure paths."""
import base64
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import types
import unittest
from unittest.mock import Mock, patch
import zlib

from experiments.colab import hzv_colab as h
from experiments.colab import make_notebooks as builder
from experiments.colab import notebook_runtime as ui


class NotebookTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        cwd = Path.cwd()
        self.addCleanup(os.chdir, cwd)
        os.chdir(directory.name)
        self.output = io.StringIO()
        context = contextlib.redirect_stdout(self.output)
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)

    def cells(self, mobile):
        name = "HZV_Movil.ipynb" if mobile else "HZV_GPU.ipynb"
        n = builder.nb.read(builder.HERE / name, as_version=4)
        builder.nb.validate(n)
        cells = [c for c in n.cells if c.cell_type == "code"]
        self.assertTrue(all(not c.outputs and c.execution_count is None for c in cells))
        return [c.source for c in cells]

    def test_embedded_source_and_launcher(self):
        for mobile in (False, True):
            run, export = self.cells(mobile)
            self.assertIn(builder.engine_code(), run)
            # Compression can vary across zlib versions. Verify actual text.
            state = {}
            with patch("shutil.which", return_value=None):
                exec(run, state)
            files = json.loads(zlib.decompress(base64.b64decode(state["HZV_SOURCES"])))
            self.assertEqual(state["REVISION"], builder.SOURCE_REV)
            self.assertEqual(state["HZV_SHA256"], builder.SOURCE_DIGEST)
            for name, contents in files.items():
                self.assertEqual(contents.encode(), (builder.ROOT / name).read_bytes())
            self.assertEqual(len(files), 26)
            self.assertNotIn("checkout", state)
            self.assertNotIn("launch", state)
            self.assertNotIn("urllib.request", run)
            self.assertNotIn("verify_engine(", export)

    def test_driver_failure_after_assigned_gpu_never_returns_old_success(self):
        run, export = self.cells(True)
        state = {"ultimo_hzv": {"status": "cuda_verified", "attempt": "OLD"}}
        gpu = subprocess.CompletedProcess([], 0, b"NVIDIA H100 80GB HBM3, 9.0, 570, 81559\n", b"")
        driver = subprocess.CompletedProcess([], 1, b"", b"Traceback (most recent call last):\nOSError: libcuda.so.1 missing\n")
        with patch("shutil.which", return_value="nvidia-smi"), \
                patch("subprocess.run", side_effect=[gpu, driver]) as process, \
                patch("urllib.request.urlopen", side_effect=AssertionError("unexpected download")):
            exec(run, state)
            report = state["ultimo_hzv"]
            self.assertEqual((report["status"], report["stage"]), ("failed", "DRIVER"))
            self.assertEqual(report["gpu"]["model"], "H100")
            self.assertIn("FALLO [DRIVER] · " + report["attempt"], self.output.getvalue())
            self.assertNotIn("Traceback", report["error"])
            self.assertEqual(json.loads(next(Path(".").glob("hzv-debug-*.json")).read_text()), report)
            self.output.seek(0)
            self.output.truncate()
            exec(export, state)
            self.assertEqual(json.loads(self.output.getvalue()), report)
            self.assertEqual(process.call_count, 2)

    def test_compile_failure_saves_progress_and_redacts_credentials(self):
        def fail(**kwargs):
            kwargs["progress"]("NVCC", "Compilando")
            raise RuntimeError("nvcc failed token=DO_NOT_EXPORT https://example.org/private")
        result = ui.run_notebook(fail, h.REVISION, "", "")
        self.assertEqual(result["stage"], "NVCC")
        self.assertNotIn("DO_NOT_EXPORT", self.output.getvalue())
        self.assertNotIn("private", json.dumps(result))
        self.assertFalse(list(Path(".").glob("hzv-cuda_verified*")))

    def test_damaged_source_stops_before_writing(self):
        with self.assertRaisesRegex(ValueError, "fuentes"):
            ui.unpack_sources(Path.cwd(), builder.source_bundle(), "0"*64)
        self.assertFalse(list(Path(".").iterdir()))

    def test_export_has_no_dependency_on_browser_or_encoding(self):
        record = {"attempt": "test", "status": "failed", "stage": "NVCC"}
        colab = types.ModuleType("google.colab")
        colab.files = types.SimpleNamespace(download=Mock(side_effect=RuntimeError("offline")))
        with patch.dict("sys.modules", {"google.colab": colab}), \
                patch("subprocess.run", side_effect=AssertionError("must not re-encode")):
            ui.export_report(record)
        self.assertIn("sigue disponible", self.output.getvalue())
        self.assertEqual(json.loads(Path("hzv-debug-test.json").read_text()), record)
        self.assertFalse(list(Path(".").glob("hzv-cuda_verified*")))

    def test_offline_cpu_roundtrip_matches_reference(self):
        run, _ = self.cells(False)
        state = {}
        original = subprocess.run

        def offline(argv, **kwargs):
            self.assertNotIn(Path(argv[0]).name, {"git", "curl", "wget"})
            return original(argv, **kwargs)

        with patch("urllib.request.urlopen", side_effect=AssertionError("unexpected download")), \
                patch("subprocess.run", side_effect=offline):
            exec(run.replace('prueba = "CUDA"', 'prueba = "Solo CPU"', 1), state)
        report = state["ultimo_hzv"]
        self.assertEqual(report["status"], "cpu_only", report)
        self.assertIsNone(report["gpu"])
        self.assertEqual([c["depth"] for c in report["clips"]], [8, 10])
        for clip in report["clips"]:
            record = clip["checks"]["cpu"]
            self.assertEqual(record["encode"]["inloop_yuv_sha256"], record["decode"]["cpu"]["yuv_sha256"])
            self.assertTrue(record["decode"]["cpu"]["crc_all_passed"])
            self.assertEqual(clip["source_sha256"], hashlib.sha256(h.synthetic_clip(clip["depth"])).hexdigest())
        self.assertEqual(len(list(Path(".").glob("hzv-cpu_only-*.json"))), 1)


if __name__ == "__main__":
    unittest.main()
