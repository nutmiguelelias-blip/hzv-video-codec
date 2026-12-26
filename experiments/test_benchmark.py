"""Numerical controls for BD-rate reporting, independent of codec implementation."""
import unittest
from experiments.benchmark_hzv import bd_rate
from experiments.motion.benchmark import compute_curves, equal_rate

class BDRateTests(unittest.TestCase):
    def curve(self, scale=1, offset=0):
        return [dict(psnr_y=q+offset,file_bytes=scale*b) for q,b in zip([20,25,30,35],[100,200,400,800])]
    def test_identical(self):
        self.assertAlmostEqual(bd_rate(self.curve(),self.curve())['percent'],0,places=10)
    def test_known_rate_reduction(self):
        self.assertAlmostEqual(bd_rate(self.curve(),self.curve(.8))['percent'],-20,places=10)
    def test_no_extrapolation(self):
        self.assertEqual(bd_rate(self.curve(),self.curve(offset=30))['status'],'not_comparable')
    def test_nonmonotone_rejected(self):
        c=self.curve();c[1]['file_bytes']=900
        self.assertEqual(bd_rate(self.curve(),c)['status'],'not_comparable')
    def test_infinite_lossless_not_rd(self):
        c=[dict(psnr_y=None,file_bytes=b) for b in [100,200,400,800]]
        self.assertEqual(bd_rate(c,c)['status'],'not_comparable')

    def test_half_pixel_sensitivity_same_valid_points(self):
        rows = []
        for mode, factor, ssim in (("v20", 1, .9), ("vhalf", .8, .91)):
            points = self.curve(factor) + [dict(psnr_y=None, file_bytes=2000)]
            rows.extend(dict(p, mode=mode, clip="test", ssim_y=ssim) for p in points)
        result, = compute_curves(rows)
        self.assertEqual(result["psnr_interval"], [20, 35])
        self.assertAlmostEqual(result["percent"], -20)
        self.assertAlmostEqual(result["linear_percent"], -20)
        self.assertAlmostEqual(result["mean_ssim_y_delta_same_psnr"], .01)

    def test_half_pixel_reports_nonmonotone_scene(self):
        rows = [dict(p, mode=m, clip="test", ssim_y=.8)
                for m in ("v20", "vhalf") for p in self.curve()]
        rows[-1]["file_bytes"] = 10
        result, = compute_curves(rows)
        self.assertEqual(result["status"], "not_comparable")
        self.assertNotIn("linear_percent", result)

    def test_equal_rate_uses_intersection(self):
        rows = [dict(p, kbps=p["file_bytes"], mode=m, clip="test",
                     ssim_y=.8, psnr_u=None, psnr_v=31)
                for m, factor in (("v20", 1), ("vhalf", .5)) for p in self.curve(factor)]
        result, = equal_rate(rows)
        self.assertEqual(result["kbps_interval"], [100, 400])
        self.assertAlmostEqual(result["psnr_y"], 5)
        self.assertAlmostEqual(result["ssim_y"], 0)
        self.assertIsNone(result["psnr_u"])
        for p in rows:
            if p["mode"] == "vhalf":
                p["kbps"] *= .1
        self.assertEqual(equal_rate(rows)[0]["status"], "not_comparable")

if __name__=='__main__': unittest.main()
