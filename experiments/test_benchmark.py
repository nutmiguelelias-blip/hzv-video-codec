"""Numerical controls for BD-rate reporting, independent of codec implementation."""
import unittest
from experiments.benchmark_hzv import bd_rate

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

if __name__=='__main__': unittest.main()
