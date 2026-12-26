"""Functional controls for measurement, separation and reproducibility."""
import base64
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from .bench import (HERE, _bits, _node, evaluate_y4m, generate_corpus,
                    read_y4m, write_y4m)


class VidaBenchTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_vendored_sources_match_git_blobs(self):
        for item in json.loads((HERE/'vendor'/'manifest.json').read_text()):
            repo=item['repository'].split('/')[-1]
            data=(HERE/'vendor'/repo/item['path']).read_bytes()
            blob=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
            self.assertEqual(blob,item['blob_sha'])

    def test_seed_split_and_repeat_generation(self):
        a=generate_corpus(self.root/'a',width=128,frames=2)
        b=generate_corpus(self.root/'b',width=128,frames=2)
        self.assertEqual([x['sha256'] for x in a['clips']], [x['sha256'] for x in b['clips']])
        self.assertEqual(len(a['clips']),6)
        namespaces={s:set() for s in ('dev','exam')}
        for c in a['clips']:
            for f in c['metadata']['frames']:
                namespaces[c['split']].update(p['namespace'] for p in f['patches'])
        self.assertFalse(namespaces['dev'] & namespaces['exam'])
        dev={hashlib.sha256(_bits(ns,40).tobytes()).hexdigest() for ns in namespaces['dev']}
        exam={hashlib.sha256(_bits(ns,40).tobytes()).hexdigest() for ns in namespaces['exam']}
        self.assertFalse(dev & exam)
        with self.assertRaises(FileExistsError):
            generate_corpus(self.root/'a',width=128,frames=2)

    def test_identical_and_known_error(self):
        clip=generate_corpus(self.root/'corpus',width=128,frames=2,splits=('dev',))['clips'][0]
        same=evaluate_y4m(clip['y4m'],clip['y4m'],clip['metadata'])
        self.assertTrue(same['exact'])
        self.assertEqual(same['sse_y'],0)
        self.assertIsNone(same['psnr_y_pooled_db'])
        self.assertEqual(same['ssim_y_mean'],1)
        self.assertEqual(same['carta']['totals']['correct'],3200)
        _,frames=read_y4m(clip['y4m'])
        ys=[f[0].copy() for f in frames]
        ys[0][0,0]=int(ys[0][0,0])+1
        candidate=self.root/'changed.y4m'
        write_y4m(candidate,ys)
        changed=evaluate_y4m(clip['y4m'],candidate,clip['metadata'])
        self.assertFalse(changed['exact'])
        self.assertEqual(changed['sse_y'],1)
        self.assertEqual(changed['samples_y'],128*128*2)
        self.assertEqual(changed['max_abs_diff_y'],1)
        self.assertIsInstance(changed['psnr_y_pooled_db'],float)

    def test_actual_carta_bits_cross_language_and_wrong_key(self):
        ns='unit/carta'
        key=_node({'action':'targets','items':[{'namespace':ns,'n':40}]})[0]
        python_rows=[''.join(map(str,row)) for row in _bits(ns,40).tolist()]
        self.assertEqual(key['blocks'][0]['bits'],python_rows)
        tile=(239-223*_bits(ns,40)).repeat(2,0).repeat(2,1)
        frame=np.full((128,128),239,np.uint8);frame[24:104,24:104]=tile
        def encode(a):
            return {'width':128,'height':128,'gray_base64':base64.b64encode(a.tobytes()).decode()}
        patch={'namespace':ns,'n':40,'left':24,'top':24,'side':80}
        inverted=frame.copy();inverted[24:104,24:104]=255-tile
        r=_node({'reference':[encode(frame)],'candidate':[encode(inverted)],
                 'metadata':{'frames':[{'patches':[patch]}]}})
        self.assertEqual(r['totals']['reference_correct'],1600)
        self.assertEqual(r['totals']['wrong'],1600)
        self.assertEqual(r['totals']['unread'],0)

    def test_carta_undersampling_abstains(self):
        a=np.full((128,128),239,np.uint8)
        encoded={'width':128,'height':128,'gray_base64':base64.b64encode(a.tobytes()).decode()}
        r=_node({'reference':[encoded],'candidate':[encoded], 'metadata':{'frames':[{'patches':[
            {'namespace':'unit/undersampling','n':40,'left':44,'top':44,'side':40}]}]}})
        self.assertEqual(r['totals']['unread'],1600)
        self.assertEqual(r['coverage'],0)
        self.assertEqual(r['frames'][0]['patches'][0]['candidate']['reason'],'sampling')

    def test_truncated_video_rejected(self):
        p=self.root/'bad.y4m'
        p.write_bytes(b'YUV4MPEG2 W128 H128 F24:1 C420jpeg\nFRAME\n'+bytes(3))
        with self.assertRaisesRegex(ValueError,'Truncated'):
            read_y4m(p)

    def test_range_tags_explicit_mismatch_and_missing_tag(self):
        clip=generate_corpus(self.root/'range',width=128,frames=2,splits=('dev',))['clips'][0]
        source=Path(clip['y4m']).read_bytes()
        untagged=self.root/'untagged.y4m'
        untagged.write_bytes(source.replace(b' XCOLORRANGE=FULL',b'',1))
        result=evaluate_y4m(clip['y4m'],untagged,clip['metadata'])
        self.assertTrue(result['exact'])
        self.assertEqual(result['metric_config']['reference_color_range_tag'],'FULL')
        self.assertEqual(result['metric_config']['candidate_color_range_tag'],'unspecified')
        limited=self.root/'limited.y4m'
        limited.write_bytes(source.replace(b'XCOLORRANGE=FULL',b'XCOLORRANGE=LIMITED',1))
        self.assertEqual(read_y4m(limited)[0]['color_range'],'LIMITED')
        with self.assertRaisesRegex(ValueError,'Explicit LIMITED'):
            evaluate_y4m(clip['y4m'],limited,clip['metadata'])


if __name__=='__main__':
    unittest.main()
