"""Check rejection paths using only the published development panel."""
from pathlib import Path
import json
import unittest

from verify_multiseed import validate, variation
import numpy as np


class PanelChecks(unittest.TestCase):
    def setUp(self):
        root=Path(__file__).resolve().parent
        local=root/'runs/stage79_public_rows.json'
        path=local if local.exists() else root.parents[2]/'evidence/stage79_public_rows.json'
        self.doc=json.loads(path.read_bytes())
        self.first=self.doc['rows'][0]
        self.sig=self.doc['signals'][self.first['key'].split('_seed')[0]]

    def failcheck(self):
        with self.assertRaises(ValueError):
            validate(self.doc,79)

    def test_complete(self):
        self.assertEqual(len(validate(self.doc,79)),60)

    def test_duplicate(self):
        self.doc['rows'][-1]=self.first.copy()
        self.failcheck()

    def test_reception_shift(self):
        self.first['trial']=3
        self.failcheck()

    def test_nonfinite(self):
        self.first['generated']['psnr_raw']=float('nan')
        self.failcheck()

    def test_denominator(self):
        self.first['ter_af']+=1/256
        self.failcheck()

    def test_direct_source_changed(self):
        self.first['direct']['lpips_normalized']+=.1
        self.failcheck()

    def test_unmasked_edit(self):
        self.first['after_bits']='f'*64
        self.failcheck()

    def test_seed_distance(self):
        self.sig['changed']['20261124_vs_20261125']='f'*64
        self.failcheck()

    def test_only_seed_variation(self):
        arr=np.zeros((10,5,3,4))
        arr[:,:,0,:]=1
        result=variation(arr)
        self.assertAlmostEqual(result['rms_trial_of_seed_means']['psnr_raw'],0.)
        self.assertAlmostEqual(result['rms_seed_within_reception']['psnr_raw'],np.sqrt(2)/3)

    def test_only_trial_variation(self):
        arr=np.zeros((10,5,3,4))
        arr[:,0,:,:]=1
        result=variation(arr)
        self.assertAlmostEqual(result['rms_trial_of_seed_means']['psnr_raw'],.4)
        self.assertAlmostEqual(result['rms_seed_within_reception']['psnr_raw'],0.)


if __name__=='__main__':
    unittest.main()
