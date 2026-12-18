"""Small synthetic single-trial panels with in-memory receipts only."""
from io import BytesIO
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import audit_stage81_block as block
import numpy as np
import score_stage81 as s

a = block.a


def encoded(row):
    return json.dumps(row).encode()


class BlockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = []
        for t,i,k,snr in product((1,0,2,3,4),range(10),a.SEEDS,a.SNR):
            stem = f'snr{a.SNR[snr]}_image{i:02d}_trial{t}'
            cls.cases.append(dict(key=f'{stem}_seed{k}',stem=stem,trial=t,image_index=i,seed=k,snr_db=snr))
        ids = np.zeros(256,dtype='<i4')
        ids[0] = 1
        stream = BytesIO()
        np.savez_compressed(stream,ids=ids)
        cls.raw = stream.getvalue()
        cls.hashes = dict(array_sha256=a.digest(cls.raw),ids_sha256=a.digest(ids.tobytes()))

    def setUp(self):
        zero = (0,)*256
        rx = (1,)+(0,)*255
        src = dict(tx=zero,rx=rx,mask=(True,)+(False,)*255,reference=rx)
        self.inputs = {c['stem']:src for c in self.cases}
        prior = (zero,a.recount(zero,rx,src['mask'],zero))
        self.previous = {c['key']:prior for c in self.cases}
        self.files = {}
        counts = a.recount(zero,rx,src['mask'],rx)
        for i,c in enumerate(self.cases):
            row = dict(c,**counts,**self.hashes,origin='fresh',plan_sha256=a.PLAN81_HASH,steps=8,
                       dropped_steps=8,dummy_label=0,shard=(i//2)%3,changed_vs_historical=0,
                       probe_999_exact=True if a.probe_case(c) else None)
            path = block.RUN/'stage81_cases'/(c['key']+'.json')
            self.files[path] = encoded(row)
            self.files[path.with_suffix('.npz')] = self.raw
        read = patch.object(Path,'read_bytes',lambda path:self.files[path])
        read.start()
        self.addCleanup(read.stop)
        sha = patch.object(block,'sha',side_effect=lambda p:p.name)
        sha.start()
        self.addCleanup(sha.stop)

    def token(self,t):
        return block.token_receipt(self.cases,t,self.inputs,self.previous)

    def change(self,index,**values):
        path = block.RUN/'stage81_cases'/(self.cases[index]['key']+'.json')
        self.files[path] = encoded(dict(a.decode(self.files[path]),**values))

    def test_four_fresh_trials(self):
        for t in (0,2,3,4):
            receipt = self.token(t)
            self.assertEqual(receipt['trials'],[t])
            self.assertEqual(receipt['placeholder_probes'],0)
            self.assertEqual(receipt['dropped_steps'],480)
            self.assertEqual(receipt['matched_historical_ids'],5120)
            self.assertEqual(len(receipt['case_sha256']),60)
            self.assertEqual(receipt['auditor_sha256'],'audit_stage81_block.py')
            pairs = receipt['class_pairs_without_to_with']
            self.assertEqual([r['newly_correct'] for r in pairs.values()],[30,30])

    def test_preserve_original_indices_and_grid(self):
        self.assertEqual(block.select_trial(self.cases,0)[0][0],60)
        self.assertEqual(block.select_trial(self.cases,4)[-1][0],299)
        for cases in (self.cases[:-1],self.cases[:-1]+[self.cases[-2]]):
            with self.assertRaises(ValueError):
                block.select_trial(cases,4)
        with self.assertRaises(ValueError):
            block.select_trial(self.cases,5)

    def test_wrong_shard_or_invented_probe(self):
        for field,value in [('shard',2),('probe_999_exact',False),('probe_999_exact',True),
                            ('dropped_steps',7),('dummy_label',999)]:
            with self.subTest(field=field),self.assertRaises(ValueError):
                self.change(60,**{field:value})
                self.token(0)
            self.change(60,shard=0,probe_999_exact=None,dropped_steps=8,dummy_label=0)

    def test_first_seed_must_match_archive(self):
        target = self.cases[60]['stem']
        self.inputs[target] = dict(self.inputs[target],reference=(0,)*256)
        self.change(60,changed_vs_historical=1)
        with self.assertRaisesRegex(ValueError,'Historical control'):
            self.token(0)

    def test_trial_one_is_read_only(self):
        receipt = self.token(1)
        self.assertEqual(receipt['auditor_sha256'],'audit_stage81_trial1.py')
        self.assertEqual(receipt['placeholder_probes'],2)
        path = Path('synthetic_original.json')
        with patch.object(block,'save') as save:
            self.files[path] = encoded(receipt)
            block.publish(path,receipt,readonly=True)
            with self.assertRaises(ValueError):
                block.publish(path,{},readonly=True)
            del self.files[path]
            with self.assertRaises(KeyError):
                block.publish(path,receipt,readonly=True)
            save.assert_not_called()

    def test_score_verification_only(self):
        tokens = self.token(0)
        loc = SimpleNamespace(scores=Path('synthetic_scores'),score_lock=Path('synthetic_lock'))
        identity = dict(path=a.ARM,plan_sha256=a.PLAN81_HASH)
        self.files[loc.score_lock] = encoded(identity)
        for key in tokens['case_sha256']:
            self.files[loc.scores/(key+'.json')] = encoded(dict(key=key))
        control = {'direct':dict(absolute_drift={'psnr_raw':1e-8})}
        def read_generated(loc,c,identity,hist):
            return None,tokens['case_sha256'][c['key']]
        with patch.object(s,'Locations',return_value=loc), \
                patch.object(s,'prepare',return_value=(self.cases,self.inputs,{},identity)), \
                patch.object(s,'Scorer') as scorer, \
                patch.object(s,'read_generated',side_effect=read_generated), \
                patch.object(s,'controls_for',return_value=control) as controls, \
                patch.object(s,'score_row',side_effect=lambda c,*args:dict(key=c['key'])):
            output = block.score_receipt(self.cases,0,tokens)
            scorer.assert_called_once_with(loc,{},verify_only=True)
            self.assertEqual(controls.call_count,20)
            self.assertEqual(len(output['case_sha256']),60)
            self.assertEqual(output['source_receptions'],20)
            self.assertEqual(output['max_absolute_drift'],1e-8)
            path = loc.scores/(self.cases[60]['key']+'.json')
            self.files[path] = encoded(dict(key='wrong'))
            with self.assertRaisesRegex(ValueError,'Score changed'):
                block.score_receipt(self.cases,0,tokens)


if __name__=='__main__':
    unittest.main()
