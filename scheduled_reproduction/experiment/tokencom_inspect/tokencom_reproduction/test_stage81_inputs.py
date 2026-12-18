"""Synthetic no-class controls. No private data, model or file writes needed."""
from io import BytesIO
from itertools import product
import unittest

import numpy as np

from audit_stage81_inputs import (
    ARM, AUDIT80_HASH, PLAN80_HASH, PUBLIC80_HASH, SEEDS, SNR, bitmap,
    check_plan, digest, full_summary, probe_case, recount, verify_new,
)


def fixtures():
    cases = []
    for t,i,k,s in product((1,0,2,3,4),range(10),SEEDS,SNR):
        stem = f'snr{SNR[s]}_image{i:02d}_trial{t}'
        cases.append(dict(key=f'{stem}_seed{k}',image_index=i,trial=t,snr_db=s,stem=stem,seed=k))
    old = dict(stage=80,stage79_runner_sha256='runner',cases=cases,seeds=list(SEEDS),
               snr_db=list(SNR),images=10,trials=list(range(5)),expected_cases=300,threads=4,
               shards=3,generation_parameters={},author_source_sha256={},weights={},source_sha256={})
    plan = dict(old,stage=81,path=ARM,class_mode=0,dummy_label=0,stage80_plan_sha256=PLAN80_HASH,
                stage80_audit_sha256=AUDIT80_HASH,stage80_public_sha256=PUBLIC80_HASH,new_generations=300,
                reused_from_stage79=0,probe_count=2)
    return old,plan


class Verification(unittest.TestCase):
    def setUp(self):
        self.old,self.plan = fixtures()
        self.cases = self.plan['cases']
        self.zero = (0,)*256
        self.damaged = (1,)+(0,)*255
        self.mask = (True,)+(False,)*255
        self.source = dict(tx=self.zero,rx=self.damaged,mask=self.mask,reference=self.damaged)

    def example(self,i):
        c = self.cases[i]
        array = np.array(self.damaged,dtype='<i4')
        stream = BytesIO()
        np.savez_compressed(stream,ids=array)
        raw = stream.getvalue()
        r = recount(self.zero,self.damaged,self.mask,self.damaged)
        row = dict(c,**r,ids_sha256=digest(array.tobytes()),array_sha256=digest(raw),
                   shard=(i//2)%3,steps=15,dropped_steps=15,dummy_label=0,changed_vs_historical=0,
                   origin='fresh',probe_999_exact=True if i in (0,1) else None,plan_sha256='hash')
        return c,row,raw

    def test_plan(self):
        self.assertEqual(len(check_plan(self.plan,self.old)),300)
        for name,value in [('threads',3),('weights',{'fake':1}),('path','receiver_crc_with_cmi'),
                           ('class_mode',1),('dummy_label',999),('new_generations',240),
                           ('probe_count',3),('cases',self.cases[::-1]),('stage80_public_sha256','x')]:
            with self.subTest(name=name),self.assertRaises(ValueError):
                check_plan(dict(self.plan,**{name:value}),self.old)

    def test_shards_and_two_probes(self):
        self.assertEqual([i for i,c in enumerate(self.cases) if probe_case(c)],[0,1])
        for i in (0,1,2,4,5,6,298,299):
            c,r,raw = self.example(i)
            ids,counts = verify_new(i,c,'hash',self.source,r,raw)
            self.assertEqual(ids,self.damaged)
            self.assertEqual(counts['changed_vs_historical'],0)

    def test_false_and_missing_probes(self):
        for i,value in [(0,False),(1,None),(0,1),(2,True),(3,False)]:
            c,r,raw = self.example(i)
            with self.subTest(index=i,value=value),self.assertRaises(ValueError):
                verify_new(i,c,'hash',self.source,dict(r,probe_999_exact=value),raw)

    def test_receipt_invariants(self):
        c,r,raw = self.example(2)
        for k,v in [('origin','stage79'),('previous_receipt_sha256','old'),('dummy_label',999),
                    ('dropped_steps',14),('shard',0),('plan_sha256','wrong'),('changed_vs_historical',1)]:
            with self.subTest(field=k),self.assertRaises(ValueError):
                verify_new(2,c,'hash',self.source,dict(r,**{k:v}),raw)

    def test_unmasked_changed(self):
        c,r,raw = self.example(0)
        with self.assertRaisesRegex(ValueError,'unmasked ID'):
            verify_new(0,c,'hash',dict(self.source,mask=(False,)*256,rx=self.zero),r,raw)

    def test_bitmap_order(self):
        self.assertEqual(bitmap([True]+[False]*254+[True]),'8'+'0'*62+'1')

    def test_no_class_baseline_and_direction(self):
        inputs = {c['stem']:self.source for c in self.cases}
        matched = dict(recount(self.zero,self.damaged,self.mask,self.damaged),changed_vs_historical=0)
        changed = dict(recount(self.zero,self.damaged,self.mask,self.zero),changed_vs_historical=1)
        new = {c['key']:(self.damaged,matched) for c in self.cases}
        old = {c['key']:(self.zero,changed) for c in self.cases}
        full = full_summary(self.cases,inputs,new,old)
        self.assertTrue(full['all_checks_passed'])
        self.assertEqual(full['historical_baseline']['path'],ARM)
        self.assertEqual(full['historical_baseline']['exact_frames'],100)
        for row in full['class_pairs_without_to_with'].values():
            self.assertEqual((row['newly_correct'],row['newly_wrong']),(150,0))
        new[self.cases[0]['key']] = (self.zero,changed)
        bad = full_summary(self.cases,inputs,new,old)
        self.assertFalse(bad['all_checks_passed'])
        self.assertEqual(bad['historical_baseline']['exact_frames'],99)


if __name__=='__main__':
    unittest.main()
