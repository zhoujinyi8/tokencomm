"""Regression tests for trial reuse, shard assignment, and seed weighting."""
import unittest

import numpy as np

from audit_stage79_inputs import digest, panel, recount
from audit_stage80_inputs import case_check, per_image_counts
from test_stage79_inputs import archive, synthetic


class TrialChecks(unittest.TestCase):
    def setUp(self):
        self.rows = panel(synthetic(80),80)
        self.zero = tuple([0]*256)
        self.src = dict(tx=self.zero,rx=self.zero,reference=self.zero,mask=tuple([True]*256))
        ids = np.zeros(256,dtype='<i4')
        self.array = archive(ids)
        self.counts = dict(**recount(self.zero,self.zero,self.src['mask'],self.zero),changed_vs_historical=0)
        self.result = (self.zero,self.counts)
        self.item = dict(steps=12,array_sha256=digest(self.array),ids_sha256=digest(ids.tobytes()),
                         plan_sha256='79',**self.counts)

    def old(self):
        c = next(v for v in self.rows if v['trial']==1 and v['image_index']==2)
        historical = dict(c,shard=0,**self.item)
        ledger = {c['key']:('prior',historical,self.result)}
        updated = dict(historical,origin='stage79',previous_receipt_sha256='prior',plan_sha256='80')
        return c,updated,ledger

    def test_reused(self):
        c,receipt,ledger = self.old()
        self.assertEqual(case_check(c,'80',self.src,receipt,self.array,ledger),self.result)
        for k,v in [('origin','fresh'),('previous_receipt_sha256','fake'),('shard',2),('steps',11)]:
            with self.subTest(field=k),self.assertRaises(ValueError):
                case_check(c,'80',self.src,dict(receipt,**{k:v}),self.array,ledger)

    def test_edited_reuse_even_with_recomputed_receipt(self):
        c,receipt,ledger = self.old()
        altered = np.zeros(256,dtype='<i4')
        altered[4] = 7
        arr = archive(altered)
        fake = dict(receipt,array_sha256=digest(arr),ids_sha256=digest(altered.tobytes()),
                    changed_vs_historical=1,after=1,spoiled=1,masked_correct=255,ter_af=255/256)
        with self.assertRaisesRegex(ValueError,'Reused IDs'):
            case_check(c,'80',self.src,fake,arr,ledger)

    def test_fresh_shard_and_lineage(self):
        c = next(v for v in self.rows if v['trial']==3 and v['image_index']==2)
        receipt = dict(c,**self.item)
        receipt.update(origin='fresh',shard=2,plan_sha256='80')
        self.assertEqual(case_check(c,'80',self.src,receipt,self.array,{}),self.result)
        for k,v in [('origin','stage79'),('previous_receipt_sha256','prior'),('shard',0)]:
            with self.subTest(field=k),self.assertRaises(ValueError):
                case_check(c,'80',self.src,dict(receipt,**{k:v}),self.array,{})

    def test_image_weights(self):
        results = {c['key']:self.result for c in self.rows}
        report = per_image_counts(self.rows,results)
        self.assertEqual(set(report),{'6.0','8.0'})
        for group in report.values():
            self.assertEqual(len(group),10)
            self.assertTrue(all(r['cases']==15 and r['tokens']==3840 and
                                r['source_receptions']==5 for r in group))


if __name__=='__main__':
    unittest.main()
