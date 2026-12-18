"""Fast synthetic tests, without saved images, token weights or generation code."""
from io import BytesIO
from itertools import product
import unittest

import numpy as np

from audit_stage79_inputs import (ARM, SNR, SEEDS, aggregate, compare, decode,
                                  digest, panel, recount, summarize, tokens, verify_case)


def synthetic(stage=79):
    trials = [1] if stage==79 else list(range(5))
    rows = []
    for (s,j),i,t,k in product(SNR.items(),range(10),trials,SEEDS):
        stem = f'snr{j}_image{i:02d}_trial{t}'
        rows.append(dict(key=f'{stem}_seed{k}',stem=stem,snr_db=s,image_index=i,trial=t,seed=k))
    return dict(stage=stage,path=ARM,class_mode=1,seeds=list(SEEDS),snr_db=list(SNR),images=10,
                trials=trials,expected_cases=len(rows),shards=2 if stage==79 else 3,cases=rows)


def archive(ids):
    buffer = BytesIO()
    np.savez_compressed(buffer,ids=ids)
    return buffer.getvalue()


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.tx = [0]*256
        self.rx = [8,0,1,9]+[0]*252
        self.mask = [True]*3+[False]*253
        self.final = [0,8,2,9]+[0]*252
        self.src = dict(tx=self.tx,rx=self.rx,mask=self.mask,reference=self.final)

    def test_repair_spoil_and_unmasked_error(self):
        r = recount(self.tx,self.rx,self.mask,self.final)
        self.assertEqual([r[k] for k in ('masked','before','after','repaired','spoiled','masked_correct',
                                          'unmasked_errors','changed_ids')],[3,3,3,1,1,1,1,3])
        self.assertEqual(r['ter_af'],1/256)
        self.assertEqual(r['residual_ter'],3/256)

    def test_no_mask(self):
        row = recount(self.tx,self.rx,[False]*256,self.rx)
        self.assertEqual(row['ter_af'],0)
        self.assertEqual(row['unmasked_errors'],3)
        self.assertIsNone(aggregate([row]*10)['masked_accuracy'])

    def test_wrong_to_wrong_still_changes_id(self):
        r = compare([(self.src,self.rx,self.final)])
        self.assertEqual((r['changed_ids'],r['changed_correctness'],r['newly_correct'],
                          r['newly_wrong'],r['both_wrong_different']),(3,2,1,1,1))

    def test_unmasked_edit_rejected_even_if_wrong_both_times(self):
        self.final[3] = 12
        with self.assertRaises(ValueError):
            recount(self.tx,self.rx,self.mask,self.final)
        with self.assertRaises(ValueError):
            compare([(self.src,self.rx,self.final)])

    def test_strict_token_ids(self):
        for ids in (np.zeros(256),np.zeros(255,dtype=int),np.full(256,-1),np.full(256,1024)):
            with self.assertRaises(ValueError):
                tokens(ids)
        with self.assertRaises(ValueError):
            decode('{"key":"a","key":"b"}')

    def test_receipt_and_bytes(self):
        c = synthetic()['cases'][0]
        ids = np.array(self.final,dtype='<i4')
        raw = archive(ids)
        receipt = dict(c,plan_sha256='abc',array_sha256=digest(raw),ids_sha256=digest(ids.tobytes()),
                       shard=0,steps=22,changed_vs_historical=0,
                       **recount(self.tx,self.rx,self.mask,self.final))
        self.assertEqual(verify_case(c,'abc',self.src,receipt,raw)[0],tuple(self.final))
        for field in ('plan_sha256','array_sha256','ids_sha256','seed','before','after','changed_vs_historical',
                      'shard','masked','spoiled','repaired','masked_correct','unmasked_errors','ter_af'):
            with self.subTest(field=field),self.assertRaises(ValueError):
                verify_case(c,'abc',self.src,dict(receipt,**{field:999}),raw)
        for dtype in ('>i4','<i8'):
            alternate = ids.astype(dtype)
            raw = archive(alternate)
            tampered = dict(receipt,array_sha256=digest(raw),ids_sha256=digest(alternate.tobytes()))
            with self.assertRaises(ValueError):
                verify_case(c,'abc',self.src,tampered,raw)

    def test_incomplete_or_wrong_trial(self):
        for stage in (79,80):
            for change in ('missing','duplicate','trial','stem','key'):
                p = synthetic(stage)
                r = p['cases']
                if change=='missing':
                    r.pop()
                elif change=='duplicate':
                    r[-1] = r[0]
                else:
                    r[0][change] = -1
                with self.subTest(stage=stage,change=change),self.assertRaises(ValueError):
                    panel(p,stage)

    def test_complete_panels_and_replay(self):
        for stage in (79,80):
            design = synthetic(stage)
            cases = panel(design,stage)
            src = {c['stem']:self.src for c in cases}
            out = {}
            for c in cases:
                y = self.final if c['seed']==SEEDS[0] else self.rx
                out[c['key']] = (y,recount(self.tx,self.rx,self.mask,y))
            groups,pairs,history = summarize(cases,src,out,design['trials'])
            n = 10*len(design['trials'])
            self.assertEqual(history['exact_frames'],2*n)
            for s in SNR:
                self.assertEqual(groups[str(s)][str(SEEDS[0])]['tokens'],n*256)
                self.assertEqual([v['changed_ids'] for v in pairs[str(s)].values()],[3*n,3*n,0])
            out[cases[0]['key']] = (self.rx,recount(self.tx,self.rx,self.mask,self.rx))
            _,_,history = summarize(cases,src,out,design['trials'])
            self.assertEqual(history['changed_ids'],3)


if __name__=='__main__':
    unittest.main()
