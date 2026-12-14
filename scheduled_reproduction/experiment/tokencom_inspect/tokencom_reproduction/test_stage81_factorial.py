"""Protocol tests independent of weights and raw images."""
from copy import deepcopy
import unittest
import verify_stage81_factorial as f


def flags(n):
    return format(n,'064x')


def frame():
    d=dict(mask_crc=flags(15),mask_oracle=flags(15),
           paths={a:dict(after_bits=flags(1),psnr_raw=17.,lpips_normalized=.2,clip_clipped=.75)
                  for a in f.METHODS},diffs={n:flags(0) for n in f.CONTRASTS})
    return d


class PacketPanel(unittest.TestCase):
    def test_known_packet(self):
        a,b=f.validate_frame(frame())
        self.assertEqual(a['original_errors'],1)
        self.assertEqual(a['equal_mask'],1)
        self.assertEqual(sum(r['id_changes'] for r in b.values()),0)

    def test_supplied_class_fixes_and_spoils(self):
        d=frame()
        for name in [f.C1,f.O1]:
            d['paths'][name]['after_bits']=flags(2)
        for name in ['crc_cmi','oracle_cmi']:
            d['diffs'][name]=flags(3)
        _,b=f.validate_frame(d)
        self.assertEqual((b['crc_cmi']['fixed'],b['crc_cmi']['spoiled']),(1,1))

    def test_crc_miss(self):
        d=frame()
        d['mask_crc']=flags(0)
        a,_=f.validate_frame(d)
        self.assertEqual(a['crc_missed_errors'],1)

    def test_unmasked_edit(self):
        d=frame()
        d['paths'][f.C1]['after_bits']=flags(17)
        with self.assertRaisesRegex(ValueError,'unmasked'):f.validate_frame(d)

    def test_invalid_reception(self):
        for bad in (0,1,255):
            d=frame()
            d['mask_oracle']=flags(bad)
            with self.assertRaises(ValueError):f.validate_frame(d)

    def test_mask_identity(self):
        d=frame()
        d['diffs']['mask_with']=flags(1)
        with self.assertRaisesRegex(ValueError,'equal masks'):f.validate_frame(d)

    def test_transitive_change(self):
        d=frame()
        d['mask_crc']=flags(255)
        d['diffs']['crc_cmi']=flags(1)
        with self.assertRaisesRegex(ValueError,'four-way'):f.validate_frame(d)

    def test_score_domain(self):
        for name,x in [('lpips_normalized',-.1),('clip_clipped',1.1),('psnr_raw',float('nan'))]:
            d=frame()
            d['paths'][f.O1][name]=x
            with self.assertRaisesRegex(ValueError,'scores'):f.validate_frame(d)

    def test_unknown_arm(self):
        d=frame()
        d['paths']['spurious']=deepcopy(d['paths'][f.C1])
        with self.assertRaisesRegex(ValueError,'arms'):f.validate_frame(d)
