"""Consistency tests for the matched class experiment."""
import unittest
import numpy as np
import verify_stage81_cmi as c


def hex256(n):
    return format(n,'064x')


def row():
    return dict(key='fixture',image_index=0,trial=1,seed=c.SEEDS[0],snr_db=6,
                direct={},before=1,masked=4,unmasked_errors=0,dummy_label=0,steps=2,
                dropped_steps=2,probe_999_exact=True,after=1,after_bits=hex256(1),changed_vs_cmi_bits=hex256(0))


class ClassTests(unittest.TestCase):
    def setUp(self):
        self.no,self.yes=row(),row()
        self.mask=dict(mask=hex256(15))

    def result(self):
        return c.transition(self.no,self.yes,self.mask)

    def test_both_arms_get_same_id(self):
        self.assertEqual(self.result()['changed'],0)

    def test_change_that_does_not_fix_error(self):
        self.no['changed_vs_cmi_bits']=hex256(1)
        self.assertEqual(self.result()['changed_both_wrong'],1)

    def test_different_correctness(self):
        self.no['changed_vs_cmi_bits']=hex256(3)
        self.yes['after_bits']=hex256(2)
        self.assertEqual(self.result(),dict(fixed=1,spoiled=1,changed_both_wrong=0,changed=2,masked=4))

    def test_mask_boundary(self):
        for v in (self.no,self.yes):v['after_bits']=hex256(16)
        self.no['changed_vs_cmi_bits']=hex256(16)
        with self.assertRaisesRegex(ValueError,'invalid class'):self.result()

    def test_cannot_change_two_correct_ids(self):
        self.no['changed_vs_cmi_bits']=hex256(2)
        with self.assertRaisesRegex(ValueError,'invalid class'):self.result()

    def test_class_drop(self):
        self.no['dropped_steps']=1
        with self.assertRaisesRegex(ValueError,'dropout'):self.result()

    def test_probe_required(self):
        self.no['probe_999_exact']=None
        with self.assertRaisesRegex(ValueError,'placeholder'):self.result()

    def test_direct_reference(self):
        self.yes['direct']={'psnr_raw':27}
        with self.assertRaisesRegex(ValueError,'matched direct'):self.result()

    def test_seeds_not_independent_images(self):
        arr=np.zeros((10,5,3,4))
        arr[0,:,:,1]=10.
        draws=np.array([[0]*10,[1]*10,list(range(10))])
        m=c.paired_estimates(arr,draws)['psnr_raw']
        self.assertAlmostEqual(m['mean'],1.)
        self.assertEqual(m['better_images'],1)
        np.testing.assert_allclose(m['ci95'],[.05,9.55])

    def test_invalid_cycle(self):
        no={z:row() for z in c.SEEDS}
        no[c.SEEDS[1]]['changed_vs_cmi_bits']=hex256(1)
        flags=dict(changed={f'{x}_vs_{y}':hex256(0) for x in c.SEEDS for y in c.SEEDS if x<y})
        with self.assertRaisesRegex(ValueError,'cycle'):c.verify_cycle(no,no,flags,flags)
