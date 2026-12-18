"""Asset-free control and packet tests."""
import unittest
import numpy as np

from score_stage84 import vote, bitmap
from verify_stage84_controls import bits, draws, paired, NAMES, score, PINS, record_hash
from reference_stage84_phy import crc11, encode, decode, points, demap


class Radio(unittest.TestCase):
    def test_known_crc_polynomial(self):
        x=np.eye(40,dtype=np.uint8)[-1:]
        checkbits=crc11(x)
        self.assertEqual(checkbits.tolist(),[[1,1,0,0,0,1,0,0,0,0,1]])

    def test_zero_message(self):
        self.assertFalse(crc11(np.zeros((2,40),np.uint8)).any())

    def test_exact_noiseless_decode(self):
        y=np.random.default_rng(8).integers(0,2,(64,51),dtype=np.uint8)
        wire=np.pad(encode(y),((0,0),(0,2))).reshape(64,26,4)
        llrs=demap(points(wire),np.float32(.25))
        np.testing.assert_array_equal(decode(llrs[:,:102]),y)

    def test_energy(self):
        x=((np.arange(16)[:,None]>>np.arange(3,-1,-1))&1)
        y=points(x)
        self.assertEqual(len(set(y)),16)
        self.assertAlmostEqual(float((abs(y)**2).mean()),1.,places=6)

    def test_invalid_crc_data(self):
        with self.assertRaises(ValueError):
            crc11(np.full((64,40),2))


class Vote(unittest.TestCase):
    def setUp(self):
        self.rx=np.arange(256,dtype=np.int32)
        self.mask=self.rx<4
        self.inputs=[self.rx.copy() for _ in range(3)]

    def test_conditional_unanimity(self):
        for j,x in enumerate(self.inputs):
            x[0]=19
            x[1]=8 if j else 7
            x[2]=j
        y,m=vote(self.rx,self.mask,self.inputs)
        self.assertEqual(y[:5].tolist(),[19,1,2,3,4])
        self.assertEqual(m[:5].tolist(),[True,False,False,True,False])

    def test_empty_mask(self):
        y,m=vote(self.rx,self.mask&False,self.inputs)
        np.testing.assert_array_equal(y,self.rx)
        self.assertFalse(m.any())

    def test_wrong_count(self):
        with self.assertRaises(ValueError):
            vote(self.rx,self.mask,self.inputs[:2])

    def test_unmasked_edit(self):
        self.inputs[0][32]=9
        with self.assertRaises(ValueError):
            vote(self.rx,self.mask,self.inputs)

    def test_bad_id(self):
        self.inputs[2][0]=1024
        with self.assertRaises(ValueError):
            vote(self.rx,self.mask,self.inputs)

    def test_layout(self):
        self.assertEqual(bitmap(self.mask),"f"+"0"*63)
        np.testing.assert_array_equal(bits(bitmap(self.mask)),self.mask)

    def test_bitmap_length(self):
        with self.assertRaises(ValueError):
            bits("0"*63)


class Statistics(unittest.TestCase):
    def test_strata(self):
        sample=draws()
        self.assertEqual(sample.shape,(20000,40))
        self.assertTrue((sample%10==np.arange(40)%10).all())
        self.assertEqual((sample.min(),sample.max()),(0,39))
        np.testing.assert_array_equal(sample,draws())

    def test_equal_class_weight(self):
        delta=np.zeros((40,4))
        delta[0::10]=10
        out=paired(delta,draws()[:20])
        for k in NAMES:
            self.assertEqual(out[k]["mean"],1.)
            self.assertEqual(out[k]["ci95"],[1.,1.])
            self.assertEqual(out[k]["leave_one_class_out"],[0.,10/9])

    def test_seed_replicates_not_images(self):
        with self.assertRaises(ValueError):
            paired(np.zeros((120,4)),draws()[:1])

    def test_direction(self):
        out=paired(np.ones((40,4)),draws()[:1])
        self.assertEqual([out[k]["improved_images"] for k in NAMES],[0,40,0,40])

    def test_receipt_and_cache_hash(self):
        r=dict(lock_sha256=PINS["score_lock"],image_index=11,source_sha256="a"*64,
               ids_sha256="b"*64,psnr_raw=20.,lpips_normalized=.1,clip_clipped=.9,pixel_sha256="e"*64)
        r["cache_sha256"]=record_hash(r)
        row=dict(key="trial",role="direct",parents=[],errors=2,score=r)
        def run(pin):
            return score(row,pin,"trial","direct",[],dict(image_index=11,image_sha256="a"*64),"b"*64,2)
        old=record_hash(row)
        self.assertEqual(run(old)[0],2/256)
        r["clip_clipped"]=.91
        for pin in (old,record_hash(row)):
            with self.assertRaises(ValueError):
                run(pin)


if __name__=="__main__":
    unittest.main()
