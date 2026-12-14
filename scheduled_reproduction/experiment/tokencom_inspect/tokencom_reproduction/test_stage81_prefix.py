"""Regression tests for paired aggregation and block boundaries."""
import unittest
from pathlib import Path
import numpy as np
from verify_stage81_prefix import (join, supplements, PLAN, PUBLIC, TRIAL1_SHA, load, SEEDS, DEFAULT,
                                    verify_block, validate, SCORE_LOCK, digest)

class CandidateCoverageTests(unittest.TestCase):
    @staticmethod
    def calc(*args):
        from verify_stage81_prefix import token_coverage
        return token_coverage(*args)

    def test_six_wrong_on_previously_intact(self):
        d=self.calc(0,3,[3,2,2],[3,3,2])
        self.assertEqual(d["generated_oracle_errors"],1)
        self.assertEqual(d["intact_lost_by_all"],1)
        self.assertEqual(d["masked_intact"],2)
        self.assertEqual(d["absent_damage"],4)
        self.assertEqual(d["supplied_damage"],5)

    def test_one_of_six_is_correct(self):
        d=self.calc(1,1,[1,1,1],[1,0,1])
        self.assertEqual(d["generated_oracle_errors"],0)
        self.assertEqual(d["supplied_repairs"],1)
        self.assertEqual(d["before"],1)

    def test_unmasked_error_is_unavoidable(self):
        d=self.calc(5,1,[4,4,4],[5,5,5])
        self.assertEqual(d["original_still_wrong_in_all"],1)
        self.assertEqual(d["generated_oracle_errors"],1)
        self.assertEqual(d["masked_errors"],1)

    def test_other_arm_cannot_edit_unmasked(self):
        with self.assertRaisesRegex(ValueError,"outside mask"):
            self.calc(1,1,[1,0,1],[2,0,0])

    def test_invalid_maps(self):
        for v in (-1,1<<256,True):
            with self.assertRaisesRegex(ValueError,"256-bit"):
                self.calc(v,0,[0]*3,[0]*3)

    def test_incomplete_arms(self):
        with self.assertRaisesRegex(ValueError,"three seeds"):
            self.calc(1,1,[0]*2,[0]*4)


class VoteTests(unittest.TestCase):
    @staticmethod
    def vote(*args):
        from verify_stage81_prefix import vote_counts
        return vote_counts(*args)

    def test_last_pair_agrees(self):
        v=self.vote(1,1,[1,0,0],[1,1,0])
        self.assertEqual(v["majority"]["repaired"],1)
        self.assertEqual(v["unanimous"]["after"],1)

    def test_first_and_last_agree(self):
        v=self.vote(1,0,[1,0,1],[1,0,1])
        self.assertEqual(v["majority"]["spoiled"],1)
        self.assertEqual(v["unanimous"]["accepted"],0)

    def test_first_two_agree(self):
        v=self.vote(1,1,[0,0,1],[0,1,1])
        self.assertEqual(v["majority"]["after"],0)

    def test_all_distinct_preserve_received(self):
        v=self.vote(1,2,[3,3,2],[1,1,1])
        self.assertTrue(all(row["after"]==1 and row["accepted"]==0 for row in v.values()))

    def test_unanimity_includes_unchanged_ids(self):
        v=self.vote(7,9,[10,10,10],[0,0,0])
        self.assertEqual(v["majority"],v["unanimous"])
        self.assertEqual(v["unanimous"],dict(masked=3,before=2,accepted=3,repaired=1,spoiled=1,after=2))

    def test_agreement_transitive(self):
        with self.assertRaisesRegex(ValueError,"inconsistent equality"):
            self.vote(1,1,[1,1,1],[0,1,0])

    def test_conflicting_correctness(self):
        with self.assertRaisesRegex(ValueError,"impossible agreement"):
            self.vote(1,0,[1,0,1],[0,0,1])

    def test_matches_all_single_position_inputs(self):
        from itertools import product
        for rx, a, b, c in product(range(4), repeat=4):
            symbols=[a,b,c]
            v=self.vote(1,int(rx!=0),[int(x!=0) for x in symbols],[int(a!=b),int(a!=c),int(b!=c)])
            for threshold, name in ((2,"majority"),(3,"unanimous")):
                accepted=[x for x in symbols if symbols.count(x)>=threshold]
                after=accepted[0] if accepted else rx
                self.assertEqual(v[name]["accepted"],int(bool(accepted)))
                self.assertEqual(v[name]["after"],int(after!=0))


class TrialTests(unittest.TestCase):
    def setUp(self):
        self.draws=np.random.default_rng(48).integers(0,10,size=(200,10))

    @staticmethod
    def mock(t):
        return dict(stage=81,trials=[t],seeds=SEEDS,rows=[{}]*60,signals={f'{t}_{i}':{} for i in range(20)})

    def test_missing_middle_trial(self):
        with self.assertRaisesRegex(ValueError,'reordered'):
            join([self.mock(0),self.mock(2)])

    def test_duplicate_reception(self):
        a,b=self.mock(0),self.mock(1)
        b['signals']=a['signals']
        with self.assertRaisesRegex(ValueError,'overlapping'):
            join([a,b])

    def test_incomplete(self):
        a,b=self.mock(0),self.mock(1)
        a['rows'].pop()
        with self.assertRaisesRegex(ValueError,'coverage'):
            join([a,b])

    def test_trial_direction_and_interaction(self):
        effect=np.zeros((10,2,3,4))
        effect[:,0,:,3]=3
        effect[:,1,:,3]=-1
        r=supplements(effect,self.draws)
        self.assertEqual(r['trial0_minus_trial1']['clip_clipped']['mean'],4.)
        self.assertEqual(r['positive_every_trial']['clip_clipped'],0)
        self.assertEqual(r['rms_across_trial_means']['clip_clipped'],2.)
        self.assertEqual(r['rms_across_seeds']['clip_clipped'],0.)

    def test_metric_direction(self):
        r=supplements(np.ones((10,2,3,4)),self.draws)
        self.assertEqual(list(r['improved_at_every_trial_seed'].values()),[0,10,0,10])
        self.assertEqual(list(r['negative_every_trial'].values()),[10,0,10,0])

    def test_balanced_seed_offsets(self):
        a=np.zeros((10,2,3,4))
        a[:,:,0,1]=1.
        a[:,:,2,1]=-1.
        r=supplements(a,self.draws)
        self.assertAlmostEqual(r['rms_across_seeds']['psnr_raw'],(2/3)**.5)
        self.assertEqual(r['rms_across_trial_means']['psnr_raw'],0.)

    def test_image_omission(self):
        a=np.zeros((10,2,3,4))
        a[0]=9.
        r=supplements(a,self.draws)
        self.assertEqual(r['leave_one_image_low']['psnr_raw'],0.)
        self.assertEqual(r['leave_one_image_high']['psnr_raw'],1.)

    def test_dimension_and_nan(self):
        for a in [np.zeros((10,2,1,4)),np.zeros((60,1,1,4)),np.full((10,2,3,4),np.nan)]:
            with self.assertRaises(ValueError):
                supplements(a,self.draws)

    def test_prior_release_and_mismatch(self):
        folder=Path(__file__).resolve().parent/'runs'
        if not (folder/'stage81_trial1_public_rows.json').exists():folder=DEFAULT
        p=load(folder/'stage81_plan.json',PLAN)
        b=load(folder/'stage81_trial1_public_rows.json',TRIAL1_SHA)
        assert digest(folder/'stage81_score_lock.json')==SCORE_LOCK
        a=load(folder/'stage81_trial1_token_audit.json')
        q=load(folder/'stage81_trial1_score_summary.json')
        parent=validate(load(folder/'stage80_public_rows.json',PUBLIC),80)
        self.assertEqual(len(verify_block(1,b,a,q,p['cases'],parent)),60)
        a['class_pairs_without_to_with']['6.0']['changed_ids']+=1
        with self.assertRaisesRegex(ValueError,'changed_ids'):
            verify_block(1,b,a,q,p['cases'],parent)


if __name__=='__main__':unittest.main()
