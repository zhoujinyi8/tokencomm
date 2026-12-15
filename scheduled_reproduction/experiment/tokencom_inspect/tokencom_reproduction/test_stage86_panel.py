"""Tests for local evidence extraction and cross-trial accounting without a model."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import export_stage86 as export
import verify_stage86_panel as panel


class PanelTests(unittest.TestCase):
    def setUp(self):
        self.grid = np.zeros((40,10,4))
        self.grid[:,1,0] = 5/256
        self.grid[:,2:,0] = 4/256
        self.changes = [[dict(before=5,after=4,masked=8,masked_correct=5,
                             repaired=2,spoiled=1,selected=8,changed=4,
                             unmasked_errors=1) for _ in range(8)] for _ in range(40)]

    def test_denominators(self):
        counts = panel.tally(self.grid,self.changes)
        self.assertEqual(counts["no_class"]["outputs"],120)
        self.assertEqual(counts["supplied"]["spoiled"],120)
        self.assertEqual(counts["vote_supplied"]["positions"],10240)
        self.assertEqual(counts["vote_supplied"]["net_corrected"],40)
        self.assertEqual(counts["vote_no_class"]["wrong_to_different_wrong"],40)

    def test_reject_impossible_edits(self):
        for field,value in (("repaired",4),("changed",9),("selected",2),("after",3),("before",7)):
            with self.subTest(field=field),patch.dict(self.changes[12][3],{field:value}):
                with self.assertRaises(ValueError):
                    panel.tally(self.grid,self.changes)

    def test_paired_vote(self):
        rng = np.random.default_rng(24)
        x = rng.integers(0,1024,256,dtype="<i4")
        mask = np.arange(256)%3==0
        p = [(x+j)%1024 for j in (1,1,1,3,3,4)]
        a,b = export.votes(x,mask,p)
        np.testing.assert_array_equal(a,np.where(mask,p[0],x))
        np.testing.assert_array_equal(b,x)
        np.testing.assert_array_equal(x[~mask],a[~mask])

    def test_reject_two_proposals(self):
        with self.assertRaises(ValueError):
            export.votes(np.zeros(256),np.zeros(256,dtype=bool),[np.ones(256)]*2)

    def test_identity_conflict(self):
        cache = {}
        item = dict(source_sha256="a",ids_sha256="b",score={k:1.0 for k in (*panel.stats.NAMES,"pixel_sha256")})
        panel.check_cache(cache,[item,item])
        item["score"]["lpips_normalized"] = .2
        with self.assertRaises(ValueError):
            panel.check_cache(cache,[item])

    def test_existing_bytes(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"r.json"
            for fn in (lambda a,b:export.save(a,b),lambda a,b:panel.publish({a:b},True)):
                fn(p,b"v1")
                fn(p,b"v1")
                with self.assertRaises(ValueError):
                    fn(p,b"v2")
                self.assertEqual(p.read_bytes(),b"v1")

    def test_read_only(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"r.json"
            with self.assertRaises(ValueError):
                panel.publish({p:b"value"},False)
            self.assertFalse(p.exists())

    def test_invalid_trial(self):
        for t in (True,0,5,-1):
            with self.assertRaises(ValueError):
                panel.collect(None,t)
            with self.assertRaises(ValueError):
                export.extract(None,t)

    def test_offline_data(self):
        import json
        from explore_stage86 import build
        grid = {t:{s:self.grid+t+s/100 for s in (6,8)} for t in range(2)}
        data = dict(images=40,seeds=[1,2,3],trials=[1],per_trial_counts={},
                    additional=dict(by_snr={s:dict(effects=dict(class_effect=dict(clip_clipped={})))
                                             for s in ("6","8")}))
        raw = build(data,grid)
        self.assertNotIn(b"@@JSON@@",raw)
        self.assertNotIn(b"http",raw.replace(b"http-equiv",b""))
        values = json.loads(raw.split(b'id="payload">')[1].split(b'</script>')[0])
        self.assertEqual(values["n"],1)
        for t in range(2):
            for s in (6,8):
                np.testing.assert_array_equal(values["grids"][str(t)][str(s)],grid[t][s])
        with self.assertRaises(ValueError):
            build(data,{1:grid[1]})

    def test_offline_data_rejects_markup(self):
        from explore_stage86 import build
        grid = {t:{s:self.grid for s in (6,8)} for t in range(2)}
        data = dict(images=40,seeds=[1,2,3],trials=[1],per_trial_counts={"bad":"</script>"},
                    additional=dict(by_snr={s:dict(effects=dict(class_effect=dict(clip_clipped={})))
                                             for s in ("6","8")}))
        with self.assertRaises(ValueError):
            build(data,grid)

    def test_artifacts_bound(self):
        with TemporaryDirectory() as tmp, patch.object(panel,"collect",return_value=({},{})):
            sample = {"TokCom_stage86_t1_"+k:b"v" for k in ("pairs.csv","results.md","results.svg")}
            reports = SimpleNamespace(artifacts=lambda *_:sample)
            with patch.dict("sys.modules",{"report_stage86":reports}), patch("builtins.print"):
                panel.verify(tmp,1,True)
                panel.verify(tmp,1)
                sample["TokCom_stage86_t1_pairs.csv"] = b"changed"
                with self.assertRaises(ValueError):
                    panel.verify(tmp,1)
