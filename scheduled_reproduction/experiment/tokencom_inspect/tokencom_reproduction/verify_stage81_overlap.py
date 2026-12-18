"""Supplemental sensitivity: exclude the exact trial repeated by the new three-seed subset."""
import hashlib,json
from itertools import product
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE if (HERE/'stage81_factorial_rows.json').is_file() else HERE.parent.parent.parent/'evidence'
def pin(name,h):
    data=(ROOT/name).read_bytes()
    if hashlib.sha256(data).hexdigest()!=h:raise ValueError(name)
    return json.loads(data)

arch=pin('stage81_factorial_rows.json','35ccba1c3d508aa7ac0778beb957538189ff5f988e60836357f0cc20edc7b9f3')
new=pin('stage81_trial1_public_rows.json','12543b0fe8550341a57569c2d65d0a9ce08e4d026b3d0654e994bb59a0c5e56c')
prior=pin('stage80_public_rows.json','d54b089f86857eb9259b6b093e11fcac697f2480e2036fe1cdc0823be6656f7f')
stored={(x['snr_db'],x['image_index'],x['trial']):x for x in arch['rows']}
triples={(r['snr_db'],r['image_index'],r['seed']):r for r in new['rows']}
paired={r['key']:r for r in prior['rows']}
assert len(triples)==60 and len(stored)==300
draws=np.random.default_rng(7906).integers(0,10,size=(20000,10))
def summary(delta):
    assert delta.shape==(10,)
    return dict(mean=float(delta.mean()),positive_images=int(np.sum(delta>0)),
                pointwise95=np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist())
effects={}
report=dict(seed=arch['seed'],excluded_trial=1,other_trials=[0,2,3,4],only_archived=True,
            other_receptions_at_6_and_8=80,independent_images_added=0,
            metric='Supplied minus absent CLIP. Each trial first averages within image, then uses 10 paired images. The two panels share the same development images. This sensitivity calculation is post hoc.',by_snr={})
for s in (6,8):
    def delta(i,t):
        paths=stored[s,i,t]['paths']
        return paths['receiver_crc_with_cmi']['clip_clipped']-paths['receiver_crc_without_cmi']['clip_clipped']
    table=np.array([[delta(i,t) for t in range(5)] for i in range(10)])
    score=np.zeros((10,3))
    for i,j in product(range(10),range(3)):
        z=new['seeds'][j]
        m=triples[s,i,z]
        assert m['trial']==1 and paired[m['key']]['direct']==m['direct']
        score[i,j]=paired[m['key']]['generated']['clip_clipped']-m['generated']['clip_clipped']
    assert np.allclose(score[:,0],table[:,1],rtol=0,atol=2e-5)
    other=effects[s]=table[:,[0,2,3,4]].mean(axis=1)
    report['by_snr'][str(s)]=dict(single_seed_by_trial=table.mean(axis=0).tolist(),
                   archived_other_four=summary(other),three_seeds_one_trial=summary(score.mean(axis=1)),
                   single_seed_trial1=summary(table[:,1]),trial1_minus_others_same_seed=summary(table[:,1]-other))
report['effect_8_minus_6_other_four']=summary(effects[8]-effects[6])
observed=json.loads((ROOT/'stage81_overlap.json').read_text(encoding='utf-8-sig'))
def compare(expected,recorded):
    if isinstance(expected,dict):
        assert expected.keys()==recorded.keys()
        for k in expected:compare(expected[k],recorded[k])
    elif isinstance(expected,list):
        assert len(expected)==len(recorded)
        for a,b in zip(expected,recorded):compare(a,b)
    elif isinstance(expected,float):
        assert abs(expected-recorded)<1e-12
    else:assert expected==recorded
compare(report,observed)
print('Verified disjoint trial sensitivity on 80 stored receptions and the 20 shared anchors')
for s,b in report['by_snr'].items():print(s,'dB',b['archived_other_four'])
