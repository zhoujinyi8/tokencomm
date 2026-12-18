"""Read back both complete sets of decoded pixels and compare all unique byte inputs."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from replay_stage78_independent import CACHE, FIRST, PLAN, RUN, identity, check, sha, original


def audit():
    meta=identity()
    details=RUN/'stage72_policy_details.json'
    check(sha(details)==meta['details_sha256'],'first pass details')
    baseline=original.load(details)['receipt_sha256']
    check(len(baseline)==meta['inputs']==596,'sample count')
    common=original.authorized()
    worker_ids=[]
    for folder in [FIRST,CACHE]:
        check({p.stem for p in folder.glob('*.json')}==set(baseline),'unexpected file set')
        ids=[original.load(folder/f'worker{i}.ready')['pid'] for i in range(meta['workers'])]
        worker_ids.append(ids)
    check(len({pid for group in worker_ids for pid in group})==2*meta['workers'],'workers must differ')
    outcomes=[Counter(),Counter()]
    same=Counter()
    changed=[]
    rows={}
    for i,k in enumerate(sorted(baseline)):
        pair=[]
        for j,folder in enumerate([FIRST,CACHE]):
            path=folder/(k+'.json')
            if j==0:
                check(sha(path)==baseline[k],k)
            else:
                rows[k]=sha(path)
            r=original.load(path)
            start=original.load(folder/(k+'.started'))
            shard=i%meta['workers']
            check(all(r[f]==v for f,v in start.items()) and r['shard']==shard and
                  r['pid']==worker_ids[j][shard] and r['model_state_unchanged'] and
                  r['plan_sha256']==meta['base_plan_sha256'] and r['received_sha256']==k and
                  0<=r['elapsed_seconds']<common['decode_timeout_seconds'] and
                  all(r[f]==common[f] for f in ('checkpoint_sha256','backend_sha256')),k)
            pixels=path.with_suffix('.npz')
            if r['outcome']=='decoded_finite':
                check(sha(pixels)==r['array_sha256'],k)
                with np.load(pixels,allow_pickle=False) as f:
                    x=f['pixels']
                    check(x.shape==(1,3,256,256) and x.dtype==np.dtype('<f4') and np.isfinite(x).all()
                          and x.min()>=0 and x.max()<=1 and hashlib.sha256(x.tobytes()).hexdigest()==r['pixel_sha256'],k)
            else:
                check(not pixels.exists() and 'pixel_sha256' not in r and 'array_sha256' not in r,k)
            pair.append(r)
            outcomes[j][r['outcome']]+=1
        a,b=pair
        diffs=[f for f in ('outcome','error','pixel_sha256') if a.get(f)!=b.get(f)]
        if diffs:
            changed.append(dict(received_sha256=k,differences=diffs))
        else:
            same['finite_pixels_exact' if a['outcome']=='decoded_finite' else 'same_erasure_and_error']+=1
    coord=original.load(RUN/'stage77_coordinates.json')
    bad={r['received_sha256'] for r in changed}
    affected=0
    for row in coord['rows']:
        for entry in row[4:]:
            affected+=int(coord['input_sha256'][entry[0]] in bad)
    out=dict(stage=78,plan_sha256=sha(PLAN),audit_code_sha256=sha(Path(__file__)),
             first_details_sha256=sha(details),all_worker_pids_distinct=True,
             independent_processes=2*meta['workers'],distinct_inputs=596,policy_coordinates=900,
             repeated_receipt_map_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),
             outcome_counts=[dict(v) for v in outcomes],matches=dict(same),discrepancies=changed,
             affected_policy_coordinates=affected,replay_exact=not changed,
             scope='Pairwise outcome, error message and raw float pixel equality on the same 596 byte streams. No new channel or independent images. No intrinsic correctness or general stability claim.')
    original.save(RUN/'stage78_receipt_map.json',rows)
    original.save(RUN/'stage78_replay_audit.json',out)
    print(out['matches'],len(changed),affected)


if __name__=='__main__':
    audit()
