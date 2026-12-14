"""Post hoc paired uncertainty on the frozen 8 dB sample; no gate selection."""
from pathlib import Path
import json
import hashlib
import numpy as np

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'runs'
METHODS = ['direct','oracle','crc','soft_gate_0.05','soft_gate_0.1','soft_gate_0.25']
ENDPOINTS = ['correct_tokens','psnr_raw','lpips_normalized','clip_clipped']
FROZEN = {
    'protocol':'e71782b05620880888cdf898cfeab3ceb2cca6878f88dc76f4afe9327c698cc1',
    'summary':'c1590aef6aec5e4257a46ed79174dc8ce0f11b21d2bf7ee314a0804053d96979',
    'ledger':'1e644ae5cb51c27267b946c31dc453d2be916d0c6dd37c2b4fbac616f0bf3d11',
    'manifest':'dfea5458cd0b98ca0eb88c68bccbada742f5449bbe646d2c50e3dbf103d1a54a',
    'lock':'9cbde3826b7f4516919a1f8851f1a87d2bda3094dca8d49fdbf82424e02847fd'
}


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=expected:
        raise ValueError(path)
    return data


def observations():
    manifest = checked(ROOT/'data/imagenette_stage44_holdout/test.jsonl',FROZEN['manifest'])
    images = [json.loads(x) for x in manifest.splitlines()]
    check = json.loads(checked(RUN/'stage47_metric_file_audit.json',FROZEN['ledger']))
    summary = json.loads(checked(RUN/'stage47_complete_holdout_summary.json',FROZEN['summary']))
    protocol = json.loads(checked(RUN/'stage44_frozen_protocol.json',FROZEN['protocol']))
    checked(RUN/'stage47_metrics_lock.json',FROZEN['lock'])
    if protocol['snr_db']!=[8.] or len(images)!=100 or not check['all_checks_passed'] or len(check['cases'])!=500:
        raise ValueError('Incomplete study')
    obs = np.full((100,5,6,4),np.nan)
    for receipt in check['cases']:
        i,t = receipt['image_index'],receipt['trial']
        stem = f'image{i:03d}_trial{t}'
        path = RUN/'stage47_holdout_metrics'/(stem+'.json')
        item = json.loads(checked(path,receipt['sha256']))
        if (i,t)!=(item['image_index'],item['trial']) or item['source_sha256']!=images[i]['sha256']:
            raise ValueError(path)
        checked(RUN/'stage46_holdout_recovery'/(stem+'.npz'),item['source_recovery_sha256'])
        if item['metrics_lock_sha256']!=FROZEN['lock'] or [v['path'] for v in item['rows']]!=METHODS:
            raise ValueError(path)
        obs[i,t] = [[v[m] for m in ENDPOINTS] for v in item['rows']]
    historical = np.array([[[row['means'][name][m] for m in ENDPOINTS] for name in METHODS]
                          for row in summary['per_image']])
    if not np.isfinite(obs).all() or not np.allclose(obs.mean(1),historical,atol=1e-12,rtol=0):
        raise ValueError('Inconsistent per-image means')
    return obs, np.array([r['label'] for r in images])


def intervals(values, labels, draws=50000, seed=7501):
    """Stratified pairs bootstrap with a common maximum standardized deviation."""
    values = np.asarray(values,dtype=float)
    labels = np.asarray(labels)
    if values.ndim!=2 or labels.shape!=(len(values),) or not np.isfinite(values).all():
        raise ValueError('image-by-endpoint matrix required')
    groups = [np.flatnonzero(labels==c) for c in np.unique(labels)]
    if len(groups)<2 or min(map(len,groups))<2 or len(set(map(len,groups)))!=1:
        raise ValueError('balanced classes required')
    rng = np.random.default_rng(seed)
    resampled = np.zeros((draws,values.shape[1]))
    for group in groups:
        for start in range(0,draws,1000):
            rows = rng.choice(group,(min(1000,draws-start),len(group)),replace=True)
            resampled[start:start+len(rows)] += values[rows].mean(1)/len(groups)
    center = values.mean(0)
    sd = resampled.std(0,ddof=1)
    fixed = np.all(np.array([np.ptp(values[g],axis=0) for g in groups])==0,axis=0)
    sd[fixed] = 0.
    z = np.divide(np.abs(resampled-center),sd,out=np.zeros_like(resampled),where=sd>0)
    crit = float(np.quantile(z.max(1),.95))
    point = np.quantile(resampled,[.025,.975],axis=0).T
    simultaneous = np.stack((center-crit*sd,center+crit*sd),axis=1)
    return center,point,simultaneous,crit


def evaluate(obs, labels):
    if obs.shape!=(100,5,6,4) or list(np.unique(labels,return_counts=True)[1])!=[10]*10:
        raise ValueError('Unexpected cohort')
    delta = (obs[:,:,1:]-obs[:,:,:1]).mean(1).reshape(100,20)
    center,one,all20,critical = intervals(delta,labels)
    classes = np.stack([delta[labels==c].mean(0) for c in sorted(set(labels))])
    rows = []
    for j in range(20):
        name,m = METHODS[1+j//4],ENDPOINTS[j%4]
        direction = -1 if m=='lpips_normalized' else 1
        loo = (10*center[j]-classes[:,j])/9
        rows.append(dict(method=name,endpoint=m,paired_mean=center[j],pointwise95=one[j].tolist(),
                         simultaneous95=all20[j].tolist(),improved_images=int((direction*delta[:,j]>0).sum()),
                         tied_images=int((delta[:,j]==0).sum()),improved_classes=int((direction*classes[:,j]>0).sum()),
                         leave_one_class_out_range=[float(loo.min()),float(loo.max())],
                         class_means=classes[:,j].tolist()))
    return dict(stage=75,protocols=FROZEN,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                snr_db=8,images=100,trials_per_image=5,paths_per_trial=6,total_path_evaluations=3000,
                method='Post hoc. Equal weights for ten fixed classes. Average the five paired trials per image. Resample ten images with replacement within each class. Share draws across 20 contrasts. Simultaneous interval = observed mean +/- critical value times bootstrap SD. Critical value is the 95th percentile of the maximum absolute centered bootstrap deviation scaled by endpoint bootstrap SD. Approximate family coverage conditional on the classes and stored trials.',
                deltas='Method minus direct. Lower LPIPS is favorable. Class labels in ascending order.',
                limitations='No independent new data, no generalization to unseen classes, no correction for previous exploration. Oracle uses privileged information. No gate chosen.',
                draws=50000,seed=7501,critical_value=critical,results=rows)


if __name__=='__main__':
    result = evaluate(*observations())
    data = (json.dumps(result,indent=2,allow_nan=False)+'\n').encode()
    path = RUN/'stage75_holdout_intervals.json'
    if path.exists():
        if path.read_bytes()!=data:
            raise ValueError('Output already exists and differs')
    else:
        path.write_bytes(data)
    for r in result['results']:
        print(r['method'],r['endpoint'],round(r['paired_mean'],6),[round(x,6) for x in r['simultaneous95']],r['improved_images'])
