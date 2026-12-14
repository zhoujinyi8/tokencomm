"""Recompute all twenty simultaneous intervals from the public stage47 summary."""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np

from audit_stage75_holdout import (ROOT, RUN, FROZEN, METHODS, ENDPOINTS, checked, intervals)


def export_labels():
    """Export only the class coordinate, not image bytes, paths, or file names."""
    raw = checked(ROOT/'data/imagenette_stage44_holdout/test.jsonl',FROZEN['manifest'])
    labels = [json.loads(line)['label'] for line in raw.splitlines()]
    info = dict(manifest_sha256=FROZEN['manifest'],labels_in_image_index_order=labels)
    data = (json.dumps(info,indent=2)+'\n').encode()
    target = RUN/'stage75_class_coordinates.json'
    if target.exists():
        if target.read_bytes()!=data:
            raise ValueError('Coordinate file differs')
    else:
        target.write_bytes(data)


def replay(folder):
    source = json.loads(checked(folder/'stage47_complete_holdout_summary.json',FROZEN['summary']))
    coords = json.loads((folder/'stage75_class_coordinates.json').read_bytes())
    saved = json.loads((folder/'stage75_holdout_intervals.json').read_bytes())
    labels = np.array(coords['labels_in_image_index_order'])
    if (coords['manifest_sha256']!=FROZEN['manifest'] or saved['protocols']!=FROZEN or
            saved['source_sha256']!=hashlib.sha256((ROOT/'audit_stage75_holdout.py').read_bytes()).hexdigest()
            or list(np.unique(labels,return_counts=True)[1])!=[10]*10 or len(saved['results'])!=20
            or saved['draws']!=50000 or saved['seed']!=7501):
        raise ValueError('Inconsistent published metadata')
    if [r['image_index'] for r in source['per_image']]!=list(range(100)):
        raise ValueError('Image order changed')
    keys = [(name,metric) for name in METHODS[1:] for metric in ENDPOINTS]
    delta = np.array([[r['difference_from_direct'][n][m] for n,m in keys] for r in source['per_image']])
    center,one,family,crit = intervals(delta,labels)
    np.testing.assert_allclose(crit,saved['critical_value'],rtol=0,atol=1e-8)
    for j,r in enumerate(saved['results']):
        if keys[j]!=(r['method'],r['endpoint']):
            raise ValueError('Outcome order changed')
        by_class = [delta[labels==i,j].mean() for i in range(10)]
        omitted = [delta[labels!=i,j].mean() for i in range(10)]
        sense = -1 if keys[j][1]=='lpips_normalized' else 1
        if int(np.sum(delta[:,j]*sense>0))!=r['improved_images'] or int(np.sum(delta[:,j]==0))!=r['tied_images']:
            raise ValueError('Image direction count differs')
        if int(np.sum(np.array(by_class)*sense>0))!=r['improved_classes']:
            raise ValueError('Class direction count differs')
        numerical = [center[j],*one[j],*family[j],*by_class,min(omitted),max(omitted)]
        expected = [r['paired_mean'],*r['pointwise95'],*r['simultaneous95'],*r['class_means'],*r['leave_one_class_out_range']]
        np.testing.assert_allclose(numerical,expected,rtol=0,atol=1e-9)
    print('Published stage75 holdout replay: all 20 estimates and intervals verified from stage47, 100 images')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--export-labels',action='store_true')
    cli.add_argument('--evidence',type=Path,default=ROOT.parents[2]/'evidence')
    args = cli.parse_args()
    if args.export_labels:
        export_labels()
        replay(RUN)
    else:
        replay(args.evidence)
