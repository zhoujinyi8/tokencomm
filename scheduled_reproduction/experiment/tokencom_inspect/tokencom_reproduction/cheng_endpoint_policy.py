"""Explicit erasure and coverage gates for received containers; no quality imputation."""
import math
from collections import Counter
from cheng_stream_container import unpack

FIELDS=('psnr_decoded','lpips_normalized','clip_clipped')


def header_gate(blob):
    if not isinstance(blob,bytes) or not 34<=len(blob)<=65536:
        return dict(eligible=False,outcome='erasure_length')
    try:parsed=unpack(blob)
    except ValueError as exc:return dict(eligible=False,outcome='erasure_parser',reason=str(exc))
    if not (parsed['model']=='cheng2020-anchor' and parsed['quality']==1 and parsed['height']==parsed['width']==256 and tuple(parsed['shape'])==(4,4)):
        return dict(eligible=False,outcome='erasure_geometry')
    return dict(eligible=True,outcome='native_decode_required')


def summarize_group(rows,expected=50):
    if len(rows)!=expected or len({(v['image_index'],v['trial']) for v in rows})!=expected:
        raise ValueError('complete, unique image/trial group required')
    decoded=[];counts=Counter()
    for row in rows:
        outcome=row['outcome'];counts[outcome]+=1;values=row['metrics']
        if outcome in ('clean_reference','decoded_finite'):
            if values is None or not all(math.isfinite(values[k]) for k in FIELDS):raise ValueError('finite metrics required for decoded frame')
            if values['lpips_normalized']<0 or not -1.00001<=values['clip_clipped']<=1.00001:raise ValueError('invalid perceptual scores')
            decoded.append(values)
        elif outcome in ('erasure_length','erasure_parser','erasure_geometry','erasure_timeout','erasure_native','erasure_invalid_pixels'):
            if values is not None:raise ValueError('erasure cannot have imputed metrics')
        else:raise ValueError('unknown or infrastructure outcome')
    conditional={k:math.fsum(v[k] for v in decoded)/len(decoded) for k in FIELDS} if decoded else None
    return dict(frames=expected,decoded_frames=len(decoded),erasure_frames=expected-len(decoded),outcomes=dict(counts),
        decoded_fraction=len(decoded)/expected,conditional_decoded_means=conditional,
        whole_group_means=conditional if len(decoded)==expected else None,quality_imputed=False)
