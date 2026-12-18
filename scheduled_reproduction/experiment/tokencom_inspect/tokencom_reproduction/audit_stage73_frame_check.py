"""Independent verification of stage73.

This auditor uses transmitter truth only as an OFFLINE test oracle to check
whether the real receiver delivered the unique in-radius message on these
traces. It never supplies corrected packets or stopping signals to the replay.
"""
import hashlib
import io
import json
import math
import unittest
from functools import lru_cache
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
RUN = ROOT/'runs'


def read(name):
    return json.loads((RUN/name).read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def mul(x,y):
    out = 0
    while y:
        if y&1:
            out ^= x
        x <<= 1
        if x&256:
            x ^= 285
        y >>= 1
    return out


@lru_cache(None)
def tag(src):
    crc = 0xffffffff
    for b in src:
        crc ^= b
        for _ in range(8):
            crc = (crc>>1) ^ (0xedb88320 if crc&1 else 0)
    code = bytearray(20)
    for i,byte in enumerate(src):
        for k in range(4):
            code[k*5+i%5] ^= byte
            byte = mul(byte,1+i//5)
    return (crc ^ 0xffffffff).to_bytes(4,'big')+bytes(code)


def word(a):
    x,y,z,w = map(int,a)
    assert min(x,y,z,w)>=0 and max(x,y,z,w)<1024
    return ((x<<30)|(y<<20)|(z<<10)|w).to_bytes(5,'big')


def prefixes(src, rx, crc, active):
    n = (len(src)+4)//5
    stops = [next((k+1 for k in range(32) if crc[k,j]),32) for j in range(n)]
    out = []
    for k in range(1,max(stops)+1):
        selected = [min(k,v) for v in stops]
        assert all(active[a-1,j] for j,a in enumerate(selected))
        data = b''.join(word(rx[a-1,j]) for j,a in enumerate(selected))[:len(src)]
        errors = [j for j in range(n) if data[5*j:5*j+5]!=src[5*j:5*j+5]]
        done = all(crc[a-1,j] for j,a in enumerate(selected))
        out.append((sum(selected),data,errors,done))
    return out,stops


def inspect19(src,prefix,stops,crc):
    _,blob,positions,done = prefix[-1]
    assert done
    y_end = 34+int.from_bytes(src[26:30],'big')
    detail = []
    for p in positions:
        offsets = [i for i in range(5*p,min(len(src),5*p+5)) if src[i]!=blob[i]]
        assert all(34<=i<y_end for i in offsets)
        detail.append(dict(packet_index_zero_based=p,crc11_accept_attempt=stops[p],
                           earlier_crc_passes=int(crc[:stops[p]-1,p].sum()),region='y',
                           byte_offsets_zero_based=offsets,
                           bit_errors=sum((src[i]^blob[i]).bit_count() for i in offsets)))
    return dict(packet_errors=detail,transmitter_crc32=tag(src)[:4].hex(),received_crc32=tag(blob)[:4].hex(),
                original_sha256=hashlib.sha256(src).hexdigest(),raw_sha256=hashlib.sha256(blob).hexdigest())


def audit():
    if not __debug__:
        raise RuntimeError('Run without -O for checks')
    plan = read('stage73_frame_plan.json')
    for key,base in [('inputs',RUN),('code',ROOT)]:
        for p,h in plan[key].items():
            assert sha(base/p)==h
    summary = read('stage73_frame_summary.json')
    receipt = read('stage73_frame_cases.json')
    assert summary['plan_sha256']==receipt['plan_sha256']==sha(RUN/'stage73_frame_plan.json')
    assert summary['cases_sha256']==sha(RUN/'stage73_frame_cases.json')
    source = read('stage66_transport_plan.json')
    frames = read('stage70_header_manifest.json')['cases']
    rows = receipt['cases']
    assert len(rows)==len(frames)==300
    checks = 0
    for index,row in enumerate(rows):
        case = frames[index]
        assert index==row['case_index']==case['case_index']
        assert row['snr']==case['snr_db']==source['snr_db'][index//50]
        original = ROOT/source['streams'][index//5%10]['container_path']
        assert sha(original)==case['original_container_sha256']
        src = original.read_bytes()
        assert tag(src).hex()==row['tag_hex']
        path = (ROOT/case['source_frame_path']).with_suffix('.npz')
        assert sha(path)==case['source_trace_sha256']
        with np.load(path,allow_pickle=False) as data:
            crc = data['trace_crc_valid']
            prefix,stops = prefixes(src,data['trace_received'],crc,data['trace_active'])
        if index==19:
            miss = inspect19(src,prefix,stops,crc)
            assert summary['case19_at_32']==row['caps']['32']
        assert list(map(int,row['caps']))==plan['maximum_attempts']
        for cap,modes in row['caps'].items():
            assert set(modes)==set(plan['mode_extra_metadata_bytes'])
            for mode,r in modes.items():
                limit = min(int(cap),len(prefix))
                radius = 2 if mode.startswith('ecc') else 0
                k = limit
                if mode.endswith('_early'):
                    k = next((j+1 for j in range(limit) if len(prefix[j][2])<=radius),limit)
                attempts,blob,positions,done = prefix[k-1]
                approved = done if mode=='packet' else len(positions)<=radius
                expected = src if mode!='packet' else blob
                assert r==dict(rounds=k,attempts=attempts,raw_exact=not positions,accepted=approved,
                               exact=approved and expected==src,corrected=approved and expected!=blob,
                               delivered_sha256=hashlib.sha256(expected).hexdigest() if approved else None)
                checks += 1
    assert checks==15000
    for snr,groups in [(None,summary['pooled']),*summary['per_snr'].items()]:
        for cap,policies in groups.items():
            for mode,v in policies.items():
                selected = [r['caps'][cap][mode] for r in rows if snr is None or float(snr)==r['snr']]
                n = len(selected)
                assert n==v['frames']==(300 if snr is None else 50)
                assert v['corrected_exact']==sum(r['exact'] and r['corrected'] for r in selected)
                assert v['exact']==sum(r['exact'] for r in selected)
                assert v['wrong']==sum(r['accepted'] and not r['exact'] for r in selected)
                assert v['erased']==sum(not r['accepted'] for r in selected)
                count = sum(r['attempts'] for r in selected)
                control = plan['mode_extra_metadata_bytes'][mode]
                assert v['extra_control_bits']==control*8
                assert v['mean_data_feedback_events']==count/n and v['mean_data_qam']==26*count/n
                assert math.isclose(v['optimistic_mean_qam_with_metadata'],26*(count/n+math.ceil(control/5)))
    delta = {}
    for m,b in [('crc32_early',1),('ecc_early',5)]:
        saved = [r['caps']['32']['packet']['attempts']-r['caps']['32'][m]['attempts'] for r in rows]
        delta[m] = dict(added_40bit_metadata_packets=b,break_even_mean_metadata_qam=26*sum(saved)/len(saved),
                        optimistic_equal_frames=saved.count(b),optimistic_cheaper_frames=sum(v>b for v in saved),
                        optimistic_costlier_frames=sum(v<b for v in saved),
                        mean_qam_margin_after_one_metadata_transmission=26*(sum(saved)/len(saved)-b),
                        mean_qam_margin_after_two_metadata_transmissions=26*(sum(saved)/len(saved)-2*b))
    suite = unittest.defaultTestLoader.loadTestsFromName('test_stage73_frame_check')
    result = unittest.TextTestRunner(stream=io.StringIO()).run(suite)
    assert result.wasSuccessful() and result.testsRun==7 and not result.skipped
    answer = dict(stage=73,all_checks_passed=True,frames=len(rows),mode_cap_frame_comparisons=checks,
                  sha256={n:sha(ROOT/n) for n in ('test_stage73_frame_check.py','audit_stage73_frame_check.py',
                          'runs/stage73_frame_plan.json','runs/stage73_frame_summary.json','runs/stage73_frame_cases.json')},
                  tests_passed=result.testsRun,case19=miss,overhead_sensitivity_at_cap32=delta,
                  audit_method='Scalar CRC32 and GF parity. Compare actual decisions, costs, stops and output hashes against offline source-distance oracle. Truth used only by audit and scoring.',
                  interpretation='One known miss on development data. Conditional on correctly bound reliable side metadata. Additional traffic and feedback airtime not simulated.',
                  paper_baseline_ready=False)
    path = RUN/'stage73_frame_audit.json'
    encoded = (json.dumps(answer,indent=2)+'\n').encode()
    if path.exists():
        assert path.read_bytes()==encoded
    else:
        with path.open('xb') as f:
            f.write(encoded)
    print(encoded.decode())


if __name__=='__main__':
    audit()
