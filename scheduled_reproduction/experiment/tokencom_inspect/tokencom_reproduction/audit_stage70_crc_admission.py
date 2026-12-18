"""Scalar check of CRC admission and budget decisions against all raw packet traces."""
import hashlib
import json
from pathlib import Path

import numpy as np

from audit_stage70_headers import flatten
from cheng_endpoint_policy import header_gate


ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'runs'


def read(name):
    return json.loads((RUN/name).read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit():
    plan = read('stage70_crc_admission_plan.json')
    summary = read('stage70_crc_admission_summary.json')
    records = read('stage70_crc_admission_cases.json')
    for name, expected in plan['sources'].items():
        assert sha(RUN/name)==expected
    for name, expected in plan['code'].items():
        assert sha(ROOT/name)==expected
    assert summary['cases_sha256']==sha(RUN/'stage70_crc_admission_cases.json')
    assert summary['plan_sha256']==records['plan_sha256']==sha(RUN/'stage70_crc_admission_plan.json')
    first = read('stage67_endpoint_plan.json')
    reference = read('stage66_transport_plan.json')
    originals = {v['image_index']:(ROOT/v['container_path']).read_bytes() for v in reference['streams']}
    caps = plan['full_crc_per_packet_caps']
    assert len(records['cases'])==300
    accepted_damaged = {m:[] for m in summary['pooled']}
    for i,row in enumerate(records['cases']):
        assert row['case_index']==i and row['snr_db']==reference['snr_db'][i//50]
        case = first['cases'][i]
        path = (ROOT / case['source_frame_path']).with_suffix('.npz')
        assert sha(path)==case['source_trace_sha256']
        original = originals[i//5%10]
        assert hashlib.sha256(original).hexdigest()==case['original_container_sha256']
        with np.load(path, allow_pickle=False) as data:
            active, received, crc = data['trace_active'], data['trace_received'], data['trace_crc_valid']
            header = flatten(data['final_receiver_crc_arq_padded'][:7])[:34]
        n = len(original)
        n_packets = (n+4)//5
        assert header_gate(header+bytes(n-34))['eligible']
        z_bytes = int.from_bytes(header[30:34], 'big')
        z_start = max(7, (n-z_bytes)//5)
        for key,observed in row['policies'].items():
            cap = int(key[4:]) if key.startswith('cap_') else 32
            assert cap in caps
            chosen, submitted_crc, feedback, attempts = [], [], 0, 0
            for p in range(n_packets):
                protect = (key.startswith('cap_') or key=='full_crc' or (key!='single' and p<7)
                           or (key=='header_z' and p>=z_start)
                           or (key=='header_front' and p<7+n_packets-z_start))
                j = 0
                while protect and j+1<cap and not crc[j,p]:
                    assert active[j,p]
                    j += 1
                assert active[j,p]
                submitted_crc.append(bool(crc[j,p]))
                chosen.append(received[j,p])
                attempts += j+1
                if protect:
                    feedback += j+1
            blob = flatten(chosen)[:n]
            invalid = submitted_crc.count(False)
            allowed = invalid==0 and header_gate(blob)['eligible']
            assert observed==dict(admit=allowed, exact=blob==original, invalid_crc=invalid,
                                  qam=26*attempts, feedback=feedback)
            if allowed and blob!=original:
                accepted_damaged[key].append(i)
    for key in summary['pooled']:
        for snr,grp in [(None,summary['pooled']), *summary['per_snr'].items()]:
            subset = [r['policies'][key] for r in records['cases'] if snr is None or float(snr)==r['snr_db']]
            assert len(subset)==(300 if snr is None else 50)
            stat = grp[key]
            assert stat['frames']==len(subset) and stat['accepted']==sum(r['admit'] for r in subset)
            for accepted in (True,False):
                for exact in (True,False):
                    name = ('accepted_' if accepted else 'rejected_')+('exact' if exact else 'damaged')
                    assert stat[name]==sum(r['admit']==accepted and r['exact']==exact for r in subset)
            assert stat['accepted_exact_fraction']==stat['accepted_exact']/len(subset)
            assert stat['mean_forward_qam']==sum(r['qam'] for r in subset)/len(subset)
            assert stat['mean_logical_feedback']==sum(r['feedback'] for r in subset)/len(subset)
    replay = read('stage67_replication_audit.json')
    old = summary['stage67_single_pass_replay']
    for k, indices in [('changed_state', [r['case_index'] for r in replay['rows'] if r['first_outcome']!=r['second_outcome']]),
                       ('changed_pixels', [r['case_index'] for r in replay['rows'] if (r['max_abs_pixel_difference'] or 0)>0]),
                       ('clean_controls', first['positive_control_indices']),
                       ('all_corrupt_eligible', [c['case_index'] for c in first['cases'] if c['gate']['eligible'] and not c['byte_exact']])]:
        assert old[k]['n']==len(indices)
        for admitted in (True,False):
            assert old[k]['admitted' if admitted else 'rejected']==[
                i for i in indices if records['cases'][i]['policies']['single']['admit']==admitted]
    receipt = dict(all_checks_passed=True, stage=70, plan_sha256=summary['plan_sha256'],
                   summary_sha256=sha(RUN/'stage70_crc_admission_summary.json'),
                   case_receipt_sha256=summary['cases_sha256'], scalar_auditor_sha256=sha(Path(__file__)),
                   scalar_packet_packer_source_sha256=sha(ROOT/'audit_stage70_headers.py'),
                   cases_verified=300, policy_frame_pairs_verified=300*len(summary['pooled']),
                   wrong_admission_indices=accepted_damaged,
                   cap_24_and_32_identical_on_all_cases=all(
                       r['policies']['cap_24']==r['policies']['cap_32'] for r in records['cases']),
                   no_model_inference=True, no_new_phy=True, paper_baseline_ready=False)
    out = RUN/'stage70_crc_admission_audit.json'
    encoded = (json.dumps(receipt, indent=2)+'\n').encode()
    if out.exists():
        assert out.read_bytes()==encoded
    else:
        out.write_bytes(encoded)
    print(encoded.decode())


if __name__=='__main__':
    audit()
