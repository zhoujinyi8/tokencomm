"""Replay a receiver-only CRC admission gate and fixed retry budgets without model execution.

Run once with --prepare, then without arguments. This diagnostic is conditional on
previously observed instability and uses the same saved development receptions.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from cheng_byte_transport import packet_bytes
from cheng_endpoint_policy import header_gate

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'runs'
PLAN = RUN / 'stage70_crc_admission_plan.json'
MODES = ('single', 'header', 'header_z', 'header_front', 'full_crc')
BUDGETS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
SNR = (6., 6.5, 7., 7.5, 8., 9.)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(name):
    return json.loads((RUN / name).read_bytes())


def save(path, data):
    encoded = (json.dumps(data, indent=2) + '\n').encode()
    if path.exists():
        if path.read_bytes() != encoded:
            raise ValueError(f'Existing output differs: {path.name}')
        return
    with path.open('xb') as f:
        f.write(encoded)


def prepare():
    names = ['stage70_header_manifest.json', 'stage70_header_audit.json', 'stage70_header_plan.json',
             'stage67_replication_audit.json', 'stage67_endpoint_plan.json', 'stage66_transport_plan.json']
    save(PLAN, dict(stage=70, scope='Post-hoc receiver diagnostic on the locked ten-image development traces.',
                    code={n: digest(ROOT / n) for n in ('stage70_crc_admission.py', 'cheng_endpoint_policy.py',
                                                         'cheng_byte_transport.py', 'cheng_stream_container.py')},
                    sources={n: digest(RUN / n) for n in names}, modes=MODES, full_crc_per_packet_caps=BUDGETS,
                    admission='At the end of the specified policy, require every submitted packet to have receiver-valid CRC and the received CH65 geometry to pass. Never use sender truth to choose packets, request retries or decide admission.',
                    accounting='Each complete frame incurs all scheduled transmissions, including packets after a failed one. Each protected attempt gets one logical feedback event. Full-CRC cap=1 charges logical event per packet while single-pass charges none. No reverse-channel airtime or early abort credit.',
                    classification='Exact means unpadded container bytes equal the sent container. Count both erroneous admissions and exact rejections. No decoder calls, no inference that admission proves image correctness.',
                    replay_test='Apply the single-pass rule to the stage67 paired rows. Count changed statuses, changed finite pixel hashes, and both clean controls separately.',
                    denominator='Fifty frames in each of six SNR groups, each with ten images and five trials. Report all fixed caps without selecting an optimal cap.',
                    new_channel_simulations=0, new_native_decodes=0, paper_baseline_ready=False))


def admit(crc, blob):
    if not crc:
        raise ValueError('An empty frame cannot be admitted')
    return all(crc) and header_gate(blob)['eligible']


def measure(blob, truth, crc, attempts, protected):
    allowed = admit(crc, blob)
    return dict(admit=allowed, exact=blob==truth, invalid_crc=crc.count(False),
                qam=26*sum(attempts), feedback=sum(attempts[j] for j in protected))


def counts(rows):
    n = len(rows)
    a = sum(row['admit'] and row['exact'] for row in rows)
    b = sum(row['admit'] and not row['exact'] for row in rows)
    c = sum(not row['admit'] and row['exact'] for row in rows)
    d = sum(not row['admit'] and not row['exact'] for row in rows)
    assert a+b+c+d == n
    return dict(frames=n, accepted=a+b, accepted_exact=a, accepted_damaged=b,
                rejected_exact=c, rejected_damaged=d, accepted_exact_fraction=a/n,
                mean_forward_qam=sum(v['qam'] for v in rows)/n,
                mean_logical_feedback=sum(v['feedback'] for v in rows)/n)


def run():
    plan = read(PLAN.name)
    for key, directory in [('sources', RUN), ('code', ROOT)]:
        for path, expected in plan[key].items():
            assert digest(directory / path) == expected, path
    manifest = read('stage70_header_manifest.json')
    audited = read('stage70_header_audit.json')
    assert audited['all_checks_passed'] and audited['manifest_sha256']==digest(RUN/'stage70_header_manifest.json')
    old = read('stage67_endpoint_plan.json')
    replay = read('stage67_replication_audit.json')
    assert replay['all_checks_passed'] and replay['complete']
    assert [row['case_index'] for row in replay['rows']] == old['native_indices']
    source = {v['image_index']:v for v in read('stage66_transport_plan.json')['streams']}
    groups = {mode: [] for mode in (*MODES, *(f'cap_{i}' for i in BUDGETS))}
    rows = []
    for i, row in enumerate(manifest['cases']):
        assert i==row['case_index'] and SNR[i//50]==row['snr_db']
        path = ROOT / row['source_frame_path']
        assert digest(path)==row['source_frame_sha256'] and digest(path.with_suffix('.npz'))==row['source_trace_sha256']
        frame = json.loads(path.read_bytes())
        truth_path = ROOT / source[row['image_index']]['container_path']
        assert digest(truth_path)==row['original_container_sha256']
        truth = truth_path.read_bytes()
        n = frame['packet_count']
        with np.load(path.with_suffix('.npz'), allow_pickle=False) as trace:
            active, valid, packets = trace['trace_active'], trace['trace_crc_valid'], trace['trace_received']
        first_ok = frame['policies']['receiver_crc_arq_padded']['packet_attempts']
        assert len(first_ok)==n and all(1<=x<=32 for x in first_ok)
        assert all(not valid[:steps-1,j].any() and active[:steps,j].all() and
                   (valid[steps-1,j] or steps==32) for j,steps in enumerate(first_ok))
        selections = {'single': [], 'header': list(range(7)), 'full_crc': list(range(n))}
        extra = row['alternatives']['header_z']['protected_packets'] - 7
        selections['header_z'] = selections['header'] + list(range(n-extra,n))
        selections['header_front'] = list(range(7+extra))
        record = {}
        for mode, protected in selections.items():
            attempts = [first_ok[j] if j in protected else 1 for j in range(n)]
            at = np.asarray(attempts)-1
            blob = packet_bytes(packets[at, np.arange(n)], len(truth))
            ref = row if mode=='header' else row['alternatives'][mode]
            assert hashlib.sha256(blob).hexdigest()==ref['received_sha256']
            result = measure(blob, truth, valid[at, np.arange(n)].tolist(), attempts, protected)
            assert result['qam']==ref['forward_qam_symbols'] and result['feedback']==ref['logical_feedback_events']
            assert result['exact']==ref['byte_exact']
            groups[mode].append(result)
            record[mode] = result
        for cap in BUDGETS:
            attempts = [min(a,cap) for a in first_ok]
            at = np.asarray(attempts)-1
            blob = packet_bytes(packets[at, np.arange(n)], len(truth))
            result = measure(blob, truth, valid[at, np.arange(n)].tolist(), attempts, range(n))
            assert result['admit'] == (max(first_ok)<=cap and record['full_crc']['admit'])
            if result['admit']:
                assert result['exact']==record['full_crc']['exact']
            if cap==1:
                assert all(result[k]==record['single'][k] for k in result if k!='feedback')
            if cap==32:
                assert result==record['full_crc']
            groups[f'cap_{cap}'].append(result)
            record[f'cap_{cap}'] = result
        rows.append(dict(case_index=i, snr_db=row['snr_db'], policies=record))
    assert len(rows)==300
    stable = {}
    for name, ids in {
        'changed_state': [v['case_index'] for v in replay['rows'] if not v['outcome_equal']],
        'changed_pixels': [v['case_index'] for v in replay['rows'] if v['pixel_hash_equal'] is False],
        'clean_controls':old['positive_control_indices'],
        'all_corrupt_eligible':[i for i in old['native_indices'] if not old['cases'][i]['byte_exact']]
    }.items():
        for i in ids:
            assert old['cases'][i]['received_sha256']==manifest['cases'][i]['alternatives']['single']['received_sha256']
        stable[name] = dict(n=len(ids), admitted=[i for i in ids if groups['single'][i]['admit']],
                            rejected=[i for i in ids if not groups['single'][i]['admit']])
    detailed = RUN/'stage70_crc_admission_cases.json'
    save(detailed, dict(plan_sha256=digest(PLAN), cases=rows))
    value = dict(stage=70, plan_sha256=digest(PLAN), cases_sha256=digest(detailed), frames=300,
                 policy_frame_pairs=len(groups)*len(rows), per_snr={str(snr):{k:counts(v[s*50:(s+1)*50])
                 for k,v in groups.items()} for s,snr in enumerate(SNR)}, pooled={k:counts(v) for k,v in groups.items()},
                 stage67_single_pass_replay=stable, forward_costs_include_rejections=True,
                 feedback_airtime_included=False, no_new_phy=True, new_native_decodes=0,
                 diagnostic_only=True, paper_baseline_ready=False, original_reproducibility_passed=False)
    save(RUN/'stage70_crc_admission_summary.json', value)
    print(json.dumps({k:value[k] for k in ('pooled','stage67_single_pass_replay')}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    prepare() if parser.parse_args().prepare else run()
