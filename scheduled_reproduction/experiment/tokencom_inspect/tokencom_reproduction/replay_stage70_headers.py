"""Materialize selective CRC reception from pinned stage66 PHY observations.

Run with --prepare once, then without flags. Existing different outputs are refused.
Complete wire costs include forward padding but exclude reverse airtime.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from cheng_byte_transport import packet_bytes
from cheng_endpoint_policy import header_gate
from cheng_stream_container import unpack

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'runs'
PLAN = RUN / 'stage70_header_plan.json'
SNRS = (6., 6.5, 7., 7.5, 8., 9.)
POLICIES = ('single', 'header', 'header_z', 'header_front', 'full_crc')
INPUTS = ('stage66_transport_audit.json', 'stage66_transport_plan.json',
          'stage67_endpoint_plan.json', 'stage67_header_arq_ledger.json',
          'stage67_header_arq_summary.json', 'stage67_header_arq_audit.json',
          'stage67_header_arq_plan.json')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def persist(path, value):
    content = value if isinstance(value, bytes) else (json.dumps(value, indent=2) + '\n').encode()
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f'Existing output differs from replay: {path.name}')
    else:
        with path.open('xb') as out:
            out.write(content)


def prepare():
    plan = dict(
        stage=70, scope='Paired trace replay on ten prior development images, five trials at each of six SNRs.',
        sources={n: digest(RUN / n) for n in INPUTS},
        code={n: digest(ROOT / n) for n in ('replay_stage70_headers.py', 'cheng_byte_transport.py',
                                           'cheng_stream_container.py', 'cheng_endpoint_policy.py')},
        snr_db=SNRS, num_cases=300, policies=POLICIES,
        header_rule='Packets 0..6 cover 34 CH65 bytes and the first y byte. Stop on first valid receiver CRC, capped at 32.',
        additional_rules='Using received header lengths after header ARQ, protect all remaining packets touching z or the same number of leading body packets. If header gate fails, keep header-only. Remaining packets are single pass. Single and full CRC are reference policies.',
        cost='26 forward 16-QAM symbols per 40-bit packet attempt. Each protected attempt has one logical feedback event. Reverse airtime and control overhead unknown.',
        measurements='Compare header, y and z bytes only after decisions. Payload BER pools erroneous bits over unpadded y+z bits. Split by sender boundaries even on parser failures. No failed frame is discarded.',
        limitations='The length of the unpadded container and checkpoint identity are externally shared. Equal protected packet counts do not force equal airtime. No claims of image quality, paper resource matching or independent test-set generalization.',
        feedback_airtime_included=False, no_new_phy=True, no_model_inference=True, paper_baseline_ready=False)
    persist(PLAN, plan)


def crc_stops(active, valid):
    if active.shape != valid.shape or active.shape[0] != 32 or not active[0].all():
        raise ValueError('Invalid trace dimensions or missing first attempts')
    success = active & valid
    stop = np.where(success.any(axis=0), success.argmax(axis=0) + 1, 32)
    needed = np.arange(32)[:, None] < stop[None, :]
    if np.any(needed & ~active):
        raise ValueError('Incomplete first-CRC trace')
    return stop, success.any(axis=0)


def packet_mask(policy, received, count):
    mask = np.zeros(count, dtype=bool)
    if policy == 'full_crc':
        mask[:] = True
    elif policy != 'single':
        mask[:7] = True
        if policy in ('header_z', 'header_front') and header_gate(received)['eligible']:
            start = max(7, (34 + len(unpack(received)['streams'][0])) // 5)
            if policy == 'header_z':
                mask[start:] = True
            else:
                mask[7:7 + count - start] = True
    return mask


def errors(original, payload):
    y_end = 34 + len(unpack(original)['streams'][0])
    result = {}
    for region, a, b in (('header', 0, 34), ('y', 34, y_end), ('z', y_end, len(original)), ('body', 34, len(original))):
        result[region + '_bits'] = (b-a)*8
        result[region + '_bit_errors'] = sum((x ^ y).bit_count() for x, y in zip(original[a:b], payload[a:b]))
    return result


def decode_trace(case, source, audit, ledger, arrays, frame):
    sent, observations = arrays['transmitted_packets'], arrays['trace_received']
    count = len(sent)
    stop, success = crc_stops(arrays['trace_active'], arrays['trace_crc_valid'])
    original = (ROOT / source['container_path']).read_bytes()
    assert count == frame['packet_count'] and packet_bytes(sent, len(original)) == original
    assert digest(ROOT / source['container_path']) == source['container_sha256'] == frame['source_container_sha256']
    assert stop.tolist() == frame['policies']['receiver_crc_arq_padded']['packet_attempts']
    assert case['source_frame_sha256'] == ledger['source_frame_sha256'] == audit['case_sha256'][Path(case['source_frame_path']).name]
    assert case['original_container_sha256'] == source['container_sha256']
    header_received, results = None, {}
    for policy in POLICIES:
        mask = packet_mask(policy, header_received, count)
        attempts = np.where(mask, stop, 1)
        selected = observations[attempts - 1, np.arange(count)]
        blob = packet_bytes(selected, len(original))
        if policy == 'single':
            assert blob == (ROOT / case['received_path']).read_bytes()
            assert digest(ROOT / case['received_path']) == case['received_sha256']
        if policy == 'header':
            header_received = blob
            assert blob == (ROOT / ledger['received_path']).read_bytes()
            assert digest(ROOT / ledger['received_path']) == ledger['received_sha256']
            assert int(attempts.sum()) == ledger['total_packet_attempts']
        row = dict(protected_packets=int(mask.sum()), total_packet_attempts=int(attempts.sum()),
                   forward_qam_symbols=26*int(attempts.sum()), forward_wire_bits=104*int(attempts.sum()),
                   logical_feedback_events=int(attempts[mask].sum()), censored_packets=int(np.sum(mask & ~success)),
                   false_accept_packets=int(np.sum(mask & success & (selected != sent).any(axis=1))),
                   byte_exact=blob == original, gate=header_gate(blob),
                   received_sha256=hashlib.sha256(blob).hexdigest(), **errors(original, blob))
        if policy in ('header', 'header_z', 'header_front'):
            directory = RUN / ('stage70_received' if policy == 'header' else 'stage70_' + policy + '_received')
            directory.mkdir(exist_ok=True)
            path = directory / f"case{case['case_index']:03d}.ch65"
            persist(path, blob)
            row['received_path'] = path.relative_to(ROOT).as_posix()
        results[policy] = row
    assert results['header_front']['protected_packets'] == results['header_z']['protected_packets']
    return results


def describe(rows):
    def total(key):
        return sum(row[key] for row in rows)
    stats = dict(frames=len(rows), byte_exact_frames=total('byte_exact'),
                 eligible_frames=sum(row['gate']['eligible'] for row in rows),
                 censored_packets=total('censored_packets'), false_accept_packets=total('false_accept_packets'),
                 both_y_z_damaged_frames=sum(bool(v['y_bit_errors'] and v['z_bit_errors']) for v in rows))
    for name in ('forward_qam_symbols', 'logical_feedback_events', 'protected_packets'):
        stats['mean_' + name] = total(name) / len(rows)
    for region in ('header', 'y', 'z', 'body'):
        n = region + '_bit_errors'
        stats[n] = total(n)
        stats[region + '_bits'] = total(region + '_bits')
        stats[region + '_ber'] = total(n) / total(region + '_bits')
        stats[region + '_exact_frames'] = sum(v[n] == 0 for v in rows)
    return stats


def replay():
    plan = load(PLAN)
    for directory, group in ((RUN, 'sources'), (ROOT, 'code')):
        for name, expected in plan[group].items():
            assert digest(directory / name) == expected, name
    ta, tp, base, prior, summary, checked, rule = (load(RUN / name) for name in INPUTS)
    assert ta['complete'] and checked['all_checks_passed'] and rule['header_packets'] == 7
    assert ta['plan_sha256'] == digest(RUN / INPUTS[1])
    assert checked['ledger_sha256'] == summary['detailed_rows_sha256'] == digest(RUN / INPUTS[3])
    assert base['checkpoint_sha256'] == tp['checkpoint_sha256']
    ledger = {v['source_frame_sha256']: v for v in prior['rows']}
    streams = {v['image_index']: v for v in tp['streams']}
    assert len(ledger) == len(base['cases']) == 300 and len(streams) == 10
    cases, groups = [], {}
    for i, case in enumerate(base['cases']):
        s, k = divmod(i, 50)
        assert (case['case_index'], case['snr_index'], case['snr_db'], case['image_index'], case['trial']) == (i, s, SNRS[s], k//5, k%5)
        path = ROOT / case['source_frame_path']
        assert digest(path) == case['source_frame_sha256']
        frame = load(path)
        assert all(case[n] == frame[n] for n in ('image_index', 'trial', 'snr_index', 'snr_db'))
        trace = path.with_suffix('.npz')
        assert digest(trace) == case['source_trace_sha256'] == frame['trace_arrays_sha256']
        with np.load(trace, allow_pickle=False) as arrays:
            policies = decode_trace(case, streams[case['image_index']], ta, ledger[case['source_frame_sha256']], arrays, frame)
        shared = {k: case[k] for k in ('case_index', 'image_index', 'trial', 'snr_db', 'snr_index',
                                      'original_image_path', 'original_image_sha256', 'original_container_sha256',
                                      'source_frame_path', 'source_frame_sha256', 'source_trace_sha256')}
        cases.append(dict(shared, **policies['header'], alternatives={k:v for k,v in policies.items() if k != 'header'}))
    for s, snr in enumerate(SNRS):
        subset = cases[s*50:(s+1)*50]
        groups[str(snr)] = {k: describe(subset if k=='header' else [v['alternatives'][k] for v in subset]) for k in POLICIES}
        ref = summary['per_snr'][str(snr)]
        assert groups[str(snr)]['header']['byte_exact_frames'] == ref['container_exact_frames']
        assert groups[str(snr)]['header']['mean_forward_qam_symbols'] == ref['mean_forward_qam_symbols']
    manifest = RUN / 'stage70_header_manifest.json'
    persist(manifest, dict(stage=70, plan_sha256=digest(PLAN), checkpoint_sha256=base['checkpoint_sha256'],
                           checkpoint_path=base['checkpoint_path'], primary_policy='header', cases=cases))
    totals = {k:describe(cases if k=='header' else [v['alternatives'][k] for v in cases]) for k in POLICIES}
    value = dict(stage=70, plan_sha256=digest(PLAN), manifest_sha256=digest(manifest), per_snr=groups,
                 pooled=totals, feedback_airtime_included=False, new_phy_simulations=0,
                 new_native_decodes=0, paper_baseline_ready=False, image_quality_evaluated=False)
    persist(RUN / 'stage70_header_summary.json', value)
    print(json.dumps({k:[v['byte_exact_frames'],v['z_exact_frames'],v['body_ber'],v['mean_forward_qam_symbols']] for k,v in totals.items()}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    prepare() if parser.parse_args().prepare else replay()
