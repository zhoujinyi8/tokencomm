"""Independent verification using published single/CRC final packets and scalar 40-bit packing."""
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

from cheng_endpoint_policy import header_gate

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'runs'
MODES = ('single', 'header', 'header_z', 'header_front', 'full_crc')


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def flatten(packets):
    output = bytearray()
    for packet in packets:
        n = 0
        for word in packet:
            assert 0 <= word < 1024
            n = (n << 10) + int(word)
        output.extend(n.to_bytes(5, 'big'))
    return bytes(output)


def grouped(rows):
    n = len(rows)
    stats = {'frames': n}
    for field in ('censored_packets', 'false_accept_packets'):
        stats[field] = sum(v[field] for v in rows)
    for field in ('forward_qam_symbols', 'logical_feedback_events', 'protected_packets'):
        stats['mean_' + field] = sum(v[field] for v in rows) / n
    for segment in ('header', 'y', 'z', 'body'):
        for suffix in ('_bits', '_bit_errors'):
            field = segment + suffix
            stats[field] = sum(v[field] for v in rows)
        stats[segment + '_ber'] = stats[segment + '_bit_errors'] / stats[segment + '_bits']
        stats[segment + '_exact_frames'] = sum(v[segment + '_bit_errors'] == 0 for v in rows)
    stats.update(eligible_frames=sum(v['gate']['eligible'] for v in rows),
                 both_y_z_damaged_frames=sum(min(v['y_bit_errors'],v['z_bit_errors']) > 0 for v in rows),
                 byte_exact_frames=sum(v['byte_exact'] for v in rows))
    return stats


def audit():
    plan_path = RUN / 'stage70_header_plan.json'
    plan = load(plan_path)
    for label, base in [('sources', RUN), ('code', ROOT)]:
        for name, expected in plan[label].items():
            assert sha(base / name) == expected, name
    manifest = RUN / 'stage70_header_manifest.json'
    result = load(manifest)
    summary = load(RUN / 'stage70_header_summary.json')
    assert result['plan_sha256'] == summary['plan_sha256'] == sha(plan_path)
    assert summary['manifest_sha256'] == sha(manifest)
    tp = load(RUN / 'stage66_transport_plan.json')
    source = {v['image_index']: v for v in tp['streams']}
    cases = result['cases']
    assert len(cases) == 300
    all_by_mode = {mode: [] for mode in MODES}
    for i, case in enumerate(cases):
        assert (i, i//50, i//5%10, i%5) == tuple(case[k] for k in ('case_index','snr_index','image_index','trial'))
        assert case['snr_db'] == tp['snr_db'][i//50]
        path = RUN / 'stage66_transport_cases' / f'snr{i//50}_image{i//5%10:02d}_trial{i%5}.json'
        assert sha(path) == case['source_frame_sha256']
        frame = load(path)
        trace_path = path.with_suffix('.npz')
        assert sha(trace_path) == frame['trace_arrays_sha256'] == case['source_trace_sha256']
        original = ROOT / source[case['image_index']]['container_path']
        assert sha(original) == case['original_container_sha256'] == frame['source_container_sha256']
        transmitted = original.read_bytes()
        y_end = 34 + struct.unpack_from('>I', transmitted, 26)[0]
        n = (len(transmitted) + 4)//5
        assert frame['packet_count'] == n
        with np.load(trace_path, allow_pickle=False) as data:
            first = flatten(data['final_single_pass_padded'])
            full = flatten(data['final_receiver_crc_arq_padded'])
            active = data['trace_active']
            crc = data['trace_crc_valid']
        assert len(first) == len(full) == n*5
        assert first[:len(transmitted)] == (ROOT / load_case_single(i)).read_bytes()
        original_padded = transmitted.ljust(n*5, b'\0')
        first_ok = [next((j+1 for j in range(32) if active[j,p] and crc[j,p]),None) for p in range(n)]
        assert [x or 32 for x in first_ok] == frame['policies']['receiver_crc_arq_padded']['packet_attempts']
        header = (full[:35] + first[35:])[:len(transmitted)]
        protected = set(range(7))
        z_packets = set()
        if header_gate(header)['eligible']:
            z_len = int.from_bytes(header[30:34], 'big')
            z_packets = {j//5 for j in range(len(header)-z_len, len(header))} - protected
        front_packets = set(range(7,7+len(z_packets)))
        selection = {'single':set(), 'header':protected, 'header_z':protected|z_packets,
                     'header_front':protected|front_packets, 'full_crc':set(range(n))}
        for mode, mask in selection.items():
            row = case if mode == 'header' else case['alternatives'][mode]
            packed = b''.join((full if p in mask else first)[5*p:5*p+5] for p in range(n))[:len(transmitted)]
            feedback = sum(first_ok[p] or 32 for p in mask)
            attempts = n-len(mask)+feedback
            assert row['total_packet_attempts'] == attempts and row['protected_packets'] == len(mask)
            assert row['forward_wire_bits'] == 104*attempts == 4*row['forward_qam_symbols']
            assert row['logical_feedback_events'] == feedback
            assert row['censored_packets'] == sum(first_ok[p] is None for p in mask)
            assert row['false_accept_packets'] == sum(first_ok[p] is not None and
                full[p*5:p*5+5] != original_padded[p*5:p*5+5] for p in mask)
            assert row['received_sha256'] == hashlib.sha256(packed).hexdigest()
            if mode in ('header','header_z','header_front'):
                assert (ROOT / row['received_path']).read_bytes() == packed
            assert row['gate'] == header_gate(packed) and row['byte_exact'] == (packed == transmitted)
            xor = np.bitwise_xor(np.frombuffer(packed, np.uint8), np.frombuffer(transmitted, np.uint8))
            for segment, values in [('header',xor[:34]),('y',xor[34:y_end]),('z',xor[y_end:]),('body',xor[34:])]:
                assert row[segment+'_bits'] == 8*len(values)
                assert row[segment+'_bit_errors'] == int(np.unpackbits(values).sum())
            all_by_mode[mode].append(row)
    for mode, rows in all_by_mode.items():
        assert summary['pooled'][mode] == grouped(rows)
        for i, snr in enumerate(tp['snr_db']):
            assert summary['per_snr'][str(snr)][mode] == grouped(rows[50*i:50*i+50])
    receipt = dict(stage=70, all_checks_passed=True, script_sha256=sha(Path(__file__)),
                   plan_sha256=sha(plan_path), manifest_sha256=sha(manifest),
                   summary_sha256=sha(RUN / 'stage70_header_summary.json'),
                   frames_verified=len(cases), policy_frame_pairs_verified=len(cases)*len(MODES),
                   received_files_verified=3*len(cases), full_groups_verified=6,
                   independent_scalar_packet_reassembly=True, new_native_decodes=0, no_new_phy=True,
                   equal_feedback_airtime_established=False, paper_baseline_ready=False)
    out = RUN / 'stage70_header_audit.json'
    encoded = (json.dumps(receipt,indent=2)+'\n').encode()
    if out.exists():
        assert out.read_bytes() == encoded
    else:
        out.write_bytes(encoded)
    print(encoded.decode())


def load_case_single(index):
    return f'runs/stage67_received/snr{index//50}_image{index//5%10:02d}_trial{index%5}.ch65'


if __name__ == '__main__':
    audit()
