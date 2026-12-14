"""Frame integrity/correction conditional on protected out-of-band metadata.

Run --prepare, then without arguments. Uses only the saved packet-CRC ARQ
prefix of each trace. No post-ACK observations or decoder calls.
"""
import argparse
import hashlib
import json
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np

from cheng_byte_transport import packet_bytes
from cheng_endpoint_policy import header_gate

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'runs'
PLAN = RUN / 'stage73_frame_plan.json'
CAPS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
MODES = {'packet': 0, 'crc32': 4, 'crc32_early': 4, 'ecc': 24, 'ecc_early': 24}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    data = (json.dumps(value, indent=2)+'\n').encode()
    if path.exists():
        if path.read_bytes()!=data:
            raise ValueError(f'Different output exists: {path}')
    else:
        with path.open('xb') as f:
            f.write(data)


def read(name):
    return json.loads((RUN / name).read_bytes())


def prepare():
    save(PLAN, dict(stage=73, study='Post-hoc response to known stage70 case 19. Same ten development images, 5 trials, 6 SNRs.',
        inputs={p:sha(RUN/p) for p in ('stage66_transport_plan.json','stage70_header_manifest.json',
                                       'stage70_crc_admission_audit.json','stage70_crc_admission_cases.json')},
        code={p:sha(ROOT/p) for p in ('stage73_frame_check.py','cheng_byte_transport.py',
                                      'cheng_endpoint_policy.py','cheng_stream_container.py')},
        mode_extra_metadata_bytes=MODES, maximum_attempts=CAPS,
        transport='Preserve the original length and checkpoint control path. Assume reliable, correctly bound metadata delivered there before round 1. No physical observations of this additional traffic.',
        frame_check='CRC-32/ISO-HDLC over unpadded CH65, big-endian. ECC appends four 5-byte parity vectors on zero-padded 40-bit packets, GF(256) polynomial 0x11d. Row k=0..3 sums (packet_index+1)^k times each byte lane, field arithmetic. Limit 255 packets.',
        receiver='At terminal round (or each round for early modes), check frame even with remaining packet-CRC failures. ECC first attempts unique correction of up to two packet positions, then checks parity, CRC32 and CH65 geometry. Packet control requires all packet CRCs and geometry.',
        stopping='Retry only packets still failing CRC11. Early frame success ACKs all remaining packets through scheduled feedback. Otherwise stop on all packet ACKs or at cap, fail closed if no valid frame. No oracle-only attempts or frame retransmission.',
        cost='Charge 26 forward QAM symbols and one logical receiver feedback per packet attempt, even on erased frames. Also report an optimistic equivalent adding 26 symbols per started 5 metadata bytes once, without metadata losses, control headers or feedback airtime. Not a measured joint channel cost.',
        limits='No security/authentication or collision guarantee. No fresh channel draws, image decoding, test split or paper baseline. This cannot establish population error rates.'))


def gf_mul_table():
    x = np.arange(256, dtype=np.uint16)
    out = np.zeros((256,256), dtype=np.uint16)
    for bit in range(8):
        out ^= ((np.arange(256)[:,None] >> bit & 1)*x).astype(np.uint16)
        x = (x<<1) ^ ((x>>7)*0x11d)
    return out.astype(np.uint8)


MUL = gf_mul_table()
INV = (MUL == 1).argmax(axis=1).astype(np.uint8)


@lru_cache(None)
def weights(n):
    if not 1 <= n <= 255:
        raise ValueError('ECC requires 1..255 packets')
    x = np.arange(1,n+1,dtype=np.uint8)
    x2 = MUL[x,x]
    i,j = np.triu_indices(n,1)
    return np.stack([np.ones_like(x),x,x2,MUL[x2,x]]), i,j,x[i]^x[j],MUL[x[i],x[j]]


def packets(blob):
    return np.frombuffer(blob+bytes(-len(blob)%5), dtype=np.uint8).reshape(-1,5)


def moments(data):
    w = weights(len(data))[0]
    return np.bitwise_xor.reduce(MUL[w[:,:,None],data],axis=1)


def checksum(blob):
    return zlib.crc32(blob).to_bytes(4,'big')


def metadata(blob):
    return checksum(blob)+moments(packets(blob)).tobytes()


def fix(data, syndrome):
    """Find a one- or two-position error using the four power sums."""
    if not syndrome.any():
        return data
    w,i,j,a,b = weights(len(data))
    s0,s1,s2,s3 = syndrome
    if s0.any():
        lane = s0.nonzero()[0][0]
        pos = int(MUL[s1[lane], INV[s0[lane]]])-1
        if 0<=pos<len(data) and np.array_equal(MUL[w[:,pos,None],s0],syndrome):
            out = data.copy()
            out[pos] ^= s0
            return out
    # The two locations x,y imply s[k+2] = (x+y)*s[k+1] + xy*s[k].
    lane = np.flatnonzero(syndrome.any(axis=0))[0]
    possible = ((MUL[a,s1[lane]] ^ MUL[b,s0[lane]])==s2[lane]) & (
                (MUL[a,s2[lane]] ^ MUL[b,s1[lane]])==s3[lane])
    for index in np.flatnonzero(possible):
        x,y = i[index],j[index]
        e = MUL[INV[a[index]],s1 ^ MUL[y+1,s0]]
        f = e ^ s0
        if np.array_equal(MUL[w[:,x,None],e] ^ MUL[w[:,y,None],f],syndrome):
            out = data.copy()
            out[x] ^= e
            out[y] ^= f
            return out
    return None


def receive(blob, tag):
    """Receiver sees only a length-trimmed candidate and its transmitted metadata."""
    if len(tag)==24:
        data = packets(blob)
        err = moments(data) ^ np.frombuffer(tag[4:],dtype=np.uint8).reshape(4,5)
        out = fix(data,err)
        if out is None:
            return None
        blob = out.tobytes()[:len(blob)]
        if metadata(blob)!=tag:
            return None
    elif len(tag)!=4 or checksum(blob)!=tag:
        return None
    return blob if header_gate(blob)['eligible'] else None


def rounds(rx, valid, active, size, tag):
    """No sender, original metadata hashes or oracle trace stops enter decisions."""
    n = (size+4)//5
    pending = np.ones(n,dtype=bool)
    selected = np.zeros((n,4), dtype=np.int16)
    used = 0
    prefix = []
    for t in range(32):
        if not active[t,pending].all():
            raise ValueError('Missing CRC ARQ prefix')
        used += int(pending.sum())
        selected[pending] = rx[t,pending]
        pending &= ~valid[t]
        blob = packet_bytes(selected,size)
        done = not pending.any()
        decisions = dict(packet=blob if done and header_gate(blob)['eligible'] else None,
                         crc32=receive(blob,tag[:4]), ecc=receive(blob,tag))
        prefix.append((used,blob,decisions))
        if done:
            break
    return prefix


def record(prefix, cap, mode, truth):
    # Sender bytes are accessed only for scoring after stopping decisions.
    key = mode.removesuffix('_early')
    end = min(cap,len(prefix))-1
    if mode.endswith('_early'):
        end = next((i for i in range(end+1) if prefix[i][2][key] is not None),end)
    used, raw, decisions = prefix[end]
    result = decisions[key]
    return dict(rounds=end+1, attempts=used, raw_exact=raw==truth,
                accepted=result is not None, exact=result==truth,
                corrected=result is not None and result!=raw,
                delivered_sha256=None if result is None else hashlib.sha256(result).hexdigest())


def stats(rows, mode):
    n = len(rows)
    q = sum(r['attempts']*26 for r in rows)
    b = MODES[mode]
    return dict(frames=n, exact=sum(r['exact'] for r in rows),
                wrong=sum(r['accepted'] and not r['exact'] for r in rows),
                erased=sum(not r['accepted'] for r in rows),
                corrected_exact=sum(r['corrected'] and r['exact'] for r in rows),
                mean_data_qam=q/n, mean_data_feedback_events=q/26/n, extra_control_bits=8*b,
                optimistic_mean_qam_with_metadata=q/n+26*((b+4)//5))


def run():
    plan = read(PLAN.name)
    for group,base in [('inputs',RUN),('code',ROOT)]:
        for p,h in plan[group].items():
            assert sha(base/p)==h
    ref = read('stage70_crc_admission_cases.json')['cases']
    previous = read('stage70_crc_admission_audit.json')
    assert previous['all_checks_passed'] and previous['case_receipt_sha256']==plan['inputs']['stage70_crc_admission_cases.json']
    cases = read('stage70_header_manifest.json')['cases']
    streams = read('stage66_transport_plan.json')['streams']
    rows = []
    for i,c in enumerate(cases):
        path = (ROOT/c['source_frame_path']).with_suffix('.npz')
        source = ROOT/streams[c['image_index']]['container_path']
        assert sha(path)==c['source_trace_sha256'] and sha(source)==c['original_container_sha256']
        assert i==c['case_index']==ref[i]['case_index']
        truth = source.read_bytes()
        tag = metadata(truth)
        with np.load(path,allow_pickle=False) as tr:
            prefix = rounds(tr['trace_received'],tr['trace_crc_valid'],tr['trace_active'],len(truth),tag)
        results = {}
        for cap in CAPS:
            v = {m:record(prefix,cap,m,truth) for m in MODES}
            old = ref[i]['policies'][f'cap_{cap}']
            assert 26*v['packet']['attempts']==old['qam']
            assert v['packet']['accepted']==old['admit'] and v['packet']['raw_exact']==old['exact']
            results[str(cap)] = v
        rows.append(dict(case_index=i,snr=c['snr_db'],tag_hex=tag.hex(),caps=results))
    assert len(rows)==300
    case_path = RUN/'stage73_frame_cases.json'
    save(case_path, dict(plan_sha256=sha(PLAN),cases=rows))

    def aggregate(subset, caps):
        return {str(k):{m:stats([r['caps'][str(k)][m] for r in subset],m) for m in MODES} for k in caps}

    summary = dict(stage=73, plan_sha256=sha(PLAN),cases_sha256=sha(case_path),
                   pooled=aggregate(rows,CAPS),per_snr={str(s):aggregate([r for r in rows if r['snr']==s],(1,4,8,32))
                   for s in sorted({r['snr'] for r in rows})},case19_at_32=rows[19]['caps']['32'],
                   physical_metadata_tested=False, feedback_airtime_included=False, model_calls=0,
                   new_phy=False,paper_baseline_ready=False)
    save(RUN/'stage73_frame_summary.json',summary)
    print(json.dumps(summary['pooled']['32']))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    prepare() if parser.parse_args().prepare else run()
