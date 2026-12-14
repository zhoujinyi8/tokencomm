"""Pure, deterministic contract checks for selective protection. No images or weights."""
import hashlib
import json
from pathlib import Path

import numpy as np

from cheng_stream_container import pack
from replay_stage70_headers import crc_stops, errors, packet_mask


def verify():
    checked = []
    valid = np.zeros((32, 4), dtype=bool)
    active = np.ones_like(valid)
    valid[[0, 1, 4, 31], [0, 1, 1, 2]] = True
    attempts, accepted = crc_stops(active, valid)
    assert attempts.tolist() == [1, 2, 32, 32]
    assert accepted.tolist() == [True, True, True, False]
    checked.append('First success and last-attempt success remain distinct from censoring')
    active[1, 0] = False
    valid[1, 0] = True
    assert crc_stops(active, valid)[0][0] == 1
    checked.append('An inactive observation after a stop has no effect')
    for j in (0, 2):
        broken = active.copy()
        broken[j, 2] = False
        try:
            crc_stops(broken, valid)
        except ValueError:
            checked.append('Missing initial attempt rejected' if j == 0 else 'Observation gap before CRC success rejected')
        else:
            raise AssertionError('Truncated active history accepted')

    def sample(y):
        return pack('cheng2020-anchor', 1, 256, 256, (4, 4), [bytes(y), bytes(8)])

    for y in (21, 22):
        blob = sample(y)
        count = (len(blob) + 4)//5
        z = set(np.flatnonzero(packet_mask('header_z', blob, count)))
        first = set(np.flatnonzero(packet_mask('header_front', blob, count)))
        head = set(range(7))
        expect = head | {(j+34+y)//5 for j in range(8)}
        assert z == expect and first == set(range(len(z)))
        checked.append('Aligned z packet start' if y == 21 else 'Shared y/z boundary packet included')
    assert not packet_mask('single', None, count).any() and packet_mask('full_crc', None, count).all()
    checked.append('Single-pass and full-protection masks bracket selective replay')
    assert np.flatnonzero(packet_mask('header_z', b'bad', count)).tolist() == list(range(7))
    assert np.flatnonzero(packet_mask('header_front', b'bad', count)).tolist() == list(range(7))
    checked.append('Unreadable received lengths never trigger a truth-driven retransmission')
    damaged = bytearray(blob)
    damaged[33] ^= 1
    damaged[34] ^= 0x81
    damaged[-1] ^= 0xff
    diff = errors(blob, damaged)
    assert [diff[n + '_bit_errors'] for n in ('header','y','z','body')] == [1, 2, 8, 10]
    assert diff['body_bits'] == 8*(len(blob)-34)
    checked.append('Do not count header or packet padding as entropy payload')
    return dict(passed=len(checked), failed=0, checks=checked, no_model_inference=True, no_new_phy=True,
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


if __name__ == '__main__':
    value = verify()
    path = Path(__file__).resolve().parent / 'runs' / 'stage70_contracts.json'
    encoded = (json.dumps(value, indent=2) + '\n').encode()
    if path.exists():
        assert path.read_bytes() == encoded
    else:
        path.write_bytes(encoded)
    print(encoded.decode())
