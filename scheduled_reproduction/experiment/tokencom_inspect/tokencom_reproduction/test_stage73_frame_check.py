"""Contracts for frame metadata, correction radius and trace-prefix boundaries."""
import unittest

import numpy as np

from cheng_byte_transport import byte_packets
from cheng_stream_container import pack
from stage73_frame_check import checksum, metadata, receive, rounds


def sample(n):
    return pack('cheng2020-anchor',1,256,256,(4,4),[bytes([23])*(n-35),b'x'])


def corrupt(blob, changes):
    out = bytearray(blob)
    for offset,mask in changes:
        out[offset] ^= mask
    return bytes(out)


class FrameCheck(unittest.TestCase):
    def test_known_crc_and_geometry(self):
        self.assertEqual(checksum(b'123456789').hex(),'cbf43926')
        malformed = bytes(40)
        self.assertIsNone(receive(malformed,metadata(malformed)))

    def test_crc_only(self):
        src = sample(73)
        self.assertEqual(receive(src,checksum(src)),src)
        self.assertIsNone(receive(corrupt(src,[(50,1)]),checksum(src)))
        self.assertIsNone(receive(src,b''))

    def test_all_packet_pairs_and_padding(self):
        for n in range(60,65):
            src = sample(n)
            tag = metadata(src)
            self.assertEqual(receive(src,tag),src)
            for p in range(0,n,5):
                one = corrupt(src,[(p,235)])
                self.assertEqual(receive(one,tag),src)
                for q in range(p+5,n,5):
                    # Equal errors cancel in the first parity row.
                    self.assertEqual(receive(corrupt(one,[(q,235)]),tag),src)

    def test_disjoint_lanes(self):
        src = sample(418)
        data = corrupt(src,[(10,255),(11,62),(104,11),(103,25)])
        self.assertEqual(receive(data,metadata(src)),src)

    def test_beyond_radius_and_bad_metadata(self):
        src = sample(120)
        tag = metadata(src)
        self.assertIsNone(receive(corrupt(src,[(35,5),(62,4),(109,17)]),tag))
        for j in range(len(tag)):
            self.assertIsNone(receive(src,corrupt(tag,[(j,1)])))

    def test_last_field_coordinate(self):
        src = sample(1275)
        self.assertEqual(receive(corrupt(src,[(4,38),(1274,99)]),metadata(src)),src)
        with self.assertRaises(ValueError):
            metadata(sample(1276))

    def test_no_post_ack_read_and_missing_prefix_rejected(self):
        src = sample(73)
        rx = byte_packets(src)[None,:,:]
        ack = np.ones(rx.shape[:2],dtype=bool)
        prefix = rounds(rx,ack,ack,len(src),metadata(src))
        self.assertEqual(len(prefix),1)
        self.assertEqual(prefix[0][0],len(rx[0]))
        with self.assertRaises(ValueError):
            rounds(rx,ack,~ack,len(src),metadata(src))


if __name__=='__main__':
    unittest.main()
