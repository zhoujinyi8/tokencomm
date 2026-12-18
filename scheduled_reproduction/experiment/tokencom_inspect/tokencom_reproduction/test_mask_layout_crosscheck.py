"""Small synthetic checks for the NumPy layout cross-check. No full experiment."""
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

import crosscheck_mask_layout as check


class LayoutTest(unittest.TestCase):
    def test_crc_basis_and_last_input_bit(self):
        payload = np.zeros((2, 40), dtype=np.uint8)
        payload[1, -1] = 1
        remainder = check.crc(payload)
        self.assertFalse(remainder[0].any())
        self.assertEqual("".join(map(str, remainder[1])), "11000100001")
        # GF(2) superposition of independent columns.
        p = np.eye(40, dtype=np.uint8)
        np.testing.assert_array_equal(check.crc(np.ones(40, dtype=np.uint8)),
                                      np.bitwise_xor.reduce(check.crc(p), axis=0))

    def test_convolution_packet_reset_without_tail(self):
        words = np.zeros((1, 64, 51), dtype=np.uint8)
        words[0, 0, 0] = words[0, 1, -1] = 1
        stream = check.encode(words)
        self.assertEqual(stream.shape, (1, 64, 102))
        self.assertEqual(stream[0, 0, :8].tolist(), [1, 1, 0, 1, 1, 1, 0, 0])
        self.assertEqual(stream[0, 1, -4:].tolist(), [0, 0, 1, 1])
        self.assertFalse(stream[0, 2].any())

    def test_soft_decoder_uses_best_terminal_state(self):
        rng = np.random.default_rng(28)
        words = rng.integers(0, 2, size=(1, 64, 51), dtype=np.uint8)
        llr = 2.0*check.encode(words) - 1
        llr[0, 3, 12] *= -0.1
        np.testing.assert_array_equal(check.decode(llr), words)

    def test_exact_cross_packet_constellation(self):
        coded = np.zeros((1, 64, 102), dtype=np.uint8)
        coded[0, ::2, 100] = 1
        coded[0, 1::2, :2] = 1
        stream = check.map_symbols(coded, True)
        padded = check.map_symbols(coded, False)
        self.assertEqual(stream.shape, (1, 1632))
        self.assertEqual(padded.shape, (1, 1664))
        # For each pair of packets, 10 + 11 are the four bits of symbol 25.
        np.testing.assert_allclose(stream[0, 25::51]*np.sqrt(10), -3+3j, atol=1e-6)
        np.testing.assert_allclose(padded[0, 25::52]*np.sqrt(10), -1+1j, atol=1e-6)
        np.testing.assert_allclose(padded[0, 26::52]*np.sqrt(10), -1-1j, atol=1e-6)

    def test_separable_app_matches_full_constellation(self):
        labels = np.array(list(product((0, 1), repeat=4)))
        levels = (1-2*labels[:, :2])*(1+2*labels[:, 2:])
        points = (levels[:, 0] + 1j*levels[:, 1])/np.sqrt(10)
        received = np.full((1, 1632), -0.71+0.29j)
        scores = -abs(received[0, 0]-points)**2/0.25
        expected = [np.log(np.exp(scores[b == 1]).sum()/np.exp(scores[b == 0]).sum()) for b in labels.T]
        np.testing.assert_allclose(check.demap(received, 0.25, True)[0, 0, :4], expected, atol=2e-6)

    def test_demap_restores_packet_alignment(self):
        coded = np.random.default_rng(91).integers(0, 2, size=(1, 64, 102), dtype=np.uint8)
        for continuous in (True, False):
            syms = check.map_symbols(coded, continuous)
            np.testing.assert_array_equal(check.demap(syms, 0.2, continuous) > 0, coded)
            with self.assertRaisesRegex(ValueError, "received symbols"):
                check.demap(syms, 0.2, not continuous)

    def test_fixed_stride_and_image_permutation(self):
        fixed = check.packet_positions(12, False)
        self.assertEqual(fixed[3].tolist(), [3, 67, 131, 195])
        perm = np.random.default_rng(84_100_000_012).permutation(256)
        np.testing.assert_array_equal(check.packet_positions(12, True), perm[fixed])
        self.assertFalse(np.array_equal(check.packet_positions(13, True), perm[fixed]))

    def test_shared_flattened_noise_prefix(self):
        tx = np.arange(256, dtype="<i4")
        noise = np.arange(1664, dtype=np.float32).reshape(64, 26).astype(np.complex64) / 10000
        calls = []

        def record(values, variance, continuous):
            calls.append(values.copy())
            return np.zeros((len(values), 64, 102))

        with patch.object(check.original, "noise_for_image", return_value=noise) as source:
            with patch.object(check, "demap", side_effect=record):
                check.simulate(tx, 3, 8, 2)
        self.assertEqual(source.call_args.args[:3], (84_200_002_000, 3, 8))
        self.assertEqual(len(calls), 2)
        for k, size in enumerate((1664, 1632)):
            # Both layouts contain exactly the same additive offset at each symbol index.
            # Snap to nearest 4-PAM level, as all real offsets are below half a spacing.
            levels = check.LEVELS.astype(np.float64)
            nearest = levels[np.argmin(np.abs(calls[k].real[..., None]-levels), axis=-1)]
            for row in calls[k].real-nearest:
                np.testing.assert_allclose(row, noise.ravel()[:size].real, atol=1e-7)

    def test_noiseless_round_trip(self):
        tx = np.arange(256, dtype="<i4")*3
        result = check.simulate(tx, 0, 6, 0, noiseless=True)
        self.assertEqual(tuple(result), check.LAYOUTS)
        for decision in result.values():
            self.assertEqual(decision["bit_errors"], 0)
            for name in ("before_bits", "crc_bits", "oracle_bits"):
                self.assertEqual(decision[name], "0"*64)

    def test_packing_is_big_endian(self):
        errors = np.zeros(256, dtype=bool)
        errors[[0, 5, 255]] = True
        self.assertEqual(check.bitmap(errors), "84" + "0"*61 + "1")

    def test_frame_grid(self):
        rows = [dict(trial=t, image_index=i, snr_db=s, layout=name, bit_errors=0)
                for t, i, s, name in product(range(5), range(40), (6, 8), check.LAYOUTS)]
        self.assertEqual(len(check.index_rows(rows)), 1600)
        for bad in (rows[:-1], rows + [rows[0]], [dict(rows[0], bit_errors=True)]+rows[1:]):
            with self.assertRaises(ValueError):
                check.index_rows(bad)

    def test_compare_rejects_one_different_field(self):
        row = dict(rx_sha256="a"*64, crc_bits="b"*64, oracle_bits="c"*64, before_bits="d"*64,
                   bit_errors=13)
        check.compare(row, row.copy(), "test")
        for name in row:
            with self.assertRaisesRegex(ValueError, name):
                check.compare(row, dict(row, **{name: None}), "test")


    def test_joint_float32_app_decisions(self):
        bits = np.random.default_rng(504).integers(0, 2, size=(2, 64, 102), dtype=np.uint8)
        for continuous in (True, False):
            symbols = check.map_symbols(bits, continuous)
            diagnostics = check.aligned_llr(symbols, np.float32(0.2))
            self.assertEqual(diagnostics.dtype, np.float32)
            np.testing.assert_array_equal(diagnostics > 0, bits)
            np.testing.assert_allclose(diagnostics, check.demap(symbols, 0.2, continuous), rtol=2e-6, atol=2e-6)

    def test_signed_precision_controls_on_common_llrs(self):
        words = np.random.default_rng(7).integers(0, 2, size=(2, 64, 51), dtype=np.uint8)
        llr = (2*check.encode(words).astype(np.float32)-1)*np.float32(0.75)
        for precision in (np.float32, np.float64):
            np.testing.assert_array_equal(check.signed_decode(llr.astype(precision)), words)
        with self.assertRaisesRegex(ValueError, "LLR dtype"):
            check.signed_decode(llr.astype(np.float16))

    def test_candidate_cost_ordering(self):
        words = np.zeros((1, 64, 51), dtype=np.uint8)
        words[0, 1, -1] = 1
        llr = check.encode(words).astype(np.float32)*2-1
        costs = check.candidate_costs(llr[0, 0], words[0, 0], words[0, 1])
        for case in costs.values():
            self.assertEqual(case["independent"], -102)
            self.assertEqual(case["aligned"], -98)
            self.assertEqual(case["independent_minus_aligned"], -4)

    def test_full_precision_noiseless_agreement(self):
        src = np.arange(256, dtype="<i4")
        diagnostics = {}
        primary = check.simulate(src, 0, 8, 0, noiseless=True, diagnostic=diagnostics)
        self.assertEqual(diagnostics["cases"], [])
        self.assertEqual(diagnostics["aligned"], primary)

    def test_exceptions_require_matching_crc_positions_and_complete_coverage(self):
        coord = dict(layout="fixed_padded", trial=0, image_index=1, snr_db=8)
        positions = [0, 64, 128, 192]
        details = dict(coord, token_positions=positions, confirmed_crc_roundoff=True)
        fields = {"crc_bits": {"reference": "0"*64, "calculated": ("8"+"0"*15)*4}}
        bad = dict(coord, fields=fields)
        report = dict(complete=True, precision_aligned_all_passed=True, layout_differences=[bad],
                      archive_differences=[], numeric_diagnostics=[details])
        self.assertTrue(check.roundoff_only(report))
        for alteration in (dict(complete=False), dict(precision_aligned_all_passed=False),
                           dict(numeric_diagnostics=[]),
                           dict(numeric_diagnostics=[dict(details, confirmed_crc_roundoff=False)]),
                           dict(numeric_diagnostics=[dict(details, token_positions=positions[:-1])]),
                           dict(layout_differences=[dict(bad, fields={"before_bits": {}})])):
            self.assertFalse(check.roundoff_only(dict(report, **alteration)))

    def test_strict_mode_rejects_even_confirmed_differences(self):
        import io
        from contextlib import redirect_stdout
        report = dict(archive_matched_frames=1, archive_checked_frames=1, verified_layout_rows=3,
                      checked_layout_rows=4, aligned_matched_rows=4, all_checks_passed=False,
                      mismatch_counts={"crc_bits": 1}, confirmed_crc_roundoff=True)
        args = ["crosscheck", "--rows", "fake"]
        with patch.object(check, "audit", return_value=report), redirect_stdout(io.StringIO()):
            with patch("sys.argv", args), self.assertRaisesRegex(SystemExit, "Strict comparison"):
                check.main()
            with patch("sys.argv", args + ["--allow-confirmed-crc-roundoff"]):
                check.main()
                report["confirmed_crc_roundoff"] = False
                with self.assertRaisesRegex(SystemExit, "Strict comparison"):
                    check.main()


if __name__ == "__main__":
    unittest.main()
