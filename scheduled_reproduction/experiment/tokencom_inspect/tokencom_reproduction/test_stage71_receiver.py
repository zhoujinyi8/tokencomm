"""Lightweight paired-receiver checks. No model files or cached study data required."""
from audit_stage71_receiver import paired_stats, summarize_group, classify_damage
from cheng_stream_container import pack


def verify():
    checks = []

    def rejects(rows, label):
        try:
            summarize_group(rows)
        except ValueError:
            checks.append(label)
        else:
            raise AssertionError(label)

    rows = [dict(image_index=i // 5, trial=i % 5, snr_db=7., outcome="boundary_eof", psnr_db=None)
            for i in range(50)]
    assert summarize_group(rows)["conditional_mean_psnr_db"] is None
    checks.append("no score in an empty decoded subset")
    first = dict(outcome="decoded_finite", pixel_sha256="a", psnr_db=18.)
    second = dict(outcome="decoded_finite", pixel_sha256="b", psnr_db=22.)
    failed = dict(outcome="boundary_eof", psnr_db=None)
    rows[0].update(first)
    rows[1].update(second)
    summary = summarize_group(rows)
    assert summary["decoded"] == 2 and summary["erasures"] == 48
    assert summary["conditional_mean_psnr_db"] == 20. and summary["whole_group_mean_psnr_db"] is None
    checks.append("two scores conditional on success, all fifty receptions retained")
    rejects(rows[:-1] + [rows[0]], "duplicate coordinate refused")
    rejects(rows[:-1] + [dict(rows[-1], trial=9)], "out-of-plan trial refused")
    rejects(rows[:-1] + [dict(rows[-1], snr_db=6.)], "mixed SNR refused")
    rejects(rows[:-1] + [dict(rows[-1], psnr_db=0.)], "erasure score refused")
    rejects(rows[:-1] + [dict(rows[-1], outcome="setup_failed")], "setup failure cannot count as an erasure")
    rejects(rows[:-1] + [dict(rows[-1], outcome="decoded_finite", psnr_db=float("nan"))], "NaN score refused")
    pair = paired_stats([(first, second), (first, first), (failed, failed), (failed, second), (first, failed)])
    assert pair["outcomes"] == {"pixels_changed": 1, "pixels_exact": 1, "status_changed": 2, "same_erasure": 1}
    assert pair["paired_mean_absolute_psnr_delta_db"] == 2 and pair["first_only_finite"] == pair["second_only_finite"] == 1
    checks.append("jointly finite PSNR and paired erasures kept separate")
    blob = pack("cheng2020-anchor", 1, 256, 256, (4, 4), [bytes(8), bytes(8)])
    assert classify_damage(blob, blob) == ("exact", [0, 0])
    for change, label, bits in [([0], "header_changed", None), ([34], "y_only", [2, 0]),
                                ([42], "z_only", [0, 2]), ([34, 42], "both", [2, 2])]:
        altered = bytearray(blob)
        for pos in change:
            altered[pos] ^= 3
        assert classify_damage(bytes(altered), blob) == (label, bits)
    checks.append("received header and entropy substreams classified independently")
    return dict(passed=len(checks), failed=0, checks=checks)


if __name__ == "__main__":
    print(verify())
