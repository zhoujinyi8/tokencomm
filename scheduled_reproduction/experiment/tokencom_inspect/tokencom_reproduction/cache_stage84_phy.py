"""Stage 84. One fixed 1,664-symbol Sionna transmission per image and SNR.

Run from the Python environment for stage 61. No image or generation model is
loaded. Old controls and noiseless packets are separate from the new sample.
The CLI verifies the two controls before preparing or resuming any transmission.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time

import numpy as np

from packet_arq_accounting import packet_noise
from randomized_packetization import restore_reception

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs"
DEST = RUN / "stage84_phy"
SNR_INDEX = {6: 0, 8: 4}
PERM_BASE = 84_100_000_000
NOISE_BASE = 84_000_000_000
N = 40
IMAGES = RUN / "stage84_images.json"
TOKENS = RUN / "stage84_tokens.npz"
LOCK = RUN / "stage84_phy_lock.json"
SUMMARY = RUN / "stage84_phy.json"
OLD_PERM = 202611260
OLD_NOISE = 2026112700
OLD_AUDIT = "26cb75b9e3bb79a56ec3148a5184bdc4a884f039a77e85dcec31d3bb8583c76b"
HELPERS = {
    "smoke_stage25_sionna_link.py": "82b6cb1ae92020aea6ebbccdb59f487890ec4fa87808dc1aeaf92f4ff2592167",
    "packet_arq_accounting.py": "c271898601e187ca8d249caf4bdf359514fd9a46939c59815d0a1be8e53af391",
    "randomized_packetization.py": "1c64f425c6325f7b9c4a24cf4af839f694cdda163e3f7a532883834618312f5f",
}
VERSIONS = {"tensorflow": "2.15.1", "sionna": "0.19.2", "numpy": "1.26.4"}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    return sha(path.read_bytes())


def publish(path, obj):
    payload = (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()
    if not path.exists():
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        with tmp.open("xb") as f:
            f.write(payload)
        tmp.rename(path)
    check(path.read_bytes() == payload, "saved record changed " + path.name)
    return sha(payload)


def bitmap(bits):
    check(bits.shape == (256,) and bits.dtype == np.bool_, "invalid bit map")
    return np.packbits(bits, bitorder="big").tobytes().hex()


def validate_ids(x):
    check(x.shape == (256,) and x.dtype == np.dtype("<i4") and 0 <= x.min() and x.max() < 1024, "invalid ID vector")


def layout(seed):
    p = np.random.Generator(np.random.PCG64(seed)).permutation(256)
    return p, np.argsort(p)


def noise_for_image(base, image, db, variance):
    # Preserve the original 10-image helper's domain. A whole block moves
    # the base by 10 * 10**6, exactly continuing its image-index convention.
    block, local = divmod(image, 10)
    return packet_noise(base + block * 10_000_000, local, 0, SNR_INDEX[db], np.arange(64), 1, float(variance))


class Link:
    def __init__(self):
        for name, value in HELPERS.items():
            check(file_sha(ROOT / name) == value, "unexpected helper " + name)
        from smoke_stage25_sionna_link import (tf, CRCEncoder, CRCDecoder, ConvEncoder,
                                               ViterbiDecoder, Mapper, Demapper)
        versions = dict(tensorflow=tf.__version__, sionna=importlib.metadata.version("sionna"), numpy=np.__version__)
        check(versions == VERSIONS, "wrong PHY environment")
        self.tf = tf
        self.crc = CRCEncoder("CRC11")
        self.verify_crc = CRCDecoder(self.crc)
        self.encoder = ConvEncoder(gen_poly=["101", "111"])
        self.decoder = ViterbiDecoder(encoder=self.encoder)
        self.mapper = Mapper("qam", num_bits_per_symbol=4)
        self.demapper = Demapper(demapping_method="app", constellation_type="qam", num_bits_per_symbol=4)

    def receive(self, tx, i, db, permutation_base=PERM_BASE, noise_base=NOISE_BASE, noiseless=False):
        validate_ids(tx)
        check(0 <= i < N and db in SNR_INDEX, "image or SNR")
        tf = self.tf
        p, inverse = layout(permutation_base+i)
        sent = tx[p].reshape(4, 64).T
        bits = ((sent[..., None] >> np.arange(9, -1, -1)) & 1).astype(np.float32).reshape(64, 40)
        coded = self.encoder(self.crc(tf.convert_to_tensor(bits)))
        check(tuple(coded.shape) == (64, 102), "code length")
        symbols = self.mapper(tf.pad(coded, [[0, 0], [0, 2]]))
        check(tuple(symbols.shape) == (64, 26), "wire budget")
        variance = np.float32(10**(-db/10))
        noise = (np.zeros((64, 26), dtype=np.complex64) if noiseless else
                 noise_for_image(noise_base, i, db, variance))
        llr = self.demapper((symbols+tf.convert_to_tensor(noise), variance))
        decoded, crc_ok = self.verify_crc(self.decoder(llr[..., :102]))
        raw = np.rint(decoded.numpy()).astype(np.int32).reshape(64, 4, 10)
        check(np.isin(raw, [0, 1]).all(), "hard-decision payload")
        packets = (raw * (1 << np.arange(9, -1, -1))).sum(axis=-1).astype("<i4")
        valid = crc_ok.numpy().reshape(64).astype(bool)
        oracle = np.any(packets != sent, axis=1)
        rx, om, cm = restore_reception(packets.T.reshape(256), oracle, ~valid, inverse)
        arrays = dict(transmitted=tx, received=rx, oracle_token_mask=om, crc_token_mask=cm)
        check(np.array_equal(rx[p].reshape(4, 64).T, packets), "packet inversion")
        check(np.array_equal(cm[p], np.tile(~valid, 4)), "CRC inversion")
        check(np.array_equal(om[p], np.tile(oracle, 4)), "oracle inversion")
        validate_ids(rx)
        return arrays


def historical(link):
    audit = RUN / "stage61_matched_padded_input_audit.json"
    check(file_sha(audit) == OLD_AUDIT, "archived audit")
    checks = []
    for db, si in SNR_INDEX.items():
        path = RUN / "stage61_matched_padded_inputs" / f"snr{si}_image00_trial0.npz"
        pin = json.loads(audit.read_bytes())["case_sha256"][path.name]
        check(file_sha(path) == pin, "historical input changed")
        with np.load(path, allow_pickle=False) as old:
            tx = old["transmitted"].astype("<i4", copy=False)
            clean = link.receive(tx, 0, db, OLD_PERM, OLD_NOISE, noiseless=True)
            check(np.array_equal(clean["received"], tx) and not clean["crc_token_mask"].any()
                  and not clean["oracle_token_mask"].any(), "noiseless loop")
            replay = link.receive(tx, 0, db, OLD_PERM, OLD_NOISE)
            for k, v in replay.items():
                check(np.array_equal(old[k], v), f"stage61 replay {db} dB {k}")
            checks.append(dict(snr_db=db, stage61_phy_sha256=pin, noiseless_id_matches=256, replay_id_matches=256,
                               crc_matches=256, oracle_matches=256, before=int(np.count_nonzero(replay["received"] != tx))))
            print("Stage61 verified", checks[-1], flush=True)
    return checks


def inputs():
    raw = IMAGES.read_bytes()
    doc = json.loads(raw)
    check(file_sha(TOKENS) == doc["tokens_sha256"], "input archive digest")
    with np.load(TOKENS, allow_pickle=False) as data:
        x = data["tokens"]
    rows = doc["rows"]
    check(x.shape == (N, 256) and len(rows) == N, "input grid")
    for field in ("source_index", "image_sha256", "pixel_sha256"):
        check(len({r[field] for r in rows}) == N, "reused input " + field)
    for i, (r, tx) in enumerate(zip(rows, x)):
        validate_ids(tx)
        check(r["image_index"] == i and r["ids_sha256"] == sha(tx.tobytes()), "input identity")
    return sha(raw), doc["tokens_sha256"], rows, x


def protocol():
    return dict(images=N, snr_db=list(SNR_INDEX), trials=[0], single_pass=True, snr_indices=list(SNR_INDEX.values()),
                packets=64, tokens_per_packet=4, payload_bits=40, crc="CRC11", convolution=["101", "111"],
                termination=False, coded_bits=102, padding_bits=2, modulation="16-QAM", demapping="APP",
                noise="complex AWGN, component variance = 10**(-snr_db/10)/2", channel_symbols_per_packet=26,
                forward_symbols_per_frame=1664, permutation="PCG64(perm_base + image_index), tx[p].reshape(4, 64).T",
                perm_base=PERM_BASE, noise_base=NOISE_BASE, packet_seed="base + 10**6*image + 10**4*snr_index + 100*packet + 1",
                bitmap="MSB first, 256 positions in source order", label_airtime_included=False,
                feedback_included=False, header_included=False)


def pack(path, values):
    if not path.exists():
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        with tmp.open("xb") as f:
            np.savez_compressed(f, **values)
        tmp.rename(path)
    with np.load(path, allow_pickle=False) as check_file:
        check(set(check_file.files) == set(values), "archive fields")
        for k, v in values.items():
            check(check_file[k].dtype == v.dtype and np.array_equal(check_file[k], v), "stale input " + path.name)
    return file_sha(path)


def summarize(image, db, values, pin):
    tx, rx = values["transmitted"], values["received"]
    cm, om = values["crc_token_mask"], values["oracle_token_mask"]
    errors = tx != rx
    i = image["image_index"]
    p, _ = layout(PERM_BASE+i)
    return dict(stem=f"im{i:02d}_db{db}", image_index=i, snr_db=db, trial=0, image_sha256=image["image_sha256"],
                phy_sha256=pin, tx_sha256=sha(tx.tobytes()), rx_sha256=sha(rx.tobytes()),
                perm_sha256=sha(p.astype("<i8").tobytes()), before=int(errors.sum()),
                before_bits=bitmap(errors), crc_bits=bitmap(cm), oracle_bits=bitmap(om),
                crc_masked=int(cm.sum()), oracle_masked=int(om.sum()), crc_missed=int((errors & ~cm).sum()),
                symbols=1664)


def run(link, references):
    image_hash, token_hash, images, transmitted = inputs()
    if isinstance(link, Link):
        backend, versions, helpers = "sionna", VERSIONS, HELPERS
    else:
        from reference_stage84_phy import Reference
        check(type(link) is Reference and np.__version__ == VERSIONS["numpy"], "reference engine")
        backend, versions = "numpy_reference", {"numpy": np.__version__}
        helpers = dict(HELPERS)
        helpers["reference_stage84_phy.py"] = file_sha(ROOT/"reference_stage84_phy.py")
    identity = dict(stage=84, images_sha256=image_hash, tokens_sha256=token_hash, protocol=protocol(),
                    backend=backend, versions=versions, source_sha256=helpers, runner_sha256=file_sha(Path(__file__)),
                    stage61_audit_sha256=OLD_AUDIT, controls=references)
    lock = publish(LOCK, identity)
    DEST.mkdir(exist_ok=True)
    rows = []
    for i, image in enumerate(images):
        for db in SNR_INDEX:
            path = DEST / f"im{i:02d}_db{db}.npz"
            values = link.receive(transmitted[i], i, db)
            row = summarize(image, db, values, pack(path, values))
            rows.append(row)
            print("Verified", row["stem"], "errors", row["before"], "CRC positions", row["crc_masked"], flush=True)
    check({p.stem for p in DEST.glob("*.npz")} == {r["stem"] for r in rows}, "unexpected case")
    check(image_hash == file_sha(IMAGES) and token_hash == file_sha(TOKENS) and file_sha(LOCK) == lock, "source changed")
    totals = dict(frames=len(rows), packets=64*len(rows), symbols=1664*len(rows), transmitted_ids=256*len(rows))
    doc = dict(**identity, phy_lock_sha256=lock, rows=rows, complete=True, all_checks_passed=True, totals=totals)
    digest = publish(SUMMARY, doc)
    print("Verified", totals, "summary", digest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="Only verify stage61 and noiseless controls.")
    mode.add_argument("--run", action="store_true", help="Verify controls and execute or replay all new frames.")
    parser.add_argument("--numpy", action="store_true", help="Independent matched NumPy packet implementation.")
    args = parser.parse_args()
    start = time.monotonic()
    if args.numpy:
        from reference_stage84_phy import Reference
        phy = Reference()
    else:
        phy = Link()
    controls = historical(phy)
    if args.run:
        run(phy, controls)
    print("Elapsed seconds", round(time.monotonic() - start, 3), flush=True)
