"""Independent NumPy audit of TokCom interleaving and QAM packing.

Use --smoke for a small frozen-channel check. Use --rows to compare a complete
set of 400 x 4 public decisions. Only the original token source and noise
generation helpers from stages 84/85 are shared with the simulation.
Uses polynomial-remainder basis vectors, an explicit convolutional trellis,
separable real-axis APP likelihoods and a maximum-score soft decoder.
No neural models or TensorFlow are required.
"""
import argparse
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path

import numpy as np

import cache_stage84_phy as original
from cache_stage85_phy import noise_base

LAYOUTS = ("shuffled_padded", "fixed_padded", "shuffled_continuous", "fixed_continuous")
PINS = {
    "stage84_tokens.npz": "065c21664401a92b976ffd1d86d4502b6f56c7c991fd8a8b37620a98a45a0f62",
    "stage84_phy.json": "dc03f27003a768d93d7ee8f0b623c52f9d91f5396357653d5660a0484f1398c8",
    "stage85_phy.json": "4eec927b3e658a3cba80ecb09c9fadca1dc4d55e76263e8cd767fdd4f5a15f28",
}
CHECKS = ("rx_sha256", "crc_bits", "oracle_bits", "before_bits", "bit_errors")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def remainder(x):
    # CRC11 = x^11 + x^10 + x^9 + x^5 + 1. One-hot payload, 11 appended zeroes.
    while x.bit_length() > 11:
        x ^= 0xE21 << (x.bit_length()-12)
    return x


CRC_BASIS = np.array([remainder(1 << j) for j in range(50, 10, -1)], dtype=np.uint16)
# State index = previous input + 2 * next-to-previous input.
# A 3-bit address contains the current bit and the previous two inputs.
ENCODE = np.array([[(v & g).bit_count() % 2 for g in (5, 7)] for v in range(8)], dtype=np.uint8)
LEVELS = np.array([1, 3, -1, -3], dtype=np.float32) / np.sqrt(np.float32(10))


def crc(payload):
    check(payload.shape[-1] == 40, "payload width")
    parity = np.bitwise_xor.reduce(payload * CRC_BASIS, axis=-1)
    return ((parity[..., None] >> np.arange(10, -1, -1)) & 1).astype(np.uint8)


def encode(words):
    # Matrix address [input(t), input(t-1), input(t-2)].
    check(words.shape[-1] == 51, "convolution width")
    address = words.astype(np.uint8)*4
    address[..., 1:] |= 2*words[..., :-1]
    address[..., 2:] |= words[..., :-2]
    return ENCODE[address].reshape(-1, 64, 102)


def map_symbols(encoded, continuous):
    check(encoded.shape[1:] == (64, 102), "wire code dimensions")
    if continuous:
        # Pair packets before grouping to retain both halves of each boundary symbol.
        groups = encoded.reshape(-1, 32, 51, 4)
    else:
        groups = np.zeros((len(encoded), 64, 26, 4), dtype=np.uint8)
        groups.reshape(-1, 64, 104)[:, :, :102] = encoded
    points = LEVELS[groups[..., :2]*2 + groups[..., 2:]]
    return (points[..., 0] + 1j*points[..., 1]).reshape(len(encoded), -1)


def demap(symbols, variance, continuous):
    check(symbols.shape[1:] == ((1632,) if continuous else (1664,)), "received symbols")
    check(variance > 0 and np.isfinite(variance), "variance")
    # Square QAM factors into two independent four-level alphabets. The
    # orthogonal component cancels in each log-posterior likelihood ratio.
    axes = np.stack((symbols.real, symbols.imag), axis=-1).astype(np.float64)
    pos1, pos3, neg1, neg3 = (-(axes-v)**2 / float(variance) for v in LEVELS)
    sign = np.logaddexp(neg1, neg3) - np.logaddexp(pos1, pos3)
    magnitude = np.logaddexp(pos3, neg3) - np.logaddexp(pos1, neg1)
    stream = np.concatenate((sign, magnitude), axis=-1)
    # Undo modulation alignment before any decoding. No trellis crosses packets.
    return stream.reshape(len(symbols), 64, -1)[:, :, :102]


def decode(llr):
    check(llr.shape[1:] == (64, 102), "soft-code width")
    pairs = llr.reshape(-1, 51, 2)
    scores = np.full((len(pairs), 4), -np.inf, dtype=np.float64)
    scores[:, 0] = 0.0
    # Each new state admits two predecessors, different only in their older bit.
    states = np.arange(4)
    old = (states[:, None] >> 1) + np.array([0, 2])
    addresses = 4*(states[:, None] & 1) + (states[:, None] >> 1)*2 + (old >> 1)
    branches = ENCODE[addresses]
    parents = np.empty((51, len(pairs), 4), dtype=np.uint8)
    for j in range(51):
        paths = (scores[:, old] + pairs[:, j, 0, None, None]*branches[..., 0]
                 + pairs[:, j, 1, None, None]*branches[..., 1])
        bigger = paths[:, :, 1] > paths[:, :, 0]
        parents[j] = (states >> 1) + 2*bigger
        scores = np.maximum(paths[:, :, 0], paths[:, :, 1])
    # No terminating bits. Ties are ordered by most recent bit then prior bit.
    order = np.array([0, 2, 1, 3])
    state = order[np.argmax(scores[:, order], axis=1)]
    words = np.empty((len(pairs), 51), dtype=np.uint8)
    ids = np.arange(len(pairs))
    for j in range(50, -1, -1):
        words[:, j] = state & 1
        state = parents[j, ids, state]
    return words.reshape(-1, 64, 51)


def aligned_llr(symbols, variance):
    """Diagnostic only. Joint 16-point APP in float32, retaining frame order."""
    labels = np.asarray(list(product((0, 1), repeat=4)), dtype=np.uint8)
    coords = LEVELS[2*labels[:, :2] + labels[:, 2:]]
    constellation = coords[:, 0] + 1j*coords[:, 1]
    metrics = -np.square(np.abs(symbols[..., None]-constellation)) / np.float32(variance)
    soft = []
    for bit in labels.T:
        one = np.logaddexp.reduce(metrics[..., bit == 1], axis=-1)
        zero = np.logaddexp.reduce(metrics[..., bit == 0], axis=-1)
        soft.append(one-zero)
    return np.stack(soft, axis=-1).reshape(len(symbols), 64, -1)[:, :, :102]


def signed_decode(llr):
    """Separate signed-cost diagnostic. Keep input precision throughout."""
    check(llr.dtype in (np.float32, np.float64) and llr.shape[1:] == (64, 102), "LLR dtype and shape")
    soft = llr.reshape(-1, 51, 2)
    cost = np.full((len(soft), 4), np.inf, dtype=llr.dtype)
    cost[:, 0] = 0
    states = np.arange(4)
    low = states >> 1
    addresses = 4*(states & 1) + 2*low
    signs = 1-2*ENCODE.astype(llr.dtype)
    history = np.empty((51, len(soft), 4), dtype=np.uint8)
    for step in range(51):
        metrics = soft[:, step, None, :]*signs[None, addresses]
        signed = metrics[..., 0] + metrics[..., 1]
        # Flipping the oldest input bit reverses both emitted bits.
        first = cost[:, low] + signed
        second = cost[:, low+2] - signed
        history[step] = low + 2*(first > second)
        cost = np.minimum(first, second)
    order = np.array([0, 2, 1, 3])
    best = order[np.argmin(cost[:, order], axis=1)]
    output = np.empty((len(soft), 51), dtype=np.uint8)
    for step in range(50, -1, -1):
        output[:, step] = best & 1
        best = history[step, np.arange(len(soft)), best]
    return output.reshape(-1, 64, 51)


def candidate_costs(llr, primary, aligned):
    """Evaluate two decoded candidates under the *same* quantized likelihoods."""
    words = np.tile(np.stack((primary, aligned)), (32, 1))
    bits = encode(words).reshape(64, 102)[:2]
    costs = {}
    for dtype in (np.float32, np.float64):
        terms = ((1-2*bits.astype(dtype))*llr.astype(dtype)).reshape(2, 51, 2)
        path = np.cumsum(terms[:, :, 0]+terms[:, :, 1], axis=1, dtype=dtype)[:, -1]
        costs[np.dtype(dtype).name] = dict(independent=float(path[0]), aligned=float(path[1]),
                                          independent_minus_aligned=float(path[0]-path[1]))
    return costs


def explain(primary, aligned, llr32, positions, passed):
    """Only classify a reversal if signed arithmetic at both precisions reproduces it."""
    if np.array_equal(primary, aligned):
        return []
    wide = signed_decode(llr32.astype(np.float64))
    details = []
    for k, p in np.argwhere((primary != aligned).any(axis=-1)):
        a, b = primary[k, p], aligned[k, p]
        costs = candidate_costs(llr32[k, p], a, b)
        delta32 = costs["float32"]["independent_minus_aligned"]
        delta64 = costs["float64"]["independent_minus_aligned"]
        changed = np.flatnonzero(a != b).tolist()
        reversal = (min(changed) >= 40 and delta64 < 0 < delta32 and np.array_equal(a, wide[k, p])
                    and passed[0][k, p] != passed[1][k, p])
        details.append(dict(layout=LAYOUTS[k], packet_index=int(p), token_positions=positions[k % 2, p].tolist(),
                            differing_word_bits=changed, independent_crc_rejected=bool(passed[0][k, p]),
                            aligned_crc_rejected=bool(passed[1][k, p]), same_llr_costs=costs,
                            confirmed_crc_roundoff=bool(reversal)))
    return details


def bitmap(arr):
    return np.packbits(arr, bitorder="big").tobytes().hex()


def packet_positions(image, shuffled):
    # A packet holds four positions separated by 64 in the chosen image order.
    order = np.arange(256)
    if shuffled:
        order = np.random.Generator(np.random.PCG64(original.PERM_BASE+image)).permutation(order)
    return order[np.arange(64)[:, None] + np.arange(4)*64]


def simulate(tx, image, db, trial, noiseless=False, diagnostic=None):
    """Compute four treatments with one shared realization per physical reception."""
    check(tx.shape == (256,) and tx.dtype == np.dtype("<i4") and 0 <= tx.min() and tx.max() < 1024, "IDs")
    check(0 <= image < 40 and db in (6, 8) and trial in range(5), "coordinates")
    variance = np.float32(10.0**(-db/10.0))
    base = noise_base(trial) if trial else original.NOISE_BASE
    noise = (np.zeros(1664, dtype=np.complex64) if noiseless else
             original.noise_for_image(base, image, db, variance).ravel(order="C"))
    check(noise.shape == (1664,), "noise")
    positions = np.stack((packet_positions(image, True), packet_positions(image, False)))
    packets = tx[positions]
    payload = ((packets[..., None] >> np.arange(9, -1, -1)) & 1).astype(np.uint8).reshape(2, 64, 40)
    coded = encode(np.concatenate((payload, crc(payload)), axis=2))
    soft, joint = [], []
    for continuous in (False, True):
        syms = map_symbols(coded, continuous)
        observed = syms + noise[:syms.shape[1]]
        soft.append(demap(observed, variance, continuous))
        if diagnostic is not None:
            joint.append(aligned_llr(observed, variance))
    received = decode(np.concatenate(soft, axis=0))
    primary = decisions(received, tx, positions, packets, payload, noiseless)
    if diagnostic is not None:
        llr32 = np.concatenate(joint, axis=0)
        aligned = signed_decode(llr32)
        diagnostic["aligned"] = decisions(aligned, tx, positions, packets, payload, noiseless)
        rejected = [(crc(w[..., :40]) != w[..., 40:]).any(axis=-1) for w in (received, aligned)]
        diagnostic["cases"] = explain(received, aligned, llr32, positions, rejected)
    return primary


def decisions(received, tx, positions, packets, payload, noiseless):
    data = received[:, :, :40]
    rejected = (received[:, :, 40:] != crc(data)).any(axis=-1)
    ids = (data.reshape(4, 64, 4, 10) @ (1 << np.arange(9, -1, -1))).astype("<i4")
    result = {}
    for k, name in enumerate(LAYOUTS):
        ix = positions[k % 2]
        damaged = (ids[k] != packets[k % 2]).any(axis=1)
        rx = np.empty_like(tx)
        crc_mask = np.empty(256, dtype=bool)
        oracle_mask = np.empty_like(crc_mask)
        rx[ix] = ids[k]
        crc_mask[ix] = rejected[k, :, None]
        oracle_mask[ix] = damaged[:, None]
        flips = int(np.count_nonzero(data[k] ^ payload[k % 2]))
        if noiseless:
            check(np.array_equal(rx, tx) and not (oracle_mask | crc_mask).any() and not flips,
                  "noiseless " + name)
        result[name] = dict(rx_sha256=sha256(rx.tobytes()).hexdigest(), crc_bits=bitmap(crc_mask),
                            oracle_bits=bitmap(oracle_mask), before_bits=bitmap(rx != tx), bit_errors=flips)
    return result

def load_reference(folder):
    def pinned(name):
        raw = (folder/name).read_bytes()
        check(sha256(raw).hexdigest() == PINS[name], "source changed " + name)
        return raw
    with np.load(BytesIO(pinned("stage84_tokens.npz")), allow_pickle=False) as archive:
        tx = archive["tokens"]
    check(tx.shape == (40, 256), "source shape")
    frozen = {}
    for stage in (84, 85):
        for row in json.loads(pinned(f"stage{stage}_phy.json"))["rows"]:
            coord = row["trial"], row["image_index"], row["snr_db"]
            check(coord not in frozen and sha256(tx[coord[1]].tobytes()).hexdigest() == row["tx_sha256"],
                  "duplicate or incorrect baseline " + str(coord))
            frozen[coord] = row
    check(set(frozen) == set(product(range(5), range(40), (6, 8))), "baseline coverage")
    return tx, frozen


def index_rows(rows):
    indexed = {}
    for row in rows:
        coord = row["trial"], row["image_index"], row["snr_db"], row["layout"]
        check(all(type(v) is int for v in coord[:3]) and type(row["bit_errors"]) is int
              and 0 <= row["bit_errors"] <= 2560, "invalid row")
        check(coord not in indexed, "duplicate layout coordinate " + str(coord))
        indexed[coord] = row
    check(set(indexed) == set(product(range(5), range(40), (6, 8), LAYOUTS)), "layout coverage")
    return indexed


def compare(measured, recorded, coord, fields=CHECKS):
    for name in fields:
        check(measured[name] == recorded[name], f"{coord} {name} mismatch. "
              f"Independent {measured[name]}, reference {recorded[name]}")


def differences(actual, ref, coord, fields=CHECKS):
    changed = {f:dict(calculated=actual[f], reference=ref[f]) for f in fields if actual[f] != ref[f]}
    return dict(trial=coord[0], image_index=coord[1], snr_db=coord[2], layout=coord[3], fields=changed)


def roundoff_only(report):
    if not report["complete"] or not report["precision_aligned_all_passed"]:
        return False
    observed = {}
    for row in report["numeric_diagnostics"]:
        if not row["confirmed_crc_roundoff"]:
            return False
        key = tuple(row[k] for k in ("trial", "image_index", "snr_db", "layout"))
        selected = observed.setdefault(key, set())
        selected.update(row["token_positions"])
    matched = set()
    for category in ("layout_differences", "archive_differences"):
        for row in report[category]:
            if set(row["fields"]) != {"crc_bits"}:
                return False
            crc_values = row["fields"]["crc_bits"]
            bits = int(crc_values["reference"], 16) ^ int(crc_values["calculated"], 16)
            key = tuple(row[k] for k in ("trial", "image_index", "snr_db", "layout"))
            if observed.get(key) != {i for i in range(256) if bits & (1 << (255-i))}:
                return False
            matched.add(key)
    return bool(matched) and matched == set(observed)


def audit(folder, rows_path=None, limit=None):
    tx, frozen = load_reference(Path(folder))
    if rows_path is not None:
        raw = Path(rows_path).read_bytes()
        main_pin = sha256(raw).hexdigest()
        targets = index_rows(json.loads(raw)["rows"])
        check(limit is None or type(limit) is int and 1 <= limit <= 400, "limit must be 1..400")
        coords = sorted(frozen)[:limit]
    else:
        check(limit is None, "--limit requires --rows")
        targets, main_pin = None, None
        coords = [(0, 0, 6), (0, 0, 8), (1, 39, 6), (1, 39, 8)]
    simulate(tx[0], 0, 6, 0, noiseless=True, diagnostic={})
    totals = {name: 0 for name in LAYOUTS}
    mismatches, archive, aligned, aligned_archive, details = [], [], [], [], []
    for n, coord in enumerate(coords, 1):
        t, i, db = coord
        diag = {}
        result = simulate(tx[i], i, db, t, diagnostic=diag)
        details.extend(dict(trial=t, image_index=i, snr_db=db, **row) for row in diag["cases"])
        for rows, submitted, history in ((result, mismatches, archive), (diag["aligned"], aligned, aligned_archive)):
            bad = differences(rows["shuffled_padded"], frozen[coord], (*coord, "shuffled_padded"), CHECKS[:-1])
            if bad["fields"]:
                history.append(bad)
            for layout, measured in rows.items():
                if rows is result:
                    totals[layout] += measured["bit_errors"]
                if targets is not None:
                    key = (*coord, layout)
                    bad = differences(measured, targets[key], key)
                    if bad["fields"]:
                        submitted.append(bad)
        if n % 100 == 0:
            print("Cross-checked", n, "of", len(coords), "frames", flush=True)
    checked = len(coords)*4 if targets is not None else 0
    sources = [Path(__file__), *(Path(__file__).with_name(f) for f in
                 ("cache_stage84_phy.py", "cache_stage85_phy.py", "packet_arq_accounting.py"))]
    report = dict(backend="independent NumPy trellis and separable 4-PAM APP, float64", numpy=np.__version__,
                  precision_control="joint 16-QAM APP and signed path costs, float32",
                  cost_comparison="Both displayed precision variants use the same quantized joint APP LLRs. "
                                  "Lower path cost wins. Packet, token and decoded bit indices start at zero.",
                  source_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in sources},
                  inputs_sha256=PINS, rows_sha256=main_pin, layouts=list(LAYOUTS), fields=list(CHECKS),
                  archive_fields=list(CHECKS[:-1]), archive_checked_frames=len(coords),
                  archive_matched_frames=len(coords)-len(archive), archive_differences=archive,
                  noiseless_layouts_verified=4, checked_layout_rows=checked, verified_layout_rows=checked-len(mismatches),
                  layout_bit_errors=totals, layout_differences=mismatches, complete=checked == 1600,
                  mismatch_counts={f:sum(f in r["fields"] for r in mismatches) for f in CHECKS},
                  aligned_layout_differences=aligned, aligned_archive_differences=aligned_archive,
                  aligned_matched_rows=checked-len(aligned), aligned_matched_frames=len(coords)-len(aligned_archive),
                  precision_aligned_all_passed=not aligned and not aligned_archive, numeric_diagnostics=details,
                  all_checks_passed=not any((mismatches, archive, aligned, aligned_archive, details)))
    report["confirmed_crc_roundoff"] = roundoff_only(report)
    return report


def verify_public(folder, rows_path, receipt):
    """Check a complete public receipt and its reported differences, without private input IDs.

    This cannot attest the APP or Viterbi calculations. Regenerate from the original
    tokens to independently test the likelihoods and candidate path metrics.
    """
    raw = Path(rows_path).read_bytes()
    rows = index_rows(json.loads(raw)["rows"])
    doc = json.loads(Path(receipt).read_bytes())
    check(doc["complete"] and doc["rows_sha256"] == sha256(raw).hexdigest() and doc["inputs_sha256"] == PINS,
          "rows or input pins")
    check(doc["source_sha256"][Path(__file__).name] == sha256(Path(__file__).read_bytes()).hexdigest(),
          "auditor changed")
    baseline = {}
    for name in ("stage84_phy.json", "stage85_phy.json"):
        body = (Path(folder)/name).read_bytes()
        check(sha256(body).hexdigest() == PINS[name], "public PHY digest")
        for item in json.loads(body)["rows"]:
            coord = item["trial"], item["image_index"], item["snr_db"], "shuffled_padded"
            compare(rows[coord], item, coord, CHECKS[:-1])
            baseline[coord] = item
    check(len(baseline) == doc["archive_checked_frames"] == 400 and doc["checked_layout_rows"] == 1600 and
          doc["fields"] == list(CHECKS) and doc["archive_fields"] == list(CHECKS[:-1]) and
          doc["layouts"] == list(LAYOUTS) and doc["noiseless_layouts_verified"] == 4, "coverage")
    check(doc["precision_aligned_all_passed"] and doc["aligned_matched_rows"] == 1600 and
          doc["aligned_matched_frames"] == 400 and not doc["aligned_layout_differences"] and
          not doc["aligned_archive_differences"], "aligned comparison failed")
    bad = doc["layout_differences"]
    archive = [r for r in bad if r["layout"] == "shuffled_padded"]
    counts = {f:sum(f in r["fields"] for r in bad) for f in CHECKS}
    check(doc["mismatch_counts"] == counts and doc["verified_layout_rows"] == 1600-len(bad)
          and doc["archive_differences"] == archive and doc["archive_matched_frames"] == 400-len(archive),
          "difference counts")
    check(doc["all_checks_passed"] == (not bad and not doc["numeric_diagnostics"]) and
          doc["confirmed_crc_roundoff"] == roundoff_only(doc) and
          (doc["all_checks_passed"] or doc["confirmed_crc_roundoff"]), "unresolved differences")
    for name in LAYOUTS:
        check(doc["layout_bit_errors"][name] == sum(r["bit_errors"] for r in rows.values() if r["layout"] == name),
              "bit error totals")
    changed, seen = {}, set()
    for row in bad:
        key = tuple(row[k] for k in ("trial", "image_index", "snr_db", "layout"))
        check(key in rows and key not in changed, "duplicate or unknown difference")
        changed[key] = row["fields"]["crc_bits"]
        check(changed[key]["reference"] == rows[key]["crc_bits"], "reported CRC bitmap")
    for row in doc["numeric_diagnostics"]:
        key = tuple(row[k] for k in ("trial", "image_index", "snr_db", "layout"))
        p = row["packet_index"]
        check(key in changed and 0 <= p < 64 and (key, p) not in seen, "diagnostic packet")
        seen.add((key, p))
        ix = packet_positions(key[1], key[3].startswith("shuffled"))[p].tolist()
        check(ix == row["token_positions"] and row["differing_word_bits"] and
              all(40 <= j < 51 for j in row["differing_word_bits"]), "CRC tail only")
        for arm, name in (("independent", "calculated"), ("aligned", "reference")):
            mask = int(changed[key][name], 16)
            check(all(bool(mask & (1 << (255-i))) == row[arm+"_crc_rejected"] for i in ix), "packet flags")
        for precision, sign in (("float64", -1), ("float32", 1)):
            costs = row["same_llr_costs"][precision]
            gap = costs["independent"] - costs["aligned"]
            check(gap == costs["independent_minus_aligned"] and sign*gap > 0, "path cost ordering")
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path(__file__).resolve().parent/"runs")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="Check four frames against the frozen baseline.")
    mode.add_argument("--rows", type=Path, help="JSON with all 1,600 reference rows.")
    parser.add_argument("--limit", type=int, help="Recompute only the first N physical frames of a full file.")
    parser.add_argument("--out", type=Path, help="Optional verification receipt for this specific run.")
    parser.add_argument("--allow-confirmed-crc-roundoff", action="store_true",
                        help="Allow a fully explained CRC-only rounding reversal, retaining strict mismatches.")
    parser.add_argument("--verify-public", type=Path, help="Validate a complete receipt without rerunning the PHY.")
    args = parser.parse_args()
    if args.verify_public is not None:
        check(args.rows and args.limit is None and args.out is None and not args.allow_confirmed_crc_roundoff,
              "--verify-public takes --rows and --evidence only")
        report = verify_public(args.evidence, args.rows, args.verify_public)
        print("Verified public layout receipt (no neural model or channel rerun):",
              report["verified_layout_rows"], "independent matches,",
              report["aligned_matched_rows"], "precision-aligned matches,", len(report["layout_differences"]),
              "reported differences.")
        return
    report = audit(args.evidence, args.rows, args.limit)
    if args.out is not None:
        raw = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()
        if not args.out.exists():
            with args.out.open("xb") as f:
                f.write(raw)
        check(args.out.read_bytes() == raw, "refusing to replace different receipt")
    print(f"Independent NumPy layout crosscheck: {report['archive_matched_frames']}/{report['archive_checked_frames']} "
          f"archived frames, {report['verified_layout_rows']}/{report['checked_layout_rows']} layout rows, "
          f"{report['aligned_matched_rows']} precision-aligned matches, 4 noiseless checks.")
    if not report["all_checks_passed"]:
        print("Differences:", report["mismatch_counts"], "confirmed CRC-only roundoff:", report["confirmed_crc_roundoff"])
        if not (args.allow_confirmed_crc_roundoff and report["confirmed_crc_roundoff"]):
            raise SystemExit("Strict comparison detected differences. Inspect the diagnostic receipt.")


if __name__ == "__main__":
    main()
