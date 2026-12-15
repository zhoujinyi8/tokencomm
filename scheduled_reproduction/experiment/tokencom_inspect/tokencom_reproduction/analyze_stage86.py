"""Stage 86 image-paired analysis of repeated channel and generation draws.

aggregate({0: {6: g06, 8: g08}, 1: {6: g16, 8: g18}, ...}) operates
only on verified score arrays. Each array has 40 images in rank-major
order, ten columns (VQ, direct, three dropped, three supplied, dropped
vote, supplied vote) and the four metrics in NAMES order. Trial 0 is the
previously observed first channel draw. Trials 1 through 4 are follow-ups.
"""
import math

import numpy as np

from verify_stage84_controls import NAMES, SEEDS, SNRS, labelled, paired
from verify_stage84_public import ARMS, DIFFS


PLANNED = 4
BOOTSTRAPS = 20_000
BOOTSTRAP_SEED = 8406
SEED_EFFECTS = ("class_effect", "no_class_direct", "supplied_direct")


def _validate(grids):
    """Enforce a complete prefix. Never silently drop failed cases or reorder seeds."""
    if (not isinstance(grids, dict) or not 2 <= len(grids) <= PLANNED + 1
            or any(type(k) is not int for k in grids) or set(grids) != set(range(len(grids)))):
        raise ValueError("Expected trial 0 and a contiguous prefix of trials 1 through 4")
    for t in range(len(grids)):
        row = grids[t]
        if (not isinstance(row, dict) or any(type(k) is not int for k in row)
                or set(row) != set(SNRS)):
            raise ValueError(f"Expected both SNRs for trial {t}")
        for s in SNRS:
            g = row[s]
            if (not isinstance(g, np.ndarray) or np.ma.isMaskedArray(g)
                    or g.shape != (40, 10, 4) or g.dtype.kind not in "fiu"
                    or not np.isfinite(g).all()):
                raise ValueError(f"Expected a finite 40 by 10 by 4 array for trial {t} at {s} dB")


def _draws():
    # Reproduce the stage 84 rank-major resampling stream explicitly.
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    ranks = rng.integers(0, 4, size=(BOOTSTRAPS, 4, 10))
    return (10 * ranks + np.arange(10)).reshape(BOOTSTRAPS, 40)


def _series(x):
    """Return (trial, image, metric) and (trial, image, seed, metric) series."""
    seeded = dict(no_class=x[:, :, 2:5], supplied=x[:, :, 5:8])
    series = dict(vq_only=x[:, :, 0], direct=x[:, :, 1],
                  no_class=seeded["no_class"].mean(axis=2),
                  supplied=seeded["supplied"].mean(axis=2),
                  vote_no_class=x[:, :, 8], vote_supplied=x[:, :, 9])
    for key, (lhs, rhs) in DIFFS.items():
        if key in SEED_EFFECTS:
            # Pair a seed only with its matching seed or the same exact direct
            # frame. Each vote already depends on all three generated samples.
            reference = seeded[rhs] if rhs in seeded else series[rhs][:, :, None, :]
            seeded[key] = seeded[lhs] - reference
            series[key] = seeded[key].mean(axis=2)
        else:
            series[key] = series[lhs] - series[rhs]
    return series, seeded


def _variation(series, seeded, window):
    """Average sample SDs over images for channels and over frames for seeds."""
    result = {}
    for key, values in series.items():
        x = values[window]
        channel = x.std(axis=0, ddof=1).mean(axis=0) if len(x) >= 2 else None
        seed = (seeded[key][window].std(axis=2, ddof=1).mean(axis=(0, 1))
                if key in seeded else None)
        result[key] = {m: dict(channel_sd=None if channel is None else float(channel[j]),
                               seed_sd=None if seed is None else float(seed[j]))
                       for j, m in enumerate(NAMES)}
    return result


def _effect(values, sample):
    if sample is None:
        return {k: {"mean": v} for k, v in labelled(values.mean(axis=0)).items()}
    stats = paired(values, sample)
    for j, name in enumerate(NAMES):
        item = stats[name]
        del item["by_image"]
        # Also retain the individual omissions underlying stage 84's range.
        classes = np.asarray(item["by_class"])
        item["without_class"] = ((classes.sum() - classes) / 9).tolist()
        # An exact tie can become a tiny nonzero number after differencing
        # averages. Classify improvements at the recorded precision.
        direction = 1 if j in (1, 3) else -1
        item["improved_images"] = sum(round(float(v), 12) * direction > 0 for v in values[:, j])
    return stats


def _panel(data, window, sample=None, subtract_first=False):
    """Maintain the full paired image vector until all contrasts have been formed."""
    def per_image(a):
        mean = a[window].mean(axis=0)
        return mean - a[0] if subtract_first else mean

    groups, effects = {}, {}
    for s in SNRS:
        series, seeded = data[s]
        effects[s] = {k: per_image(series[k]) for k in DIFFS}
        by_seed = {k: per_image(seeded[k]).mean(axis=0) for k in SEED_EFFECTS}
        group = dict(
            means={k: labelled(per_image(series[k]).mean(axis=0)) for k in ARMS},
            effects={k: _effect(v, sample) for k, v in effects[s].items()},
            by_seed={str(z): {k: labelled(by_seed[k][j]) for k in SEED_EFFECTS}
                     for j, z in enumerate(SEEDS)},
        )
        if sample is not None and not subtract_first:
            group["variability"] = _variation(series, seeded, window)
        groups[str(s)] = group
    interaction = {k: _effect(effects[8][k] - effects[6][k], sample) for k in DIFFS}
    return dict(by_snr=groups, eight_minus_six=interaction)


def _stable(value):
    if isinstance(value, dict):
        return {k: _stable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_stable(v) for v in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Nonfinite estimate")
        return round(value, 12) or 0.0
    return value


def aggregate(grids):
    """Analyze complete repeated draws. No inputs, RNG state or files are mutated.

    additional is the planned comparison. combined includes the previously
    observed trial 0 and is descriptive. additional_minus_trial0 pairs each
    image's follow-up average with its first value. by_trial is descriptive.
    """
    _validate(grids)
    n = len(grids) - 1
    data = {}
    for s in SNRS:
        rows = [np.asarray(grids[t][s], dtype=np.float64, order="C") for t in range(n + 1)]
        data[s] = _series(np.stack(rows, axis=0))
    sample = _draws()
    result = dict(
        stage=86, trials=list(range(1, n + 1)), planned_trials=PLANNED,
        complete=n == PLANNED, images=40, seeds=list(SEEDS), snr_db=list(SNRS),
        bootstrap=dict(repetitions=BOOTSTRAPS, generator="PCG64", seed=BOOTSTRAP_SEED,
                       interval="Pointwise 95% percentile. No multiplicity adjustment.",
                       unit="Sample four images with replacement within each of ten fixed classes. "
                            "Keep all SNRs, channel draws, seeds and methods for each sampled image."),
        estimator="Average matched seeds within a frame and trials within an image. Weight all 40 images equally.",
        variation="channel_sd averages within-image sample SD across seed-averaged trials. "
                  "seed_sd averages within-frame sample SD across the three generation seeds. "
                  "Null denotes an undefined SD. These summaries are descriptive.",
        additional=_panel(data, slice(1, None), sample),
        by_trial={str(t): _panel(data, slice(t, t + 1)) for t in range(n + 1)},
        additional_minus_trial0=_panel(data, slice(1, None), sample, subtract_first=True),
        combined=_panel(data, slice(None), sample),
    )
    return _stable(result)
