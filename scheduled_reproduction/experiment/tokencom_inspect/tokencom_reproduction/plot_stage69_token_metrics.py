"""Render stage 69 token and paired quality panels from the audited aggregates only."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
SNR = [6, 6.5, 7, 7.5, 8, 9]
NAVY, TEAL, ORANGE, MUTED = "#142D47", "#00796F", "#C24C17", "#4D6579"


def render(source, output, preview=None):
    audit = json.loads(source.read_text(encoding="utf-8"))
    rows = [r for r in audit["groups"] if r["mode"] == "with_cmi"]
    keys = {(r["study"], r["mask"], r["snr"]): r for r in rows}
    if len(keys) != len(rows):
        raise ValueError("Duplicate protocol/SNR group")

    def series(study, mask):
        out = [keys[study, mask, x] for x in SNR]
        for r in out:
            c = r["counts"]
            if c["tokens"] != 12800 or c["after"] != c["masked"] - c["masked_correct"] + c["unmasked_errors"]:
                raise ValueError("Incorrect denominator or mismatched token accounting")
            for metric, field in (("direct_ter", "before"), ("author_ter_af", "masked_correct"), ("residual_ter", "after")):
                if abs(r[metric] - c[field] / c["tokens"]) > 1e-12:
                    raise ValueError("Rate differs from underlying counts")
        return out

    rand = series("random", "oracle")
    oracle = series("padded", "oracle")
    crc = series("padded", "receiver_crc")
    if any(a["direct_ter"] != b["direct_ter"] for a, b in zip(oracle, crc)):
        raise ValueError("Unmatched padded inputs")
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "tokcom-stage69", "font.family": "DejaVu Sans",
                         "font.size": 10, "text.color": NAVY, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.edgecolor": "#C2D0D7", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False, "axes.unicode_minus": False})
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.3))
    fig.subplots_adjust(left=.078, right=.972, bottom=.163, top=.783, hspace=.78, wspace=.215)
    fig.text(.045, .953, "TOKCOM    /    STAGE 69                                         PAIRED DEVELOPMENT STUDY", fontsize=10,
             color=TEAL, weight="bold")
    fig.text(.045, .907, "Token recovery and image quality measure different outcomes", fontsize=19, weight="bold")
    fig.text(.045, .873, "Class-conditioned generation   ·   10 images × 5 receptions per SNR   ·   12,800 token positions per group", color=MUTED, fontsize=11)
    fig.add_artist(Line2D([.045, .972], [.85, .85], color="#CAD7DE", lw=1, transform=fig.transFigure))

    def setup(ax, title, sub):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E1E9EF", lw=.8)
        ax.set_xlim(5.82, 9.18)
        ax.set_xticks(SNR, [str(s) for s in SNR])
        ax.tick_params(axis="both", length=0, pad=5)
        ax.set_xlabel("SNR (dB)", labelpad=6)
        ax.text(0, 1.19, title, transform=ax.transAxes, fontsize=12, weight="bold")
        ax.text(0, 1.075, sub, transform=ax.transAxes, fontsize=9.5, color=MUTED)

    def curve(ax, data, metric, color, mark, label):
        ax.plot(SNR, [r[metric] for r in data], color=color, marker=mark, linewidth=2, markersize=5.6,
                markeredgecolor="white", markeredgewidth=.6, label=label)

    a, b, c, d = axes.flat
    setup(a, "A   |   Three rates on the same token grid", "Random packet assignment   ·   Oracle mask   ·   1,632 symbols/frame")
    setup(b, "B   |   Final token ID error rate", "Per-packet padding   ·   Same first transmission   ·   1,664 symbols/frame")
    curve(a, rand, "residual_ter", ORANGE, "s", "Final ID errors")
    curve(a, rand, "direct_ter", NAVY, "o", "Received ID errors")
    curve(a, rand, "author_ter_af", TEAL, "D", "Masked hits / all tokens")
    curve(b, crc, "residual_ter", ORANGE, "s", "Receiver CRC mask")
    curve(b, oracle, "residual_ter", TEAL, "D", "Oracle mask")
    curve(b, oracle, "direct_ter", NAVY, "o", "Direct decode")
    for ax, top in ((a, .4), (b, .6)):
        ax.set_ylim(-.014, top)
        ax.set_yticks(np.arange(0, top + .001, .1))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.legend(loc="upper right", frameon=False, fontsize=9.1, labelspacing=.5, borderaxespad=.12)
    setup(c, "C   |   CLIP change vs. direct decode", "Per-packet padding   ·   Higher is better")
    setup(d, "D   |   LPIPS change vs. direct decode", "Per-packet padding   ·   Lower is better")
    for ax, metric, limits in ((c, "clip_clipped_delta", (-.019, .12)), (d, "lpips_normalized_delta", (-.072, .068))):
        ax.set_ylim(*limits)
        ax.axhline(0, color=NAVY, lw=1, ls=(0, (4, 3)))
        for data, color, mark, offset in ((oracle, TEAL, "D", -.045), (crc, ORANGE, "s", .045)):
            for s, row in zip(SNR, data):
                lo, hi = row[metric]["ci95"]
                mean = row[metric]["mean"]
                if not lo <= mean <= hi:
                    raise ValueError("Check placement of the bootstrap interval")
                ax.errorbar(s + offset, mean, yerr=[[mean - lo], [hi - mean]], fmt=mark, ms=5.8,
                            color=color, capsize=3, capthick=1.2, elinewidth=1.4,
                            mfc="white" if lo <= 0 <= hi else color, mec=color, mew=1.3)
    fig.legend(handles=[Line2D([], [], marker=mark, ms=6, ls="", color=color, label=label, mfc=fill)
                        for mark, color, label, fill in [("D", TEAL, "Oracle mask", TEAL), ("s", ORANGE, "Receiver CRC mask", ORANGE),
                                                         ("o", NAVY, "Open marker: interval includes zero", "white")]],
               loc="center", bbox_to_anchor=(.5, .085), frameon=False, ncol=3, fontsize=10)
    fig.text(.5, .041, "C–D show generated minus direct scores. Bars are pointwise 95% bootstrap intervals over images (20,000 draws).",
             ha="center", fontsize=9.4, color=MUTED)
    fig.text(.5, .018, "Each image retains its five trials. No multiple-comparison adjustment. Markers are offset horizontally for readability.",
             ha="center", fontsize=9.4, color=MUTED)
    fig.savefig(output, metadata={"Date": None, "Title": "TokCom stage 69: token and paired image metrics"})
    if preview:
        fig.savefig(preview, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "runs/stage69_token_audit.json")
    parser.add_argument("--output", type=Path, default=ROOT.parents[2] / "outputs/TokCom_stage69_token_metrics.svg")
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    render(args.input, args.output, args.preview)
