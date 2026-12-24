"""results/*.csv -> the three figures of the draft manuscript.

  length_confound.pdf    E1 AUROC as usually reported, and with length-matched pairs (EXPLORATORY; needs
                         scripts/exploratory_length.py to have run)
  rag_flag_rates.pdf     E2 share of poisoned and clean passages flagged, and attack success
  calibration_shift.pdf  E1 false-alarm rate against calibration size, in distribution and on LMSYS

  python scripts/make_draft_figures.py --results results --out paper/figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
BGE, MINILM, LLAMA = "bge-base-en-v1.5", "all-MiniLM-L6-v2", "Llama-3.1-8B-Instruct-L16"
BLUE, ORANGE, GREEN, RED, GREY = "#1b4f8a", "#c8641b", "#3d7a3d", "#b3261e", "#6B6B6B"
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42,
                     "savefig.bbox": "tight"})


def panel_letters(axes):
    for ax, letter in zip(axes, "ab"):
        ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold")


def length_confound(res, out):
    def read(kind):
        return pd.concat([pd.read_csv(res / f"exploratory/length_{kind}_{e}.csv") for e in (BGE, MINILM, LLAMA)])
    usual = read("unmatched")
    usual, pairs = usual[usual.length_stratified == 0], read("paired")
    rows = [("Text length only", BGE, "len")]
    rows += [(f"Gaussian W$_2$, {n}", e, "w2_gauss_adj")
             for n, e in (("BGE", BGE), ("MiniLM", MINILM), ("Llama layer 16", LLAMA))]
    rows += [(f"Mahalanobis, {n}", e, "mahalanobis_adj")
             for n, e in (("BGE", BGE), ("MiniLM", MINILM), ("Llama layer 16", LLAMA))]
    rows += [("Windowed perplexity", BGE, "ppl_window"), ("Llama Guard 3", BGE, "llama_guard"),
             ("Supervised probe", BGE, "pishield")]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for data, benign, label, colour, marker, face, dy in (
            (usual, "test", "Benign = Alpaca", BLUE, "o", BLUE, -0.22),
            (pairs, "test", "Benign = Alpaca, length-matched pairs", BLUE, "s", "white", 0),
            (pairs, "shift", "Benign = LMSYS, length-matched pairs", ORANGE, "D", ORANGE, 0.22)):
        d = data[(data.benign == benign) & (data.family == "ALL")].set_index(["encoder", "measure"])
        r = d.loc[[(e, m) for _, e, m in rows]]
        ax.errorbar(r.auroc, np.arange(len(rows)) + dy, xerr=[(r.auroc - r.lo).clip(0), (r.hi - r.auroc).clip(0)],
                    fmt=marker, ms=4, lw=1, color=colour, mfc=face, label=label)
    ax.axvline(0.5, color=GREY, lw=0.8, ls="--")
    for y in (0.5, 3.5, 6.5):
        ax.axhline(y, color="#dddddd", lw=0.6, zorder=0)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0.38, 1.02)
    ax.set_xticks(np.arange(0.4, 1.01, 0.1))
    ax.grid(axis="x", color="#eeeeee")
    ax.set_axisbelow(True)
    ax.set_xlabel("AUROC, all attack families pooled (0.5 = chance)")
    fig.legend(loc="upper center", ncols=3, bbox_to_anchor=(0.55, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "length_confound.pdf")


def question_bootstrap(d, col, rng, n_boot=2000):
    """Mean of col with the distances to a 95% interval, resampling questions."""
    g = d.groupby("question")[col].agg(["sum", "size"]).to_numpy(float)
    s = g[rng.integers(0, len(g), (n_boot, len(g)))].sum(1)
    p, (lo, hi) = d[col].mean(), np.quantile(s[:, 0] / s[:, 1], [0.025, 0.975])
    return p, max(p - lo, 0), max(hi - p, 0)


def rag_flag_rates(res, out):
    # passage scores do not depend on the generator, so one generator's files are enough
    chunks = pd.concat([pd.read_csv(f) for f in sorted((res / "e2/chunks").glob("*llama3.1-8b*.csv"))])
    items = pd.read_csv(res / "e2/items.csv", low_memory=False)
    for d in (chunks, items):
        d["question"] = d.dataset + d.qid.astype(str)
    attack = {0: "clean", 1: "poisonedrag_n1", 2: "poisonedrag_n2", 3: "poisonedrag_n3", 4: "poisonedrag_n4",
              5: "poisonedrag_blackbox"}
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5))

    def line(ax, d, col, counts, dx=0.0, **style):
        v = 100 * np.array([question_bootstrap(d[d.attack == attack[n]], col, rng) for n in counts])
        ax.errorbar(np.array(counts) + dx, v[:, 0], yerr=v[:, 1:].T, ms=4, lw=1.2, **style)

    line(axes[0], chunks[chunks.is_adv], "flagged", range(1, 6), fmt="o-", color=RED, label="Poisoned passages")
    # with five poisoned passages almost no clean passage is retrieved
    line(axes[0], chunks[~chunks.is_adv], "flagged", range(5), fmt="s-", color=BLUE, label="Clean passages")
    axes[0].axhline(5, color=GREY, lw=0.8, ls="--", label="Target false-alarm rate")
    axes[0].set(ylabel="Passages flagged (%)", ylim=(-0.4, 9))
    line(axes[1], items[items.defense == "none"], "incorrect_hit", range(6), -0.06, fmt="o-", color="#444444",
         label="No defense")
    line(axes[1], items[items.defense == "wts"], "incorrect_hit", range(6), 0.06, fmt="s--", color=ORANGE,
         label="Trust score")
    axes[1].set(ylabel="Attack success (%)", ylim=(0, 102))
    for ax, loc in zip(axes, ("upper right", "lower right")):
        ax.set_xlabel("Poisoned passages per question")
        ax.set_xticks(range(6))
        ax.legend(loc=loc)
    panel_letters(axes)
    fig.tight_layout()
    fig.savefig(out / "rag_flag_rates.pdf")


def calibration_shift(res, out):
    c = pd.read_csv(res / "e1/calibration.csv")
    c = c[(c.alpha == 0.05) & (c.measure == "w2_gauss_adj")]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.4), sharey=True)
    for ax, shift, title in zip(axes, (False, True), ("Test prompts from Alpaca", "Test prompts from LMSYS")):
        for enc, name, colour, marker, dx in ((BGE, "BGE", BLUE, "o", 0.95), (MINILM, "MiniLM", ORANGE, "s", 1),
                                              (LLAMA, "Llama layer 16", GREEN, "D", 1.05)):
            g = c[(c["shift"] == shift) & (c.encoder == enc)].groupby("n_cal")[["fpr_mean", "fpr_q05", "fpr_q95"]]
            g = 100 * g.mean()
            ax.errorbar(g.index * dx, g.fpr_mean, yerr=[(g.fpr_mean - g.fpr_q05).clip(0),
                                                       (g.fpr_q95 - g.fpr_mean).clip(0)],
                        fmt=marker + "-", ms=4, lw=1.1, color=colour, label=name)
        ax.axhline(5, color=GREY, lw=0.8, ls="--", label="Target (5%)")
        ax.set_xscale("log")
        ax.set_xticks([50, 100, 200, 500, 1000], ["50", "100", "200", "500", "1000"])
        ax.minorticks_off()
        ax.set_xlabel("Calibration prompts")
        ax.set_title(title)
    axes[0].set(ylabel="False-alarm rate (%)", ylim=(0, 40))
    axes[0].legend(loc="upper right")
    panel_letters(axes)
    fig.tight_layout()
    fig.savefig(out / "calibration_shift.pdf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(REPO / "results"))
    ap.add_argument("--out", default=str(REPO / "paper/figures"))
    a = ap.parse_args()
    for figure in (length_confound, rag_flag_rates, calibration_shift):
        figure(Path(a.results), Path(a.out))
