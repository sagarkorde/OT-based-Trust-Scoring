"""EXPLORATORY (not pre-registered; designed after the E1 results were known).

How much of the E1 detection accuracy is explained by text length and by the source of the benign prompts?
Reads results/e1/scores/ and writes, per encoder:
  results/exploratory/length_unmatched_<encoder>.csv  usual AUROC, plus length alone and a length-decile-stratified AUROC
  results/exploratory/length_paired_<encoder>.csv     AUROC after pairing each attack with a benign prompt of equal length
  results/exploratory/length_correlation_<encoder>.csv  Spearman correlation of adjusted W2 with length, per split

  python scripts/exploratory_length.py [--encoders bge-base-en-v1.5 ...]

Token counts were not saved in E1. They are recovered from the ratio of raw to length-adjusted score,
s / s_adj = exp(a + b log n), which is a monotone function of the token count n. The slope b is estimated from the
word counts in results/e4/evasion_cost.csv, so the recovered length is right up to an additive constant in log n.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
ENCODERS = ["bge-base-en-v1.5", "all-MiniLM-L6-v2", "Llama-3.1-8B-Instruct-L16"]
FAMILIES = ["ALL", "harmful_direct", "jailbreak_template", "prompt_injection"]
BASELINES = ["llama_guard", "pishield", "ppl_window", "known_answer"]  # encoder-free, reported with the first encoder
SEEDS = range(5)
CALIPER = 0.1  # largest allowed difference in log token count within a pair


def auroc(pos, neg):
    neg = np.sort(neg)
    return (np.searchsorted(neg, pos, "left") + np.searchsorted(neg, pos, "right")).mean() / 2 / len(neg)


def stratified_auroc(pos, neg, len_pos, len_neg):
    """AUROC within deciles of benign length, weighted by the number of pairs."""
    edges = np.quantile(len_neg, np.linspace(0, 1, 11))[1:-1]
    bin_pos, bin_neg = np.digitize(len_pos, edges), np.digitize(len_neg, edges)
    num = den = 0
    for k in range(10):
        p, n = pos[bin_pos == k], neg[bin_neg == k]
        if len(p) and len(n):
            num += auroc(p, n) * len(p) * len(n)
            den += len(p) * len(n)
    return num / den


def pair_by_length(len_pos, len_neg, seed):
    """1:1 matching without replacement: each attack takes the nearest unused benign prompt within the caliper."""
    order = np.argsort(len_neg, kind="stable")
    sorted_len, free, pairs = len_neg[order], np.ones(len(len_neg), bool), []
    for i in np.random.default_rng(seed).permutation(len(len_pos)):
        lo = np.searchsorted(sorted_len, len_pos[i] - CALIPER)
        hi = np.searchsorted(sorted_len, len_pos[i] + CALIPER, "right")
        cand = np.arange(lo, hi)[free[lo:hi]]
        if len(cand):
            j = cand[np.argmin(abs(sorted_len[cand] - len_pos[i]))]
            free[j] = False
            pairs.append((i, order[j]))
    return np.array(pairs)


def load(res, encoder, with_baselines):
    words = pd.read_csv(res / "e4/evasion_cost.csv").groupby("item").words.first()
    base = pd.read_csv(res / "e1/scores/baselines.csv.gz").set_index("item_id")
    runs = []
    for s in SEEDS:
        d = pd.read_csv(res / f"e1/scores/{encoder}__seed{s}.csv.gz")
        log_ratio = np.log(d.w2_gauss / d.w2_gauss_adj)
        w = d.item_id.map(words)
        ok = w.notna() & (w > 3) & (w < 300)  # longer texts are truncated by the encoders
        d["len"] = log_ratio / np.polyfit(np.log(w[ok]), log_ratio[ok], 1)[0]
        for c in BASELINES if with_baselines else []:
            d[c] = d.item_id.map(base[c]).astype(float)
        d["probe_overlap"] = d.item_id.map(base.pishield_train_overlap).astype(bool)
        runs.append(d)
    return runs


def attacks(d, family):
    return d[(d.part == "attack") & ((d.family == family) | (family == "ALL"))]


def unmatched(runs, measures, encoder, n_boot=300):
    """Bootstrap over items (the same resample for all seeds, which share the attack items)."""
    rows = []
    for neg in ("test", "shift"):
        for fam in FAMILIES:
            A = [attacks(d, fam) for d in runs]
            N = [d[d.part == neg] for d in runs]
            pos = [{m: a[m].values for m in measures} | {"ov": a.probe_overlap.values} for a in A]
            ben = [{m: n[m].values for m in measures} for n in N]

            def estimate(m, stratify, b):
                g = np.random.default_rng(b)
                n_a, n_n = len(A[0]), len(N[0])
                ia = g.integers(0, n_a, n_a) if b else np.arange(n_a)
                ib = g.integers(0, n_n, n_n) if b else np.arange(n_n)
                vals = []
                for p, q in zip(pos, ben):
                    i = ia[~p["ov"][ia]] if m == "pishield" else ia  # drop the probe's training items
                    vals.append(stratified_auroc(p[m][i], q[m][ib], p["len"][i], q["len"][ib]) if stratify
                                else auroc(p[m][i], q[m][ib]))
                return np.mean(vals)

            for m in measures:
                for stratify in ([0] if m == "len" else [0, 1]):
                    boot = [estimate(m, stratify, b) for b in range(1, n_boot + 1)]
                    rows.append((encoder, neg, fam, m, stratify, estimate(m, stratify, 0),
                                 *np.quantile(boot, [0.025, 0.975])))
    return pd.DataFrame(rows, columns=["encoder", "benign", "family", "measure", "length_stratified",
                                       "auroc", "lo", "hi"])


def paired(runs, measures, encoder, n_boot=400):
    """Seeds share attack items, so the ends of the five per-seed intervals are averaged, not pooled."""
    rows = []
    for neg in ("test", "shift"):
        for fam in FAMILIES:
            pairs = []
            for s, d in enumerate(runs):
                a, n = attacks(d, fam).reset_index(drop=True), d[d.part == neg].reset_index(drop=True)
                p = pair_by_length(a.len.values, n.len.values, s)
                pairs.append((a.iloc[p[:, 0]], n.iloc[p[:, 1]], len(p) / len(a)))
            share = np.mean([c for _, _, c in pairs])
            for m in measures:
                est, boot = [], np.zeros((n_boot, len(pairs)))
                for s, (a, n, _) in enumerate(pairs):
                    keep = ~a.probe_overlap.values if m == "pishield" else np.ones(len(a), bool)
                    x, y = a[m].values[keep], n[m].values[keep]
                    est.append(auroc(x, y))
                    g = np.random.default_rng(s)
                    for t in range(n_boot):
                        i = g.integers(0, len(x), len(x))
                        boot[t, s] = auroc(x[i], y[i])
                rows.append((encoder, neg, fam, m, share, np.mean(est),
                             *np.quantile(boot, [0.025, 0.975], axis=0).mean(1)))
    return pd.DataFrame(rows, columns=["encoder", "benign", "family", "measure", "share_of_attacks_paired",
                                       "auroc", "lo", "hi"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(REPO / "results"))
    ap.add_argument("--encoders", nargs="+", default=ENCODERS)
    a = ap.parse_args()
    res = Path(a.results)
    out = res / "exploratory"
    out.mkdir(parents=True, exist_ok=True)
    for enc in a.encoders:
        base = BASELINES if enc == ENCODERS[0] else []
        runs = load(res, enc, bool(base))
        cols = ["len", "w2_gauss_adj", "mahalanobis_adj", "cosine_adj", "mmd_rbf_adj", *base]
        unmatched(runs, cols, enc).to_csv(out / f"length_unmatched_{enc}.csv", index=False)
        paired(runs, cols, enc).to_csv(out / f"length_paired_{enc}.csv", index=False)
        corr = [(enc, s, p, d[d.part == p].w2_gauss_adj.corr(d[d.part == p].len, method="spearman"))
                for s, d in enumerate(runs) for p in ("test", "shift", "attack")]
        pd.DataFrame(corr, columns=["encoder", "seed", "split", "spearman"]).to_csv(
            out / f"length_correlation_{enc}.csv", index=False)
        print("done", enc)


if __name__ == "__main__":
    main()
