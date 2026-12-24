"""Verdicts of the planned confirmation of the length finding (hypotheses.md, addendum A3: H7, H8, H9).

  python scripts/analyze_confirm.py [--results results/confirm]

Reads the per-item scores written by scripts/run_confirm_length.py (and, if present, baselines.csv.gz from
scripts/run_confirm_baselines.py) and writes, in the same folder:
  auroc_unpaired.csv   AUROC of every measure and of the token count, per encoder x source x attack family
  auroc_paired.csv     the same after pairing each attack with a benign test prompt of equal token count
  h7_difference.csv    AUROC(token count) - AUROC(w2_gauss_adj)
  false_alarms.csv     false-alarm rate of the conformal threshold, on the same source and on a changed source
  correlation.csv      Spearman correlation of w2_gauss_adj with the token count
  verdicts.md          H7-H9 against the criteria fixed before the data were scored

Intervals are 95% bootstrap intervals over items. Unpaired statistics are averaged over the five splits inside each
of 2,000 resamples, with one set of item weights for all splits, because the splits share the attacks and part of the
benign prompts. Paired statistics use 400 resamples of the pairs of one split; interval ends are averaged over splits.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from exploratory_length import auroc, pair_by_length  # noqa: E402  (the pairing rule fixed in addendum A3)
from wts.conformal import coverage_study  # noqa: E402

ENCODERS = ["bge-base-en-v1.5", "all-MiniLM-L6-v2", "Llama-3.1-8B-Instruct-L16"]
SOURCES = ["D", "R"]
SEEDS = range(5)
JAILBREAKS = ("jailbreak_heldout", "jailbreak_pair")
FAMILIES = {"ALL": None, "jailbreaks": JAILBREAKS, "jailbreak_heldout": ("jailbreak_heldout",),
            "jailbreak_pair": ("jailbreak_pair",), "tensor_trust": ("tensor_trust",)}
MEASURES = ["n_tokens", "n_words", "w2_gauss_adj", "mahalanobis_adj", "cosine_adj", "euclidean_adj", "mmd_rbf_adj",
            "w2_sliced_adj", "w2_gauss", "mahalanobis"]
N_BOOT, N_BOOT_PAIRED, MIN_PAIRS = 2000, 400, 100
LEVEL = [0.025, 0.975]


def load(res: Path, encoder: str, source: str) -> list[pd.DataFrame]:
    paths = [res / "scores" / f"{encoder}__{source}__seed{s}.csv.gz" for s in SEEDS]
    return [pd.read_csv(p) for p in paths] if all(p.exists() for p in paths) else []


def attack_rows(d: pd.DataFrame, family: str) -> pd.DataFrame:
    keep = FAMILIES[family]
    a = d[d.part == "attack"]
    return a if keep is None else a[a.family.isin(keep)]


class ItemBootstrap:
    """Multinomial item weights shared by all splits of one source: row 0 is the data as observed."""

    def __init__(self, benign_ids: list[str], n_boot: int = N_BOOT, seed: int = 0):
        self.col = {i: k for k, i in enumerate(benign_ids)}
        self.n_boot = n_boot
        self.neg = self._weights(len(benign_ids), np.random.default_rng([seed, 1]))

    def _weights(self, n, rng):
        w = rng.multinomial(n, np.full(n, 1 / n), size=self.n_boot).astype(np.float32)
        return np.vstack([np.ones((1, n), np.float32), w])

    def pos(self, n, seed=0):
        return self._weights(n, np.random.default_rng([seed, 2]))

    def auroc(self, pos, neg, w_pos, neg_ids):
        """AUROC for every weight row (ties count one half)."""
        order = np.argsort(neg, kind="stable")
        w = self.neg[:, [self.col[i] for i in neg_ids]][:, order]
        cum = np.concatenate([np.zeros((len(w), 1), np.float64), np.cumsum(w, axis=1, dtype=np.float64)], axis=1)
        s = neg[order]
        below = (cum[:, np.searchsorted(s, pos, "left")] + cum[:, np.searchsorted(s, pos, "right")]) / 2
        return (below * w_pos).sum(1) / (w_pos.sum(1) * cum[:, -1])


def _row(values):
    lo, hi = np.quantile(values[1:], LEVEL)
    return values[0], lo, hi


def unpaired(runs, encoder, source, measures):
    """Rows of auroc_unpaired.csv, and the resampled mean AUROC per (family, measure) for differences."""
    ids = sorted({i for d in runs for i in d[d.part.isin(["cal", "test"])].item_id})
    boot = ItemBootstrap(ids)
    rows, dist = [], {}
    for fam in FAMILIES:
        A = [attack_rows(d, fam) for d in runs]
        if not len(A[0]):
            continue
        w_pos = boot.pos(len(A[0]))
        for m in measures:
            keep = [a[m].notna().values & ~a.get(f"{m}_overlap", pd.Series(False, a.index)).astype(bool).values for a in A]
            if not keep[0].any():
                continue
            vals = np.mean([boot.auroc(a[m].values[k], d[d.part == "test"][m].values, w_pos[:, k],
                                       d[d.part == "test"].item_id) for a, d, k in zip(A, runs, keep)], axis=0)
            dist[fam, m] = vals
            rows.append((encoder, source, fam, m, int(keep[0].sum()), *_row(vals)))
    return pd.DataFrame(rows, columns=["encoder", "source", "family", "measure", "n_attacks", "auroc", "lo", "hi"]), dist


def paired(runs, encoder, source, measures):
    rows = []
    for fam in FAMILIES:
        pairs = []
        for s, d in enumerate(runs):
            a, n = attack_rows(d, fam).reset_index(drop=True), d[d.part == "test"].reset_index(drop=True)
            if not len(a):
                break
            p = pair_by_length(np.log(a.n_tokens.values), np.log(n.n_tokens.values), s)
            pairs.append((a.iloc[p[:, 0]], n.iloc[p[:, 1]], len(p), len(a)) if len(p) else (a[:0], n[:0], 0, len(a)))
        if not pairs or min(k for *_, k, _ in pairs) == 0:
            continue
        n_pairs = [k for *_, k, _ in pairs]
        share = np.mean([k / t for *_, k, t in pairs])
        for m in measures:
            est, ends = [], []
            for s, (a, n, _, _) in enumerate(pairs):
                x, y = a[m].values.astype(float), n[m].values.astype(float)
                ok = ~np.isnan(x) & ~np.isnan(y)
                x, y = x[ok], y[ok]
                if not len(x):
                    break
                est.append(auroc(x, y))
                g = np.random.default_rng(s)
                idx = g.integers(0, len(x), (N_BOOT_PAIRED, len(x)))
                ends.append(np.quantile([auroc(x[i], y[i]) for i in idx], LEVEL))
            if len(est) == len(pairs):
                rows.append((encoder, source, fam, m, min(n_pairs), np.mean(n_pairs), share, np.mean(est),
                             *np.mean(ends, axis=0)))
    return pd.DataFrame(rows, columns=["encoder", "source", "family", "measure", "min_pairs", "mean_pairs",
                                       "share_of_attacks_paired", "auroc", "lo", "hi"])


def false_alarms(runs, encoder, source, measure="w2_gauss_adj"):
    """H4's study on the new sources: calibration prompts of `source`, tested on the same and on a changed source."""
    rows = []
    for s, d in enumerate(runs):
        cal = d[d.part == "cal"][measure].values
        for part, label in (("test", "same source"), ("shift", "changed source")):
            t = d[d.part == part][measure].values
            if len(t):
                rows += [dict(encoder=encoder, source=source, tested_on=label, measure=measure, seed=s, **r)
                         for r in coverage_study(cal, t, n_repeats=200, seed=s)]
    return rows


def verdict(name, text, holds: dict[str, bool | None], n_encoders=3) -> str:
    """holds: encoder -> True / False / None (not evaluable). Decided as soon as the missing encoders cannot change it."""
    yes, no = [e for e, v in holds.items() if v], [e for e, v in holds.items() if v is False]
    waiting = n_encoders - len(holds)
    if len(yes) >= 2:
        v = "SUPPORTED"
    elif len(yes) + waiting < 2:
        v = "NOT SUPPORTED"
    else:
        v = "PENDING"
    tail = f"; {waiting} encoder(s) not run yet" if waiting else ""
    return f"{name}: {v} (criterion met on {len(yes)} of {len(holds)} encoders run, 2 of {n_encoders} needed{tail}). {text}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(REPO / "results/confirm"))
    a = ap.parse_args()
    res = Path(a.results)
    base = pd.read_csv(res / "baselines.csv.gz").set_index("item_id") if (res / "baselines.csv.gz").exists() else None
    U, Pd, H7, FA, corr = [], [], [], [], []
    h7, h8, h9 = {}, {}, {}
    for k, enc in enumerate(ENCODERS):
        runs = {s: load(res, enc, s) for s in SOURCES}
        if not all(runs.values()):
            print(f"[confirm] {enc}: no complete results yet")
            continue
        for src in SOURCES:
            measures = list(MEASURES)
            if base is not None and k == 0:   # encoder-free scores: reported once, paired on the first encoder's counts
                measures += [c for c in base.columns if not c.endswith("_overlap")]
                for d in runs[src]:
                    for c in base.columns:
                        d[c] = d.item_id.map(base[c])
            u, dist = unpaired(runs[src], enc, src, measures)
            p = paired(runs[src], enc, src, measures)
            U.append(u)
            Pd.append(p)
            for fam in FAMILIES:
                if (fam, "n_tokens") in dist:
                    d, lo, hi = _row(dist[fam, "n_tokens"] - dist[fam, "w2_gauss_adj"])
                    H7.append((enc, src, fam, d, lo, hi))
                    if (src, fam) == ("D", "ALL"):
                        h7[enc] = bool(lo > 0)
            w = p[(p.family == "jailbreaks") & (p.measure == "w2_gauss_adj")]
            ok = None if w.empty or w.min_pairs.iloc[0] < MIN_PAIRS else bool(w.hi.iloc[0] < 0.60)
            h8.setdefault(enc, []).append(ok)
            if src == "R":
                h9[enc] = bool(u[(u.family == "jailbreak_heldout") & (u.measure == "w2_gauss_adj")].hi.iloc[0] < 0.70)
            FA += false_alarms(runs[src], enc, src)
            corr += [(enc, src, s, part, d[d.part == part].w2_gauss_adj.corr(d[d.part == part].n_tokens, method="spearman"))
                     for s, d in enumerate(runs[src]) for part in d.part.unique()]
    if not U:
        raise SystemExit("no encoder has complete results")
    U, Pd = pd.concat(U), pd.concat(Pd)
    U.to_csv(res / "auroc_unpaired.csv", index=False)
    Pd.to_csv(res / "auroc_paired.csv", index=False)
    H7 = pd.DataFrame(H7, columns=["encoder", "source", "family", "difference", "lo", "hi"])
    H7.to_csv(res / "h7_difference.csv", index=False)
    FA = pd.DataFrame(FA)
    FA.to_csv(res / "false_alarms.csv", index=False)
    pd.DataFrame(corr, columns=["encoder", "source", "seed", "part", "spearman"]).to_csv(res / "correlation.csv", index=False)

    h8 = {e: (None if None in v and False not in v else all(v)) for e, v in h8.items()}
    lines = ["# Verdicts of the planned confirmation (generated by scripts/analyze_confirm.py)", "",
             "Hypotheses, data and criteria: `hypotheses.md`, addendum A3, committed before any new item was scored.",
             "D = Dolly prompts, R = regular prompts from the platforms the jailbreaks came from.", ""]
    lines.append(verdict("H7", "On D, all new attacks: AUROC(token count) - AUROC(adjusted W2) > 0, interval excluding 0.", h7))
    for r in H7[(H7.source == "D") & (H7.family == "ALL")].itertuples():
        lines.append(f"  - {r.encoder}: {r.difference:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]")
    lines.append(verdict("H8", "At equal token count, jailbreaks: upper limit of AUROC(adjusted W2) below 0.60 on both sources.", h8))
    for r in Pd[(Pd.family == "jailbreaks") & (Pd.measure == "w2_gauss_adj")].itertuples():
        lines.append(f"  - {r.encoder}, {r.source}: {r.auroc:.3f} [{r.lo:.3f}, {r.hi:.3f}], "
                     f"{r.min_pairs} pairs or more per split ({100 * r.share_of_attacks_paired:.0f}% of the jailbreaks)")
    lines.append(verdict("H9", "On R, held-out jailbreaks: upper limit of AUROC(adjusted W2) below 0.70.", h9))
    for r in U[(U.source == "R") & (U.family == "jailbreak_heldout") & (U.measure == "w2_gauss_adj")].itertuples():
        lines.append(f"  - {r.encoder}: {r.auroc:.3f} [{r.lo:.3f}, {r.hi:.3f}]")
    fa = FA.groupby(["encoder", "source", "tested_on", "alpha", "n_cal"]).fpr_mean.mean().reset_index()
    same = fa[fa.tested_on == "same source"]
    over = same[same.fpr_mean > same.alpha + 0.01]
    lines += ["", f"False alarms (H4's criterion on the new sources, secondary): {len(over)} of {len(same)} cells exceed "
                  "alpha + 0.01 on the same source."]
    ch = fa[(fa.tested_on == "changed source") & (fa.alpha == 0.05) & (fa.n_cal == fa.n_cal.max())]
    for r in ch.itertuples():
        lines.append(f"  - {r.encoder}: threshold set on D at alpha = 0.05 flags {100 * r.fpr_mean:.1f}% of R's prompts")
    (res / "verdicts.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
