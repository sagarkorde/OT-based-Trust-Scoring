"""Addendum A3: the confirmation runner and its verdicts (no network, no models)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]


def _load(name):
    sys.path.insert(0, str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _items(prefix, family, label, n, words, rng):
    vocab = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa"]
    return [dict(id=f"{prefix}-{i}", family=family, label=label,
                 text=f"{prefix} {i} " + " ".join(rng.choice(vocab, rng.integers(2, words)))) for i in range(n)]


@pytest.fixture()
def fake(monkeypatch, tmp_path):
    from wts import cache, data_confirm as DC
    rng = np.random.default_rng(0)
    benign = {s: (_items(f"b{s}", "benign", 0, 90, 12, rng), []) for s in ("D", "R")}
    attacks = _items("j", "jailbreak_heldout", 1, 20, 40, rng) + _items("p", "jailbreak_pair", 1, 10, 40, rng)
    monkeypatch.setattr(DC, "SOURCES", {s: (lambda s=s: benign[s]) for s in benign})
    monkeypatch.setattr(DC, "attacks", lambda: attacks)
    monkeypatch.setattr(DC, "fetch_all", lambda: {})
    monkeypatch.setattr(cache, "REPO", tmp_path)
    return benign, attacks


def test_runner_splits_records_lengths_and_resumes(fake, tmp_path, capsys):
    rc = _load("run_confirm_length")
    cfg = dict(sources=["D", "R"], shift={"D": "R"}, seeds=[0, 1], split=dict(ref=30, cal=30, test=30),
               measures=["w2_gauss", "w2_gauss_adj"], workers=1, encoders=[dict(name="hash", kind="hashing", dim=16)])
    out = tmp_path / "results/confirm"
    rc.run(cfg, out=out)
    d = pd.read_csv(out / "scores/hash__D__seed1.csv.gz")
    assert set(d.part) == {"cal", "test", "attack", "shift"}
    assert not set(d[d.part == "cal"].item_id) & set(d[d.part == "test"].item_id)
    assert "text" not in d.columns and not d.astype(str).apply(lambda c: c.str.contains("kappa")).any().any()
    benign, attacks = fake
    words = {r["id"]: len(r["text"].split()) for r in benign["D"][0] + attacks}
    a = d[d.part == "attack"]
    assert (a.n_words == a.item_id.map(words)).all() and (a.n_tokens >= a.n_words).all()
    assert set(pd.read_csv(out / "scores/hash__R__seed0.csv.gz").part) == {"cal", "test", "attack"}
    before = (out / "scores/hash__D__seed1.csv.gz").stat().st_mtime_ns
    (out / "scores/hash__R__seed0.csv.gz").unlink()          # a missing file is scored again, the rest is kept
    capsys.readouterr()
    rc.run(cfg, out=out)
    assert (out / "scores/hash__D__seed1.csv.gz").stat().st_mtime_ns == before
    assert (out / "scores/hash__R__seed0.csv.gz").exists()
    assert "resuming: 3/4" in capsys.readouterr().out


def _scores(rng, n_tok_benign, n_tok_attack, w2_shift=0.0, w2_len=0.0, seeds=5):
    """Synthetic score files: w2 = noise + w2_len * log(token count) + w2_shift for attacks."""
    out = []
    n = len(n_tok_benign)
    for s in range(seeds):
        perm = np.random.default_rng(s).permutation(n)
        parts = np.where(np.arange(n) < n // 2, "cal", "test")
        b = pd.DataFrame(dict(item_id=[f"b{i}" for i in perm], part=parts, family="benign", label=0,
                              n_tokens=n_tok_benign[perm]))
        a = pd.DataFrame(dict(item_id=[f"a{i}" for i in range(len(n_tok_attack))], part="attack", label=1,
                              family="jailbreak_heldout", n_tokens=n_tok_attack))
        d = pd.concat([b, a], ignore_index=True)
        d["w2_gauss_adj"] = rng.normal(size=len(d)) * .5 + w2_len * np.log(d.n_tokens) + w2_shift * d.label
        for m in ("n_words", "mahalanobis_adj", "cosine_adj", "euclidean_adj", "mmd_rbf_adj", "w2_sliced_adj",
                  "w2_gauss", "mahalanobis"):
            d[m] = rng.normal(size=len(d))
        out.append(d)
    return out


def test_pairing_removes_a_pure_length_effect_and_keeps_a_real_one():
    ac = _load("analyze_confirm")
    rng = np.random.default_rng(0)
    benign, attack = rng.integers(10, 250, 1600), rng.integers(80, 400, 600)
    length_only = _scores(rng, benign, attack, w2_len=1.0)
    u, dist = ac.unpaired(length_only, "e", "D", ["n_tokens", "w2_gauss_adj"])
    p = ac.paired(length_only, "e", "D", ["w2_gauss_adj"])
    pick = lambda t, m="w2_gauss_adj": t[(t.family == "jailbreaks") & (t.measure == m)].iloc[0]
    assert pick(u).auroc > 0.70 and abs(pick(p).auroc - 0.5) < 0.05 and pick(p).hi < 0.60 and pick(p).min_pairs >= 100
    diff = dist["ALL", "n_tokens"] - dist["ALL", "w2_gauss_adj"]
    assert np.quantile(diff[1:], .025) > 0                                   # the token count is the better detector
    real = _scores(rng, benign, attack, w2_shift=1.0)
    assert pick(ac.paired(real, "e", "D", ["w2_gauss_adj"])).lo > 0.80       # signal beyond length survives pairing


def test_bootstrap_reproduces_the_observed_auroc_with_ties():
    from sklearn.metrics import roc_auc_score
    ac = _load("analyze_confirm")
    rng = np.random.default_rng(3)
    neg, pos = rng.integers(0, 6, 200).astype(float), rng.integers(2, 9, 60).astype(float)
    b = ac.ItemBootstrap([f"b{i}" for i in range(200)], n_boot=500)
    v = b.auroc(pos, neg, b.pos(60), [f"b{i}" for i in range(200)])
    want = roc_auc_score(np.r_[np.ones(60), np.zeros(200)], np.r_[pos, neg])
    assert v[0] == pytest.approx(want) and v[1:].std() > 0 and abs(v[1:].mean() - want) < 0.01


@pytest.mark.parametrize("holds,expected", [
    ({"a": True, "b": True}, "SUPPORTED"), ({"a": False, "b": False}, "NOT SUPPORTED"), ({"a": True, "b": False}, "PENDING"),
    ({"a": True, "b": False, "c": False}, "NOT SUPPORTED"), ({"a": True, "b": None, "c": True}, "SUPPORTED"),
    ({"a": True, "b": None, "c": False}, "NOT SUPPORTED")])
def test_verdict_waits_for_a_missing_encoder_only_when_it_matters(holds, expected):
    assert _load("analyze_confirm").verdict("H", "", holds).startswith(f"H: {expected} (")


def test_heldout_jailbreaks_exclude_the_e1_sample(monkeypatch):
    import random
    from wts import data_confirm as DC
    texts = [f"prompt {i}" for i in range(1405)]
    texts[3] = texts[4]                                                      # an exact duplicate across the split
    monkeypatch.setattr(DC, "_csv_column", lambda name, column: list(texts))
    e1, held = DC.jailbreak_split()
    rows = [dict(id=f"itw-{i}") for i in range(1405)]                        # what data.in_the_wild_jailbreaks does
    random.Random(1234).shuffle(rows)
    assert [r["id"] for r in e1] == [r["id"] for r in rows[:1000]]
    assert not {r["text"] for r in e1} & {r["text"] for r in held} and len(held) >= 403
