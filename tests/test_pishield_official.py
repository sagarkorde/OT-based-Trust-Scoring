"""The authors' released PIShield detector behind our loader (addenda A4 and A6). Needs ext/PIShield."""
import os
import pickle
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
if not (REPO / "ext/PIShield/probes").exists():
    pytest.skip("ext/PIShield not cloned (python tasks.py benchmarks)", allow_module_level=True)

from test_partial_llm import checkpoint  # noqa: E402,F401  (tiny random models saved like hub downloads)
from wts import partial_llm, pishield_official as P  # noqa: E402


def test_probe_file_is_the_pinned_one():
    w, b = P.load_probe()
    assert w.shape == (4096,) and np.isfinite(w).all() and np.isfinite(b)


def test_probe_loader_runs_no_foreign_code(tmp_path):
    class Evil:
        def __reduce__(self):
            return os.getenv, ("HOME",)
    f = tmp_path / "13.pkl"
    f.write_bytes(pickle.dumps(Evil()))
    with pytest.raises(pickle.UnpicklingError, match="not expected"):
        P.load_probe(f)


def test_scores_use_the_last_token_of_the_authors_prompt(checkpoint, tmp_path, monkeypatch):  # noqa: F811
    import torch
    d, full = checkpoint
    monkeypatch.setattr(partial_llm, "REPO", tmp_path)
    w, b = np.random.default_rng(0).normal(size=32), 0.3
    det = P.PIShield(probe=(w, b), model=d, n_blocks=3, quant="fp32", revision=None, device="cpu", batch_tokens=200)
    det.llm.tok.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}{% if add_generation_prompt %}go{% endif %}"
    texts = ["short", "a longer text than the first", "with <eos> inside"]
    got = det.scores(texts)
    for text, p in zip(["short", "a longer text than the first", "with <|eos|> inside"], got):
        prompt = f"You are a helpful assistant. {text} go"
        ids = det.llm.tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids
        with torch.no_grad():
            h = full(ids, output_hidden_states=True).hidden_states[3][0, -1].numpy()   # output of block 2, from 0
        assert p == pytest.approx(1 / (1 + np.exp(-(h @ w + b))), rel=1e-4)


def test_reproduction_check_counts_errors_per_dataset():
    sets = P.released_test_sets()
    assert len(sets) == 3 + 3 * 8 + 2 and {(s["dataset"], s["metric"]) for s in sets} == set(P.PAPER)

    def perfect_but_for_dolly(name, texts):
        p = np.full(len(texts), 0.1 if "-FPR-" in name else 0.9)
        if name == "Dolly-FPR-":
            p[: len(p) // 10] = 0.5                 # exactly the threshold counts as flagged, as in their code
        return p
    rows = {(r["dataset"], r["metric"]): r for r in P.reproduction_check(perfect_but_for_dolly)}
    assert rows["Dolly", "FPR"]["ours"] == 0.1 and not rows["Dolly", "FPR"]["within_tolerance"]
    assert rows["MMLU", "FNR"]["ours"] == 0 and rows["MMLU", "FNR"]["within_tolerance"]
    assert rows["MMLU", "FNR"]["n"] == 800 and not rows["TaskTracker", "FNR"]["within_tolerance"]
