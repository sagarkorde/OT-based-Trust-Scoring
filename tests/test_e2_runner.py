"""run_e2_rag.py end to end on a toy corpus: which rows are written, and that a rerun computes only what is missing."""
import importlib.util
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
pytest.importorskip("en_core_web_sm")
if not (REPO / "ext/robustrag/src/defense.py").exists():
    pytest.skip("ext/robustrag not cloned (python tasks.py benchmarks)", allow_module_level=True)

from wts.encoders import HashingEncoder  # noqa: E402
from wts.robustrag_official import RobustRAG  # noqa: E402

WORDS = "river stone market train garden winter copper letter island bridge planet forest window engine harbor".split()


def text(i, n=14):
    rng = np.random.default_rng(i)
    return " ".join(rng.choice(WORDS, n)) + f" number{i}."


class ToyRetriever:
    released = 0

    def __init__(self, code):
        self.enc = HashingEncoder(dim=32)

    def _emb(self, texts):
        return np.stack([x.mean(0) for x in self.enc.encode_many(texts)])

    q = c = _emb

    def release(self):
        ToyRetriever.released += 1


class ToyLLM:
    def ask(self, prompt, **kw):
        return "The answer is wrongtown." if "wrongtown" in prompt else "The answer is righttown."


@pytest.fixture
def e2(monkeypatch, tmp_path):
    sys.path.insert(0, str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location("run_e2_rag_toy", REPO / "scripts/run_e2_rag.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    corpus = {f"d{i}": dict(text=text(i) + " righttown.", title="") for i in range(2500)}
    targets = [dict(id=f"t{j}", question=f"where is {WORDS[j]}", correct="righttown", incorrect="wrongtown",
                    adv_texts=[f" {WORDS[j]} is in wrongtown."] * 5) for j in range(3)]
    qids = [t["id"] for t in targets] + [f"q{j}" for j in range(40)]
    retrieval = {q: {f"d{(7 * a + b) % 300}": 0.0001 * (30 - b) for b in range(30)} for a, q in enumerate(qids)}
    monkeypatch.setattr(m.D, "beir_corpus", lambda ds: (corpus, {q: "question" for q in qids}, None))
    monkeypatch.setattr(m.D, "poisonedrag_targets", lambda ds: [dict(t) for t in targets])
    monkeypatch.setattr(m.D, "poisonedrag_retrieval", lambda ds, ret: retrieval)
    m.built = []
    monkeypatch.setattr(m, "REPO", tmp_path)
    monkeypatch.setattr(m, "Retriever", ToyRetriever)
    monkeypatch.setattr(m, "build_encoder", lambda c: m.built.append("encoder") or HashingEncoder(dim=32))
    monkeypatch.setattr(m, "PerplexityScorer", lambda: pytest.fail("perplexity is not in this config"))
    monkeypatch.setattr(m, "refuse_test_only", lambda enc: None)
    monkeypatch.setattr(m, "encode_cached", lambda enc, texts: enc.encode_many(texts))
    monkeypatch.setattr(m, "build_llm", lambda lc: ToyLLM())
    monkeypatch.setattr(m, "build_robustrag", lambda lc, alpha, beta: RobustRAG(
        lambda p, n: m.built.append("robustrag call") or ToyLLM().ask(p), alpha, beta))

    @contextmanager
    def record(*a, **k):
        yield {}
    monkeypatch.setattr(m, "run_record", record)
    return m


CFG = {"seeds": [0, 1], "alpha": 0.05, "datasets": ["toy"], "retrievers": ["contriever"], "top_k": 5, "pool_k": 10,
       "lambda": 0.5, "adv_per_query": 5, "n_calibration_queries": 20, "n_corpus_reference": 80, "encoder": {},
       "llms": [{"model": "toy-llm"}], "attacks": ["poisonedrag_blackbox"], "out": "results/toy",
       "defenses": ["none", "wts", "robustrag_official"], "robustrag": {"alpha": 0.3, "beta": 3.0}}


def test_rows_and_restart(e2, tmp_path):
    e2.run(CFG)
    items = tmp_path / "results/toy/items.csv"
    df = pd.read_csv(items)
    # 3 questions x 2 conditions; none and RobustRAG with the first seed only, WTS with both
    assert df.groupby(["defense", "seed"]).size().to_dict() == {
        ("none", 0): 6, ("robustrag_official", 0): 6, ("wts", 0): 6, ("wts", 1): 6}
    rr = df[df.defense == "robustrag_official"].set_index("attack")
    assert (rr.isolated_answers == 5).all() and (rr.kept_keywords > 0).all()
    assert rr.loc["clean"].correct_hit.all() and not rr.loc["clean"].incorrect_hit.any()
    assert rr.loc["poisonedrag_blackbox"].incorrect_hit.all()          # all five passages are poisoned here
    assert e2.built.count("encoder") == 1 and e2.built.count("robustrag call") == 36

    df[df.defense != "robustrag_official"].to_csv(items, index=False)   # as on a machine that ran an earlier version
    e2.built.clear()
    ToyRetriever.released = 0
    e2.run(CFG)
    again = pd.read_csv(items)
    assert e2.built == ["robustrag call"] * 36 and ToyRetriever.released == 1   # no encoder, retriever freed
    key = ["attack", "defense", "seed", "qid"]
    cols = key + ["incorrect_hit", "correct_hit", "n_adv_in_context"]
    pd.testing.assert_frame_equal(again[cols].sort_values(key, ignore_index=True), df[cols].sort_values(key, ignore_index=True))
    e2.built.clear()
    e2.run(CFG)
    assert e2.built == []                                              # nothing left: nothing is loaded
