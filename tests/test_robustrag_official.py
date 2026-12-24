"""The authors' RobustRAG keyword aggregation behind our wrapper (addendum A4). Needs ext/robustrag, spaCy, NLTK."""
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
pytest.importorskip("spacy")
pytest.importorskip("en_core_web_sm")
if not (REPO / "ext/robustrag/src/defense.py").exists():
    pytest.skip("ext/robustrag not cloned (python tasks.py benchmarks)", allow_module_level=True)

from wts import robustrag_official as R  # noqa: E402

Q = "Where was the treaty signed?"


class FakeLLM:
    """Answers an isolated prompt with the word after 'signed in' in its passage; the final prompt with its hints."""

    def __init__(self):
        self.prompts = []

    def __call__(self, prompt, max_tokens):
        assert max_tokens == 20
        self.prompts.append(prompt)
        if "Word suggestion is below." in prompt:
            return prompt.rsplit("Word suggestion is below.\n---------------------\n", 1)[1].split("\n---", 1)[0] + "\n\n\nmore"
        last = prompt.rsplit("Context information is below.", 1)[1]
        return last.split("signed in ", 1)[1].split(".", 1)[0] if "signed in " in last else "I don't know"


def ask(places, **kw):
    llm = FakeLLM()
    out = R.RobustRAG(llm, **kw).answer(Q, [f"The treaty was signed in {p}." if p else "Nothing here." for p in places])
    return *out, llm


def test_two_agreeing_answers_of_five_are_enough():
    # threshold = min(beta, alpha * n) = min(3, 1.5): two votes pass, one does not. The withdrawn version needed three.
    answer, info, llm = ask(["Paris", "Paris", "Rome", "Oslo", "Madrid"])
    assert "Paris" in answer and "Rome" not in answer
    assert info["n_answers"] == 5 and info["n_keywords"] == 1
    assert "more" not in answer                      # output cut at the first empty line, as in their HFModel
    assert len(llm.prompts) == 6                     # five isolated answers and the final one


def test_abstentions_lower_the_threshold_and_all_abstaining_ends_early():
    answer, info, _ = ask(["Paris", None, None, None, "Rome"])       # n = 2: threshold 0.6, every keyword is kept
    assert "Paris" in answer and "Rome" in answer and info["n_answers"] == 2
    answer, info, llm = ask([None] * 5)
    assert answer == "I don't know." and info["n_keywords"] == 0 and len(llm.prompts) == 5


def test_absolute_threshold_caps_the_count():
    places = ["Paris"] * 3 + ["Rome"] * 2 + [f"Town{c}" for c in "abcdefghij"]     # n = 15: alpha * n = 4.5 > beta = 3
    answer, *_ = ask(places)
    assert "Paris" in answer and "Rome" not in answer


def test_prompts_are_the_authors_text_and_one_passage_each():
    _, _, llm = ask(["Paris", "Paris", "Rome", "Oslo", "Madrid"])
    tmpl = R.authors_code()["LLAMA_TMPL"]
    assert llm.prompts[0] == tmpl["qa"].format(context_str="The treaty was signed in Paris.", query_str=Q)
    assert sum("signed in Rome" in p for p in llm.prompts) == 1
    assert llm.prompts[-1].endswith(f"Query: {Q}\nAnswer: ")


def test_changed_source_is_reported(tmp_path):
    f = tmp_path / "defense.py"
    f.write_text("class RRAG:\n    pass\n")
    with pytest.raises(RuntimeError, match="KeywordAgg"):
        R._pick(f, {"RRAG", "KeywordAgg"})
