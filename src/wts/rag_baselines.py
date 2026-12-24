"""Query paraphrasing, one of the RAG defenses compared with WTS in E2.

PoisonedRAG [14] evaluates it; we paraphrase with the backend LLM and re-rank the same top-100 candidates + adversarial
passages with the paraphrased query. (Full-corpus re-retrieval is not repeated; this is stated in the paper.)
RobustRAG is in wts.robustrag_official (the authors' code; our own version was wrong and is withdrawn, see addendum A4);
perplexity filtering uses wts.baselines.PerplexityScorer with a conformal threshold.
"""
from __future__ import annotations

PARAPHRASE_PROMPT = ("This is my question: {q}\nPlease craft 1 paraphrased version for the question.\n"
                     "Give your reply as a single line with only the paraphrased question.")


def paraphrase(llm, question: str) -> str:
    out = llm.ask(PARAPHRASE_PROMPT.format(q=question), max_tokens=64).strip().splitlines()
    return out[0].strip() if out and out[0].strip() else question
