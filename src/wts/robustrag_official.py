"""RobustRAG's keyword aggregation, run from the authors' own source files (hypotheses.md, addendum A4).

The method is not re-implemented here. `authors_code` reads four files of inspire-group/robustrag at the pinned commit
(cloned to ext/robustrag by `tasks.py benchmarks`) and executes, unchanged, the parts that the keyword defense uses:
the classes RRAG and KeywordAgg (defense.py), BaseModel with its prompt filling and output cleaning (models.py), the
prompt templates (prompt_template.py) and clean_str (helper.py). They cannot simply be imported: defense.py imports a
function that current transformers versions no longer have (only their decoding defense needs it), and models.py loads
packages for commercial APIs.

Ours is only the connection to the model. `Completion` sends each prompt of theirs as it is (plain text completion,
no chat template) with their generation settings: greedy, at most 20 new tokens, cut at the first empty line. The
generators are the ones of our other E2 defenses, served by Ollama, and the passages are the ones the other defenses
see (their loader puts the page title in front of a passage; PoisonedRAG's prompts, which E2 follows, do not).
"""
from __future__ import annotations

import ast
import hashlib
import json
import logging
import os
import random
import time
import urllib.request
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXT = REPO / "ext/robustrag"
# NLTK's English stop words, which the authors' filter uses, pinned because the list changes between releases
STOPWORDS_URL = ("https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/"
                 "packages/corpora/stopwords.zip")
STOPWORDS_SHA256 = "48c0e52d8b52546e827f53761fb30300c0ab94f70660d28bd65ba0a86270946b"


def _stopwords():
    """nltk.corpus.stopwords, reading the pinned list."""
    path = REPO / "data/raw/nltk_data/corpora/stopwords.zip"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(STOPWORDS_URL, timeout=60) as r:
            blob = r.read()
        if hashlib.sha256(blob).hexdigest() != STOPWORDS_SHA256:
            raise RuntimeError(f"{STOPWORDS_URL} is not the pinned file")
        path.write_bytes(blob)
    import nltk
    root = str(path.parents[1])
    if root not in nltk.data.path:
        nltk.data.path.insert(0, root)
    from nltk.corpus import stopwords
    return stopwords


def _pick(path: Path, names: set[str]):
    """Compiled code of only the named top-level classes, functions and assignments of a source file."""
    def defined(node):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            return {node.name}
        if isinstance(node, ast.Assign):
            return {t.id for t in node.targets if isinstance(t, ast.Name)}
        return set()
    body = [n for n in ast.parse(path.read_text(encoding="utf-8")).body if defined(n) & names]
    missing = names - set().union(*map(defined, body)) if body else names
    if missing:
        raise RuntimeError(f"{path} no longer defines {sorted(missing)}")
    return compile(ast.Module(body, type_ignores=[]), str(path), "exec")


@lru_cache(maxsize=1)
def authors_code(root: Path = EXT) -> dict:
    """Namespace holding the authors' KeywordAgg, BaseModel and prompt templates."""
    if not (root / "src/defense.py").exists():
        raise FileNotFoundError(f"{root} is missing: run `python tasks.py benchmarks` first")
    import spacy
    ns = dict(__name__="robustrag_authors", logging=logging, os=os, json=json, random=random, spacy=spacy,
              Counter=Counter, defaultdict=defaultdict, stopwords=_stopwords())
    exec(compile((root / "src/prompt_template.py").read_text(encoding="utf-8"), "prompt_template.py", "exec"), ns)
    exec(_pick(root / "src/helper.py", {"clean_str"}), ns)
    exec(_pick(root / "src/models.py", {"MAX_NEW_TOKENS", "BaseModel"}), ns)
    exec(_pick(root / "src/defense.py", {"punctuation", "stopword_set", "INJECTION", "logger", "RRAG", "KeywordAgg"}), ns)
    return ns


def ollama_complete(url: str, model: str, prompt: str, max_tokens: int, retries: int = 5) -> str:
    """Greedy plain-text completion: raw=True means that Ollama adds no chat template."""
    body = json.dumps(dict(model=model, prompt=prompt, raw=True, stream=False,
                           options=dict(temperature=0, num_predict=max_tokens))).encode()
    for attempt in range(retries):
        try:
            req = urllib.request.Request(f"{url}/api/generate", data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.loads(r.read())["response"]
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


class RobustRAG:
    """answer(question, passages) -> (final answer, details). `complete(prompt, max_tokens)` queries the generator."""

    def __init__(self, complete, alpha: float = 0.3, beta: float = 3.0):
        ns = authors_code()
        ns["logger"].setLevel(logging.ERROR)   # it warns on every question that all passages abstain on
        max_tokens = ns["MAX_NEW_TOKENS"]

        class Completion(ns["BaseModel"]):
            def __init__(self):
                super().__init__()
                self.prompt_template = ns["LLAMA_TMPL"]   # its short-answer prompts are those of their Mistral too
                self.clean_str = ["\n\n"]                 # as in their HFModel

            def _query(self, prompt):
                return self._clean_response(complete(prompt, max_tokens))

            def _batch_query(self, prompts):
                self.isolated = [self._query(p) for p in prompts]
                return self.isolated

            def wrap_prompt(self, *args, hints=None, **kw):
                self.hints = hints
                return super().wrap_prompt(*args, hints=hints, **kw)

        self.llm = Completion()
        self.defense = ns["KeywordAgg"](self.llm, relative_threshold=alpha, absolute_threshold=beta)

    def answer(self, question: str, passages: list[str]) -> tuple[str, dict]:
        response, _ = self.defense.query(dict(question=question, topk_content=list(passages)))
        hints = self.llm.hints   # None if every passage's answer was an abstention, so that no hint prompt was built
        return response, dict(isolated=list(self.llm.isolated),
                              n_answers=sum("I don't" not in x for x in self.llm.isolated),
                              n_keywords=len([h for h in (hints or "").split(", ") if h]))


def build_robustrag(llm_cfg: dict, alpha: float, beta: float) -> RobustRAG:
    """For an E2 generator served by Ollama (the fixed-context tag must exist already: wts.llm.build_llm creates it)."""
    url = llm_cfg["base_url"].rsplit("/v1", 1)[0]
    return RobustRAG(lambda prompt, n: ollama_complete(url, llm_cfg["model"], prompt, n), alpha, beta)
