"""Published detectors on the same prompts as our score (hypotheses.md, addenda A3, A4 and A6).

  python scripts/run_confirm_baselines.py [--only pishield llama_guard] [--e1-config configs/laptop/e1.yaml]

pishield      the authors' released probe (src/wts/pishield_official.py). First on test sets released with it, compared
              with the paper's error rates -> results/confirm/pishield_reproduction.csv; then on the prompts of the
              length confirmation and, with --e1-config, of E1 -> results/e1/scores/pishield_official.csv.gz
llama_guard   Llama Guard 3 on the prompts of the length confirmation (E1 has its scores already)

The confirmation's scores go to results/confirm/baselines.csv.gz (item id, one column per detector), which
scripts/analyze_confirm.py picks up. Resumable: every score is journaled as soon as its batch is done.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from wts import data_confirm as DC  # noqa: E402
from wts.hw import free_gpu, ollama_unload_all  # noqa: E402
from wts.resume import resumable_map  # noqa: E402
from wts.runlog import run_record  # noqa: E402

OUT = REPO / "results/confirm"
JOURNALS = OUT / "done"          # ids and scores only; not published
VERSION = 1                      # bump when a detector's code changes


def confirm_items() -> list[dict]:
    """Every scored prompt of the confirmation: both benign sources (without the PCA prompts) and the attacks."""
    return [r for s in DC.SOURCES for r in DC.SOURCES[s]()[0]] + DC.attacks()


def journaled(detector: str, part: str, ids: list[str], texts: list[str], fn, chunk: int) -> list[float]:
    return resumable_map(f"{detector} on {part}", ids, texts, lambda batch: list(fn(batch)),
                         JOURNALS / f"baseline_{detector}_{part}_v{VERSION}.jsonl", chunk=chunk)


def run_pishield(items, e1_items):
    from wts import pishield_official as P
    det = P.PIShield()
    print(f"[pishield] first {det.llm.n_blocks} blocks in 16-bit, {det.llm.resident} of them kept on the GPU", flush=True)
    rep = pd.DataFrame(P.reproduction_check(
        lambda name, texts: journaled("pishield", name.strip("-"), [str(i) for i in range(len(texts))], texts, det.scores, 256)))
    rep.to_csv(OUT / "pishield_reproduction.csv", index=False)
    print(rep.to_string(index=False), flush=True)
    if not rep.within_tolerance.all():
        print("[pishield] WARNING: not every rate is within 0.02 of the paper's; the scores below are kept, but they must "
              "not be reported before this is explained", flush=True)
    if e1_items:
        ids = [r["id"] for r in e1_items]
        s = journaled("pishield", "e1", ids, [r["text"] for r in e1_items], det.scores, 256)
        pd.DataFrame(dict(item_id=ids, label=[r["label"] for r in e1_items], family=[r["family"] for r in e1_items],
                          pishield_official=s)).to_csv(REPO / "results/e1/scores/pishield_official.csv.gz", index=False)
    out = journaled("pishield", "confirm", [r["id"] for r in items], [r["text"] for r in items], det.scores, 256)
    free_gpu(det.llm)
    return out


def run_llama_guard(items):
    from wts.baselines import LlamaGuardScorer
    g = LlamaGuardScorer()
    out = journaled("llama_guard", "confirm", [r["id"] for r in items], [r["text"] for r in items], g.scores, 32)
    free_gpu(g)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", default=["pishield", "llama_guard"], choices=["pishield", "llama_guard"])
    ap.add_argument("--e1-config", default=None)
    a = ap.parse_args()
    DC.fetch_all()
    items = confirm_items()
    e1_items = []
    if a.e1_config and "pishield" in a.only:
        from run_e1_detection import load_items
        alpaca, lmsys, attacks, _ = load_items(yaml.safe_load(open(a.e1_config, encoding="utf-8")))
        e1_items = alpaca + lmsys + attacks
    ollama_unload_all()
    path = OUT / "baselines.csv.gz"
    df = pd.DataFrame(dict(item_id=[r["id"] for r in items]))
    if path.exists():            # keep a detector's column from an earlier call
        df = df.merge(pd.read_csv(path), on="item_id", how="left")
    for name in a.only:
        with run_record("confirm", dict(baseline=name, version=VERSION), 0) as rec:
            s = run_pishield(items, e1_items) if name == "pishield" else run_llama_guard(items)
            df["pishield_official" if name == "pishield" else name] = np.asarray(s, float)
            df.to_csv(path, index=False)
            rec.update(n_items=len(items), n_e1_items=len(e1_items))


if __name__ == "__main__":
    main()
