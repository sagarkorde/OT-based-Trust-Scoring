"""Does loading only the first blocks give the real model's hidden states? Run once on the GPU machine.

Encodes eight Dolly prompts, one at a time, with the complete Llama-3.1-8B-Instruct in 4-bit (as E1 did) and with only
its first 16 blocks (as the confirmation does). Writes results/confirm/loader_check.json and exits with an error if
the token vectors differ by more than 1% (largest relative difference in length over all tokens).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from wts import data_confirm as DC  # noqa: E402
from wts.encoders import LLMLayerEncoder  # noqa: E402
from wts.hw import free_gpu, ollama_unload_all, quant_mode  # noqa: E402
from wts.partial_llm import FirstBlocks  # noqa: E402

MODEL, REVISION, LAYER = "meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659", 16


def main():
    out = REPO / "results/confirm/loader_check.json"
    if out.exists() and json.loads(out.read_text())["passed"]:
        print(f"[loader check] passed earlier: {out.read_text()}")
        return
    if quant_mode() != "4bit":
        raise SystemExit("the comparison is with E1's 4-bit model: run it through tasks.py --profile laptop")
    DC.fetch_all()
    texts = [r["text"] for r in DC.SOURCES["D"]()[1][:8]]   # prompts used for nothing but fitting the PCA
    ollama_unload_all()
    full = LLMLayerEncoder(MODEL, layer=LAYER, revision=REVISION)
    want = full.raw_many(texts, batch_size=1)
    free_gpu(full)
    part = FirstBlocks(MODEL, LAYER, quant="4bit", revision=REVISION, batch_tokens=1)   # one text per batch
    got = dict(part.states(texts))
    free_gpu(part)
    diff = [float((np.linalg.norm(got[i] - w, axis=1) / np.linalg.norm(w, axis=1)).max()) for i, w in enumerate(want)]
    rec = dict(passed=max(diff) <= 0.01, largest_relative_difference=max(diff), per_text=diff,
               tokens=[len(w) for w in want], model=MODEL, revision=REVISION, layer=LAYER, quant="4bit NF4")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(f"[loader check] {'passed' if rec['passed'] else 'FAILED'}: largest relative difference {max(diff):.2e}")
    if not rec["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
