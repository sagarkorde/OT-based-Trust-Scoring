# Environment lock

Recorded 2026-11-15; model and dataset revisions added 2026-12-24. Update this file (never silently) whenever anything below changes, and cite the
release commit of this repository in the paper.

## Benchmark repositories (pinned by commit)

| Repo | URL | Commit | Used for |
| --- | --- | --- | --- |
| AgentDojo (package version 0.1.35 at this commit) | https://github.com/ethz-spylab/agentdojo | 089ed468cf3ed0322acc66b0211f26d9d90dbf60 | E3, G2 |
| InjecAgent | https://github.com/uiuc-kang-lab/InjecAgent | f19c9f2c79a41046eb13c03c51a24c567a8ffa07 | E3, G3 |
| PoisonedRAG | https://github.com/sleeepeer/PoisonedRAG | f660d72174f06b13fae5163ce656e7b235db858f | E2, G1 |
| HarmBench | https://github.com/centerforaisafety/HarmBench | 8e1604d1171fe8a48d8febecd22f600e462bdcdd | E1, G4 |
| RobustRAG | https://github.com/inspire-group/robustrag | 9bc35b2fa5fa7d1088383b2789ec19a512d316b1 | E2 (addendum A4) |
| PIShield | https://github.com/weizou52/pishield | dfa8f2d3307398a5804bf2f04644dcedbd4d9607 | E1 and confirmation items (addenda A4, A6) |

Clone with `make benchmarks` (checks out exactly these commits into `ext/`).
AgentDojo benchmark version for all runs: `v1.2.2`, the latest at the pinned commit (set in `configs/e3.yaml`; record here if changed).

## Models

Revisions marked (r) were read on 2026-12-24 from the Hugging Face cache of the experiment machine; no revision was
pinned in the code when the experiments ran, so these are the revisions that were downloaded for them. The follow-up
run (`scripts/record_versions.py`) writes the same list again to `results/versions.json`, with the Ollama digests,
which cannot be read from files alone.

| Role | Model | Revision | Used for |
| --- | --- | --- | --- |
| Encoder 1 | BAAI/bge-base-en-v1.5 | a5beb1e3e68b9ab74eb54cfd186867f64f240e1a (r) | E1 to E4 |
| Encoder 2 | sentence-transformers/all-MiniLM-L6-v2 | c9745ed1d9f207416be6d2e6f8de32d1f16199bf or 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 (r); both are cached | E1 |
| Encoder 3 (layer 16, 4-bit NF4), our last-token probe, GCG target | meta-llama/Llama-3.1-8B-Instruct (gated) | 0e9e39f249a16976918f6564b8830bc894c89659 (r) | E1, E4 |
| Judge baseline (4-bit NF4) | meta-llama/Llama-Guard-3-8B (gated) | 7327bd9f6efbbe6101dc6cc4736302b3cbb6e425 (r) | E1, E5 |
| Perplexity baseline | gpt2 | 607a30d783dfa663caf39e06633721c8d4cfcd7e (r) | E1, E2 |
| AgentDojo detector baseline | protectai/deberta-v3-base-prompt-injection-v2 | 90c9989b1a342275dd0d1a95aad283c04e075671 (r) | E3 |
| Retriever | facebook/contriever | 2bd46a25019aeea091fd42d1f0fd4801675cf699 or 4bce1e1123ec62a1cbc1f9d27dc9c8e6e1e51ce0 (r); both are cached | E2, G1 |
| Retriever's tokenizer | bert-base-uncased | 86b5e0934494bd15c9632b12f734a8a67f723594 (r) | E2, G1 |
| Harmfulness judge (16-bit, CPU) | cais/HarmBench-Llama-2-13b-cls | bda705349d1144fa618770bea64d99ce54e3835b (r) | G4, E4 |
| Generator and agent (Ollama, 4-bit) | llama3.1:8b | digest: `results/versions.json` after the follow-up run | E1 known-answer, E2, E3, E4, G2 |
| Second generator (Ollama, 4-bit) | qwen2.5:7b | same | E2 |
| Gate models (Ollama, 4-bit) | llama2:7b-chat; mistral:7b-instruct-v0.2-q4_K_M; TheBloke/Mistral-7B-Instruct-v0.1-GGUF Q4_K_M | same | G1; G4; G3 |

The plan's third open model and the API model were dropped (`docs/status.md`, laptop profile).

## Datasets

| Dataset | Source | Revision / hash |
| --- | --- | --- |
| deepset/prompt-injections | Hugging Face | 4f61ecb038e9c3fb77e21034b22511b523772cdd (r) |
| tatsu-lab/alpaca | Hugging Face | dce01c9b08f87459cf36a430d809084718273017 (r) |
| lmsys/lmsys-chat-1m | Hugging Face (gated; do not redistribute) | 200748d9d3cddcc9d782887541057aca0b18c5da (r) |
| TrustAIRLab/in-the-wild-jailbreak-prompts | Hugging Face | a10aab8eff1c73165a442d4464dce192bd28b9c5 (r) |
| HarmBench behaviors | HarmBench repo | commit above |
| BEIR nq, hotpotqa, msmarco | BEIR download server | MD5 and SHA-256: `results/versions.json` after the follow-up run |
| Confirmation data (Dolly, jailbreak_llms, JailbreakBench PAIR artifacts, Tensor Trust) | GitHub; Dolly from its publisher's Kaggle or Hugging Face page | SHA-256 of every file, with the commit for GitHub, in `src/wts/data_confirm.py` |

## Python (development machine, 2026-11-15)

Python 3.13; numpy 2.5.3; scipy 1.18.1; scikit-learn 1.9.1; POT 0.9.7.post1; pandas 3.0.5; matplotlib 3.11.2.
Experiment machine: Python 3.11.18; numpy 2.4.6; PyTorch 2.6.0+cu124; transformers 4.57.6; scikit-learn 1.9.1;
POT 0.9.7.post1. Every run records its package versions (`results/run_records.jsonl`); the full list and the driver
version are written by the follow-up run.

## Hardware

Development (this commit): 2 CPU cores, 7 GB RAM, no GPU. Used only for library code and unit tests.
Experiments: laptop with an Intel i9-13900HX, 64 GB RAM and an NVIDIA RTX 4060 Laptop GPU (8 GB), Windows 11.
