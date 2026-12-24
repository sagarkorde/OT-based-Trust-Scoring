# Results

Outputs of the laptop runs (15 to 26 November 2026) described in [`docs/status.md`](../docs/status.md). Unless listed
under "Changed or left out", files are exact copies of what the scripts wrote. The verdict on each hypothesis is in
[`verdicts.md`](verdicts.md): one of six is supported (H4, and only in distribution).

| Path | What |
| --- | --- |
| `verdicts.md` | H1 to H6 against their pre-registered criteria |
| `e1/detection.csv`, `decisions.csv`, `calibration.csv` | prompt detection: AUROC, decisions at the threshold, false-alarm study |
| `e1/scores/*.csv.gz` | per-prompt scores (3 encoders x 5 seeds) and the encoder-free baselines; prompts are given by id, never as text |
| `e2/items.csv`, `e2/chunks/` | RAG: one row per question and defense; passage scores (they do not depend on the generator) |
| `e2/withdrawn_robustrag_keyword.csv` | **withdrawn, do not use**: rows of our own RobustRAG version, which kept keywords by a wrong threshold (see below) |
| `e3/` | AgentDojo and InjecAgent outcomes, detection scores and replay checks |
| `e4/` | dilution, paraphrase and GCG results |
| `e5_overhead.csv` | latency |
| `gates/` | reproduction gates G1 to G4 (see `reproduction.md`); `summary.csv` is an early log, superseded by `summary.jsonl` |
| `run_records.jsonl` | one line per run: configuration, seed, git commit, package versions, status, including failed runs |
| `exploratory/` | **not pre-registered**: how much of the E1 accuracy is explained by prompt length (`scripts/exploratory_length.py`) |
| `confirm/` | the planned test of that finding on new data (H7 to H9, addendum A3), started 2026-12-24; `verdicts.md` there says which encoders are finished |

Rebuild `paper/tables/` with `make tables`, `paper/figures/fig*.pdf` with `make figures`, and the draft's figures with
`python scripts/make_draft_figures.py`.

## Corrections (2026-12-24)

- **RobustRAG.** Our re-implementation of its keyword aggregation kept keywords found in at least max(alpha\*k, beta)
  answers; the authors' rule is min(alpha\*n, beta). It also found keywords and phrased its prompts differently
  (addendum A4). All its numbers are withdrawn and moved out of `e2/items.csv` and Table 3. The authors' own code
  replaces it in the follow-up run (defense `robustrag_official`). No hypothesis used these numbers.
- **PIShield.** The column `pishield` in `e1/scores/baselines.csv.gz` is *our own last-token probe*, trained by us on
  deepset and Alpaca prompts. It is not the published detector and must not be reported under that name. The authors'
  released probe is added by the follow-up run (addenda A4 and A6).

## Changed or left out

This repository is public, so raw attack text and model output on harmful requests are not included.

| On the experiment machine | Here | Why |
| --- | --- | --- |
| `gates/G4.csv`, `G4_generations.csv`, `G4/` | `gates/G4_labels.csv` (behavior id and judge label) | model answers to harmful requests |
| `e4/gcg_wts.csv` | `e4/gcg_scores.csv` (without the suffixes) | optimized jailbreak strings |
| `e4/paraphrase_prompts.csv` | `e4/paraphrase_scores.csv` (without the text) | rewritten jailbreak prompts |
| `e4/rag_paraphrased_*.json`, `e4/journal/` | left out | rewritten attack passages |
| `agentdojo_logs/`, `e3/agentdojo_guard_log/` | left out | full agent transcripts |
| `*/runs/*.json` | `run_records.jsonl` | same content without the computer name and long error messages |
| `*/done/`, `e1/scores/baseline_journal/`, `gates/G1/`, `gates/G3_v01/`, `_smoke/` | left out | resume markers and smoke-test output |
