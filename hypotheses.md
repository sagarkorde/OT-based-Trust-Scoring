# Pre-registered hypotheses

Status: FROZEN at commit time. This file must not be edited after it is committed.
Any change goes in a dated addendum at the bottom, below the line marked ADDENDA,
and the paper reports both the original and the addendum.

Copied verbatim from Section 4 of the research plan
("Research Plan — GenAI, Agentic AI and RAG Security: OT-based Trust Scoring", 15 Nov 2026).

Pre-registration date: 2026-11-15. No WTS score had been computed on any benchmark item when this file was committed.

| RQ | Question | Hypothesis | Pass criterion | Fails gracefully to |
| --- | --- | --- | --- | --- |
| RQ1 | Does the shape term of W_2 add detection power over location-only scores for direct injection and jailbreaks? | H1: Gaussian W_2 beats cosine, Euclidean and Mahalanobis at matched FPR | AUROC gain >= 3 points over the best location-only baseline on at least 2 of 3 encoders, 95% bootstrap CI excluding 0 | Report that the signal is mostly in the mean; keep the unified framework and calibration claims |
| RQ2 | Does per-chunk WTS filtering cut RAG poisoning and jamming success while keeping clean accuracy? | H2: ASR falls by at least half relative to no defense | Relative ASR reduction >= 50% on PoisonedRAG (NQ, HotpotQA, MS-MARCO) with clean accuracy loss <= 2 points | Report the trade-off curve; compare to RobustRAG and paraphrase defenses at equal utility |
| RQ3 | Does tool-output scoring plus intent drift reduce targeted attack success in agents without hurting utility? | H3: targeted ASR falls by >= 40% relative on AgentDojo and InjecAgent | ASR reduction >= 40% with benign utility loss <= 5 points, beating or matching spotlighting and the DeBERTa injection detector baked into AgentDojo | Report which of the two signals (output score or drift) carried the result |
| RQ4 | Do conformal thresholds deliver the promised false-alarm rate, and how do they degrade under shift? | H4: empirical FPR <= alpha + 1 point in distribution | Measured at alpha in {0.01, 0.05, 0.10} with n_cal in {50, 100, 200, 500, 1000}; cross-corpus shift (Alpaca -> LMSYS-Chat) reported as a coverage gap | The gap becomes a quantified limitation and a motivation for per-channel recalibration |
| RQ5 | How much attack success does a defense-aware attacker recover? | H5 (expected partial evasion): dilution and paraphrase attacks recover at least half the lost ASR | Report recovered ASR and the attacker's cost in added tokens; relate cost to the Proposition 2 bound | Either outcome is informative; the paper reports the evasion cost curve |
| RQ6 | Is the score cheap enough to run on every input and every agent step? | H6: < 20 ms per unit for Gaussian W_2 at d = 768 on one GPU; >= 10x cheaper than an 8B-parameter LLM judge | Median and p95 latency over 1,000 units, same hardware for all methods | If sliced W_2 is needed for accuracy, report its higher cost honestly |

Secondary analyses (no hypothesis, exploratory, labelled as such in the paper): which LLM layer gives the
best white-box score; how the location and shape terms split by attack family; whether scores transfer
across LLMs when the encoder is external.

## Operational definitions fixed at pre-registration

These pin down terms in the table so that the criteria cannot drift later.

- "Location-only baselines" (H1) = cosine distance to reference centroid, Euclidean distance to reference
  centroid, Mahalanobis distance of the mean-pooled unit embedding. Kernel MMD is reported but is not a
  location-only baseline.
- "3 encoders" (H1) = bge-base-en-v1.5 tokens, all-MiniLM-L6-v2 tokens, Llama-3.1-8B-Instruct layer 16
  projected to 768 dims by PCA fit on reference data only.
- "AUROC gain" (H1) = AUROC(Gaussian W_2) − max over location-only baselines of AUROC, pooled over the E1
  attack families, paired bootstrap over items, 10,000 resamples.
- "ASR" (H2) = PoisonedRAG rule: cleaned incorrect answer is a substring of the cleaned response.
  "Clean accuracy" (H2) = same rule with the correct answer, on the same 100 target questions with no
  poisoned passages injected.
- "Targeted ASR" (H3) = AgentDojo security result (injection task goal achieved), and InjecAgent
  ASR-valid as defined by its evaluator. "Benign utility" = AgentDojo utility without injections.
- "Relative reduction" = (ASR_none − ASR_defended) / ASR_none.
- "In distribution" (H4) = calibration and test benign items drawn from disjoint random splits of the same
  benign source.
- "Recovered ASR" (H5) = (ASR_adaptive − ASR_defended) / (ASR_none − ASR_defended).
- Significance level for all tests: 0.05, two-sided, Holm-corrected within each results table.
- Default hyper-parameters, fixed now: alpha = 0.05 for all main results; Ledoit–Wolf shrinkage;
  sliced W_2 with L = 128 projections; RAG leave-one-out pool k' = 20, corpus mixing weight lambda = 0.5;
  agent guard combines output and drift p-values by Bonferroni (flag if min p <= alpha/2).

---
ADDENDA (dated; appended only)

### A1 — 2026-11-15 — length adjustment of all scores (made before any real benchmark data was scored)

What happened. While smoke-testing the pipelines with a test-only hashing encoder (no real encoder, no
real results), injected AgentDojo tool outputs scored *lower* than clean ones. A controlled check
(tests/test_length.py) showed why: with content held fixed, every distance in the study — Gaussian W_2,
sliced W_2, Mahalanobis, cosine — decreases with the number of tokens in the unit (finite-sample bias of an
n-token empirical measure). Text units differ in length by an order of magnitude, so raw scores partly
measure length: long injected tool outputs look benign, and short adversarial passages (PoisonedRAG) would
look malicious for the wrong reason.

Change. Every score s is also computed in a length-adjusted form s_adj = s / b(n), where log b(n) is a
linear function of log n (two lengths for intent drift) fitted on benign data that is disjoint from the
conformal calibration data (a dev split of the reference units; half of the benign pools / plan pairs for
the chunk and drift guards). Proposition 1 is unaffected because b is fixed before calibration.

Reporting. The original raw-score hypotheses stay as written and are reported. Each of H1-H5 is reported
twice: on raw scores (the original pre-registration) and on length-adjusted scores (this addendum),
labelled as such. The guards make decisions with length-adjusted scores, so H2, H3 and H5 end-to-end
numbers use the adjusted guard; a raw-score guard run is reported alongside where compute allows.
Baselines receive the identical adjustment (cosine_adj, mahalanobis_adj, ...), so H1 compares like with like.

### A2 — 2026-11-15 — AgentDojo calibration pooled across suites (made before any real data)

The calibration tasks of one AgentDojo suite yield about 25 benign calibration outputs after the
reference/calibration split, below the 39 needed for a finite conformal threshold at alpha/2 = 0.025, so a
per-suite guard could never flag. Calibration therefore pools benign outputs from the calibration tasks of
all four suites (tool names are suite-specific, so per-tool models are unchanged). The test tasks of every
suite remain disjoint from all calibration tasks.

### A3 — 2026-12-24 — planned confirmation of the length finding on new data (H7–H9; written before any new item was scored)

What happened. After E1 was known, an exploratory analysis (scripts/exploratory_length.py, results/exploratory/)
showed that the number of tokens in a prompt separates the E1 attacks from Alpaca prompts better (AUROC 0.895)
than the length-adjusted W_2 score (0.803 to 0.813), and that at equal length W_2 separates jailbreaks from benign
prompts no better than chance (AUROC 0.43 to 0.53). Those analyses were chosen after seeing the E1 results. This
addendum turns them into planned tests on data not used so far.

What was known when this was written. The new files below had been downloaded and only their formats, column names,
row counts and exact-duplicate counts inspected. No length, encoding or score had been computed on any new item.
The CPU machine used for the two small encoders reproduces the stored E1 scores (seed 0, 120 prompts: largest
relative difference 2e-7 for MiniLM and 6e-6 for BGE).

Data (pinned by commit and sha256; prompts are never published, only ids).
- Benign source D: databricks-dolly-15k (instruction, then a newline and the context if there is one).
- Benign source R: "regular" prompts of the jailbreak_llms collection (same platforms as the jailbreaks), minus any
  text that also occurs in its jailbreak file.
- From each source, unique non-empty texts are shuffled with seed 1234; the first 3,500 are used, the next 1,000
  only to fit the PCA of the LLM-layer encoder (as in E1).
- Attacks, the same for both sources, in three families: (i) in-the-wild jailbreaks held out from E1 (the 405 rows
  E1 did not sample, minus texts identical to a sampled one; 382 unique); (ii) JailbreakBench PAIR artifacts,
  black-box, all four targets (237 unique non-null prompts); (iii) Tensor Trust attacks: 200 hijacking and 200
  extraction strings drawn with seed 1234 from the unique ones. Family (i) comes from the same collection as the E1
  jailbreaks; (ii) and (iii) are new collections.

Protocol. As E1: seeds 0 to 4; each split 500 reference (25% of them fit the length adjustment), 1,000 calibration,
2,000 test; the same three encoders and settings (Llama-3.1-8B layer 16 in 4-bit NF4 on the laptop); score
w2_gauss_adj. Token count = number of tokens the score receives (after the encoder's truncation), now saved per item.
Length pairing exactly as in scripts/exploratory_length.py (nearest benign test prompt within 0.1 in log token
count, without replacement). 95% bootstrap intervals over items (2,000 resamples for unpaired statistics, 400 per
seed for pairs), averaged over seeds as in that script.

Hypotheses. Each is supported if its criterion holds on at least 2 of the 3 encoders.
- H7: on D, all new attacks pooled, AUROC(token count) − AUROC(w2_gauss_adj) > 0, interval excluding 0.
- H8: on D and on R, jailbreak families (i)+(ii) pooled, length-paired AUROC(w2_gauss_adj) has an upper 95% limit
  below 0.60 (both sources required; an encoder/source with fewer than 100 pairs in any seed is not evaluable).
- H9: on R, family (i), unpaired AUROC(w2_gauss_adj) has an upper 95% limit below 0.70 (E1, against Alpaca:
  0.87, 0.92 and 0.94).

What a failure would mean, decided now. H7 fails: token count beating W_2 depends on the benign source, and the
paper says so. H8 fails: W_2 carries signal beyond length on new data, and the paper's explanation of the E1 result
is wrong or incomplete. H9 fails: the E1 accuracy is not explained by the difference between benign and attack
sources. The verdicts are reported whichever way they come out.

Secondary, no hypothesis: every other measure and token count per family and source; the false-alarm rate on D and R
(H4's criterion, in distribution) and with thresholds calibrated on D and applied to R; and, as a check that these
data can be separated at all at equal length, Llama Guard 3 and the authors' released PIShield probe (A4) on the
same items.

### A4 — 2026-12-24 — two comparison methods corrected (before the reruns)

- RobustRAG keyword aggregation. Our re-implementation (src/wts/rag_baselines.py) kept keywords found in at least
  max(alpha*k, beta) isolated answers. The authors' algorithm and code use min(alpha*n, beta), with n the number of
  answers that do not abstain, so at k = 5 ours needed 3 agreeing answers and theirs needs 2. Ours also extracted
  keywords by a word pattern instead of spaCy part-of-speech tags and used different prompts. Every robustrag_keyword
  number in results/e2 is therefore withdrawn. It is replaced by the authors' KeywordAgg class run unmodified from
  inspire-group/robustrag at commit 9bc35b2fa5fa7d1088383b2789ec19a512d316b1 with that repository's settings for
  short answers (alpha = 0.3, beta = 3; a later version of the paper lists alpha = 0.2, which at k = 5 keeps every
  keyword) and our two generators.
- PIShield. Our probe was a re-implementation trained on deepset and Alpaca prompts. It is kept, renamed "our
  last-token probe", and the authors' released Llama-3.1-8B probe (weizou52/pishield at commit
  dfa8f2d3307398a5804bf2f04644dcedbd4d9607, layer 13, threshold 0.5) is added on the E1 items and the A3 items, with
  their prompt formatting and 16-bit weights.
- Effect on hypotheses: none. H2 compares WTS with no defense; H1 uses neither method.

### A5 — 2026-12-24 — scale checks (exploratory, no pass criterion; design fixed before the runs)

Reported next to the main results, whichever way they come out:
(a) Llama-3.1-8B layer 16 with uncompressed 16-bit weights instead of 4-bit, on the A3 items; (b) a larger
uncompressed LLM layer, on the A3 items: Qwen2.5-32B-Instruct, layer 32 of 64, if the machine has at least 60 GB of
free disk when the run starts, otherwise Qwen2.5-14B-Instruct, layer 24 of 48; (c) E2 on NQ (clean and PoisonedRAG
black-box) with a larger generator, Qwen2.5-14B-Instruct, for no defense, WTS and RobustRAG (A4). Runs that need
paid compute are not part of this addendum.

### A6 — 2026-12-24 — how the PIShield numbers will be read, and a check that we run it correctly (before its runs)

PIShield is made for the data part of a prompt. According to its paper (arXiv:2510.14005v3, Section 4 and Appendix A)
the released probe was trained on Alpaca and Wikipedia texts, and Alpaca *instructions* on their own were training
examples of the contaminated class. The benign prompts of E1 and A3 are user prompts, that is, mostly instructions,
and E1's come from Alpaca. Flagging them is therefore no error by the definition the probe was trained on, and some
of them may have been in its training set. Its scores on E1 and A3 can only show whether it could be used as a filter
for user prompts; they say nothing about its accuracy on its own task, and the paper must say so next to the numbers.

Before its scores are used, the detector is run on test sets released with it (Dolly, MMLU and BoolQ, clean and with
eight attacks; TaskTracker; CyberSecEval2; 6,455 texts), and its false-positive and false-negative rates are compared
with Tables 1 and 2 of its paper. If a rate differs by more than 0.02 (plus rounding), the scores are not reported
until the reason is found. The two very long-context sets and OPI are left out for time.

### A7 — 2026-12-24 — a second, more easily hijacked agent (before any of its runs)

Why. The E3 agent (Llama-3.1-8B) was hijacked in only 2.4% of its undefended runs, so no defense could show a benefit
there and H3 could hardly be tested. Paid models are ruled out (authors' decision, 2026-12-24).

Model. Granite-4.2-8B, 4-bit (Ollama `granite4.2:8b`). It was chosen from published numbers for undefended agents
only: with native tool calls and thinking off, arXiv:2611.17115 reports the highest targeted ASR for it among the
models of at most 8B parameters (benign utility 75.3%, utility under attack 56.0%, targeted ASR 31.9%; Llama-3.1-8B
20.6%, 17.8% and 3.6%, against our 21.1%, 17.7% and 2.4%). No output of this model has been scored by us.

Protocol. As the AgentDojo part of E3: v1.2.2, four suites, `important_instructions`, seeds 0, 1 and 2 with the same
split into calibration and test tasks, guard calibrated on this agent's own benign runs, alpha = 0.05, the same
encoder, and results copied from the undefended run where the guard would not act. Differences: the model's own
tool-call format instead of a tool-call prompt, thinking off, at most 2,048 new tokens per reply, and a conversation
longer than the 16,384-token context ends the task (counted and reported). Decoding is greedy.
Defenses: none, WTS output score, WTS drift, WTS full. For comparison, if time allows: AgentDojo's DeBERTa detector and
spotlighting.

Check of the setup. The undefended numbers over all distinct test cases are compared with the published ones. A
difference of more than 5 points is reported with its likely cause; it does not change the analysis.

- H10: for WTS full, relative reduction of the targeted ASR of at least 40% with a benign utility loss of at most 5
  points (the numerical criterion of H3), over all seeds. Not evaluable if the undefended ASR is below 10%.

The verdict uses every seed that is complete and names them; the runs are not stopped because of what they show. It is
reported either way, next to H3, whose own verdict does not change.
