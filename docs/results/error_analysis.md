# Error analysis

All numbers are from the **honest test set**: 834 pairs where no resume and no job description was seen in
training (`src/split.py`, fully disjoint). Produced by `python scripts/error_analysis.py`.

> Draft. Rewrite the case explanations in your own words before submitting.

## 1. Overall
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| No Fit | 0.591 | 0.847 | 0.696 | 424 |
| Potential Fit | 0.413 | 0.240 | 0.304 | 208 |
| Good Fit | 0.321 | 0.168 | 0.221 | 202 |
| **Macro avg** | 0.442 | 0.418 | **0.407** | 834 |

Accuracy 0.531 (always predicting No Fit: 0.50). Fit-vs-NoFit AUC 0.700 (TF-IDF baseline 0.632). ECE 0.034.

Confusion matrix (rows = true, columns = predicted), also in `confusion_matrix.png`:
| | pred No Fit | pred Potential | pred Good |
|---|---|---|---|
| **true No Fit** | 359 | 31 | 34 |
| **true Potential** | 120 | 50 | 38 |
| **true Good** | 128 | 40 | 34 |

## 2. The main failure pattern: the model is too cautious
- It predicts **No Fit for 607 of 834 pairs (73%)**, but only 424 (51%) are No Fit.
- **248 of 410 true Fit pairs (60%) are predicted No Fit.** All 8 most severe errors are Good Fit → No Fit.
- Why: calibration pulls probabilities back to the training class shares, and Good vs Potential has almost no
  separating signal (EDA finding 4; feature means in the experiment log), so No Fit wins the argmax too often.
- On a hiring platform this error type hides good candidates.

**Tested fix, no new data (prior-corrected decision rule):** divide each probability by its training class share before the argmax.
| Rule | macro-F1 | Recall No Fit / Potential / Good | Accuracy |
|---|---|---|---|
| Argmax (shipped) | 0.407 | 0.85 / 0.24 / 0.17 | ~0.53 |
| Prior-corrected | 0.413 | 0.44 / 0.40 / 0.43 | ~0.43 |

Macro-F1 barely changes; the rule **moves** the errors. I kept argmax as the default (same macro-F1, higher
accuracy, and real data likely has more No Fits). For a screening funnel with human review, the prior-corrected
rule finds 2.5x more Good Fits. Choosing the decision rule is a business decision.

## 3. Reliability: confidence means something
| Top probability | n | Accuracy |
|---|---|---|
| < 0.5 | 422 | 42% |
| 0.5 – 0.6 | 231 | 57% |
| 0.6 – 0.7 | 123 | 62% |
| ≥ 0.7 | 58 | **97%** |

When the model is confident it is almost always right. Based on this table the `low_confidence` flag in
`predict()` was raised from 0.5 to **0.6**. About half of all predictions are borderline and should be reviewed by a person.

Score/label consistency: mean score 34.8 (Unsuitable) → 52.1 (Partially) → 58.4 (Suitable); 0% of cases have
"Suitable with score < 50" or "Unsuitable with score ≥ 50". Partially and Suitable score ranges overlap (35–66 vs 50–77).

## 4. Performance across job categories and candidate profiles
| Job category (from JD keywords) | n | macro-F1 | Fit-vs-NoFit accuracy |
|---|---|---|---|
| finance/accounting | 171 | 0.483 | 0.749 |
| software/web | 208 | 0.476 | 0.683 |
| other | 125 | 0.335 | 0.488 |
| data/ML | 152 | 0.332 | 0.592 |
| sales/marketing/business | 96 | 0.328 | 0.594 |
| cloud/devops/IT | 31 | 0.264 | 0.548 |
| healthcare | 51 | 0.255 | 0.510 |

| Candidate experience | n | macro-F1 | accuracy |
|---|---|---|---|
| 0–1 yrs (fresher-like) | 46 | 0.437 | 0.717 |
| 1–5 yrs | 290 | 0.329 | 0.479 |
| 5–10 yrs | 357 | 0.433 | 0.515 |
| 10+ yrs | 140 | 0.420 | 0.614 |
| unknown | 1 | — | — |

- Best on finance and software roles; weakest on healthcare and cloud/devops, **but those groups have only 51 and
  31 pairs**, so their numbers are noisy. Categories are assigned by keyword rules on the JD, which is approximate.
- Fresher-like candidates: 72% accuracy, **but n = 46**, so this is promising, not proven.
- Only 1 test pair has unknown experience, showing that the clause-based extraction fix (M5) works on real resumes.

## 5. Five error cases and their root causes
**Case A: probable label error.** One resume, a "data/instructional coach" (teacher) with 3 years of experience,
is labelled **Good Fit for a Lead Data Engineer requiring 8–10 years** (and for a digital-marketing data company).
The model said No Fit with 66% confidence, which is arguably correct. In the marketing case every mandatory
requirement was met (`mand_met_ratio = 1.0`), but low whole-document similarity (0.22) correctly pulled the
prediction down. *Fix:* confident-learning label audit: flag pairs where the model confidently disagrees and
have a person relabel them. *Measure:* agreement on the relabelled subset.

**Case B: the junk filter removed a real requirement (my bug).** The Lead Data Engineer JD begins
"Role: Lead Data EngineerLocation: RemoteDuration: Long Term 8 to 10 years of experience…", all glued onto one line.
The "Location:" junk rule deleted the whole line, including "8 to 10 years", so the 3-vs-8-years contradiction
was never detected. Another JD lost its requirement line because it contained "W2". *Fix:* split on `Label:`
patterns first and apply junk rules per fragment. *Measure:* share of JDs with an experience requirement (65.5% now) should rise.

**Case C: JD-level leniency.** One autonomous-logistics JD labels three different developers (Java/J2EE,
React front-end, full-stack) as Good Fit. For all three no mandatory requirement found evidence
(`mand_unknown_ratio = 1.0`). This matches EDA finding 4: in the median JD 0% of pairs are Good Fit, in others up
to 84%. The model cannot see a JD's leniency from the text. *Fix:* monitor errors per JD; collect recruiter
decisions per JD. *Measure:* per-JD error rate.

**Case D: vocabulary and threshold gap.** A QA analyst with 9+ years of testing, labelled Good Fit for a
Selenium/Cucumber test-automation JD, gets `skill_coverage = 0`: "Cucumber" and "BDD" are not in the
230-skill vocabulary, and related sentences scored below the fixed 0.55 similarity threshold. *Fix:* tune the
threshold on validation data (it was never tuned) and extend the vocabulary with testing tools.
*Measure:* macro-F1 on the honest split; skill coverage on testing JDs.

**Case E: domain-generic role titles.** A project manager from optical networks is labelled Good Fit for a
medical-device role (`years_gap = -8`, skill coverage 0, similarity 0.43). The label probably relies on the
shared "project manager" title, which no feature captures. *Fix:* a job-title similarity feature.
*Measure:* recall on cross-domain pairs with matching titles.

## 6. Stress tests (`python -m tests.stress_tests`): 10/12 pass
Passed: good match scores well; synonyms change the score by 0.2; unrelated job → Unsuitable (26.7);
fresher vs 5+ years → confirmed mismatch; no dates → missing information; empty and garbage inputs handled
with warnings; deterministic output. Average latency ~1 s per prediction on a laptop CPU.

| Failed test | Result | Root cause | Fix and measure |
|---|---|---|---|
| Keyword stuffing must not beat real evidence | stuffed 55.4 vs real 54.3 | features reward skill *mentions*; nothing checks a skill is backed by experience | feature: share of matched skills appearing in experience/project sentences, plus a repetition penalty; the test should pass with no macro-F1 loss |
| Deleting a required skill must not raise the score | 56.1 vs 54.3 | the model is not monotonic; removing words also shifts embeddings slightly | reframe as ordinal regression (0 / 0.5 / 1) with LightGBM monotone constraints. In the 3-class setup a constraint would also push the No Fit logit up, so it doesn't apply directly |