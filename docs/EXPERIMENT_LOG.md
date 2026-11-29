| Module | Experiment / change | Result | Decision |
|---|---|---|---|
| M0 | Seed 42, pinned versions, venv | check_env passes, embedding (384,) | Reproducibility baseline |
| M1 | Data quality report | 8000 pairs, 643 resumes, 351 JDs; labels 4000/2000/2000; 1 duplicate, 6 conflicting pairs (12 rows) | Removed both; 7,987 rows remain |
| M1 | Official split overlap | 476/477 test resumes also in train; 0 JDs shared | Build own splits in M6 |
| M2 | F1: label balance | No Fit 50% / Potential 25% / Good 25% (artificially balanced) | I use macro-F1 instead of accuracy; always guessing No Fit already gets 50% |
| M2 | F2: resume reuse | 643 resumes in 7,987 pairs; median 7 pairs per resume, max 82 | Rows aren't independent and a few resumes dominate, so I split by group, never randomly |
| M2 | F3: resume length vs label | median words 618 / 614 / 619; Kruskal-Wallis p = 0.78; Spearman rho = 0.006 | No relationship. The M6 ablation agreed, so length is not a shortcut and I dropped it |
| M2 | F4: label rate per JD | 221 JDs with >=10 pairs: Good-Fit share median 0%, max 84%, std 0.28 | The label depends heavily on the JD itself; this explains error cases 3-5 and the weak Good-vs-Potential signal |
| M2 | F5: TF-IDF similarity | mean cosine 0.049 / 0.059 / 0.065; AUC 0.627 (Fit vs No Fit) | Keyword overlap alone is weak, which justifies the requirement checklist + embeddings |
| M2 | F6: years_gap paradox | Good Fit -0.28 vs No Fit +0.93 years against the requirement | A misleading relationship, so I didn't hard-code "fewer years = reject" |
| M3 | Extractor unit tests | "Freshers welcome" -> None (regex missed plural) | Fixed `freshers?`; now 0.0 |
| M3 | Known extractor limits found by tests | "4-year degree" read as experience; internships counted; "Spring 2019" read as skill | Documented as limitations |
| M4 | Requirement splitter on a real JD | Recruiter email: 15 extracted lines, ~2 real | Added junk/company-talk filters -> 2 real lines |
| M4 | Checklist blind spot | Basel analyst JD vs HR resume: all lines "met", label No Fit | Added whole-document similarity features (M5) |
| M5 | Bug found while building features | Job dates next to "B.Tech" were discarded (60-char window) | Clause-based education check; unknown-years pairs fell to 1 in the test set |
| M5 | Splitter audit, all 351 JDs | median 8 reqs/JD; 2.6% with 0; 71.8% >=1 mandatory; 65.5% experience req | Splitter accepted |
| M5 | Feature means by label | No Fit vs Fit separates (doc_sim 0.39 vs 0.45); Potential ~ Good; years_gap: Good -0.28 vs No Fit +0.93 | Expect weak Good/Potential; don't hard-code year rules |
| M6 | Baselines (fully disjoint) | Majority 0.225; TF-IDF 0.366 macro-F1 / 0.632 AUC | Bar to beat |
| M6 | 3 models x 3 splits (LightGBM) | official 0.464 -> JD-disjoint 0.448 -> fully disjoint 0.429 | Official split overstates; report fully disjoint |
| M6 | Overfitting check | Trees: train ~0.9 / test ~0.43; LogReg 0.48 / 0.40, AUC 0.602 < TF-IDF | Trees chosen; regularisation = future work |
| M6 | Ablation | all 0.429; no length 0.423; no doc-sim 0.404; checklist only 0.419; doc-sim only 0.350 | Length not a shortcut -> dropped; checklist = backbone |
| M6 | Tuning (12 configs, 5-fold grouped CV on train) | best leaves=31, min_child=20, n_est=200, CV 0.470 | Used for final model |
| M6 | Calibration | ECE 0.154 -> 0.034; log-loss 1.125 -> 0.986; macro-F1 0.437 -> 0.407 | Ship calibrated model |
| M6 | Tuned score bands | train-OOF 0.437 -> test 0.366 (overfit) | Dropped; label = calibrated argmax |
| M7 | Error profile | Predicts No Fit 73% vs 51% true; Good recall 0.17 | Documented; see next row |
| M7 | Prior-corrected decision rule | macro-F1 0.407 -> 0.413; recall 0.85/0.24/0.17 -> 0.44/0.40/0.43; accuracy ~0.53 -> ~0.43 | Kept argmax as default; documented as a business choice |
| M7 | Confidence vs accuracy | <0.5: 42%; 0.5-0.6: 57%; 0.6-0.7: 62%; >=0.7: 97% (n=58) | Confidence is meaningful |
| M7 | Stress tests | 10/12 pass; fail: keyword stuffing (55.4 vs 54.3), removing SQL raised score (56.1 vs 54.3) | Fixes: evidence-backed skill feature; ordinal model + monotonic constraints |
| M8 | Low-confidence cut-off | 0.5 -> 0.6 based on the confidence table | Changed in predict.py |