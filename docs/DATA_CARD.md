# Data card

## Source & license
- **Dataset:** [cnamuangtoun/resume-job-description-fit](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit) (Hugging Face), CSV, train 6,241 + test 1,759 rows.
- **License: not stated.** The dataset page has no dataset card or license. I used it only for this
  non-commercial assessment. Production use would need the owner's permission or a replacement dataset
  (e.g. CampusPe's own recruiter decisions).
- **Provenance: not documented.** The page doesn't say where the resumes/JDs came from or how labels were made.
  The text style (US job boards, recruiter emails, scraped resumes with glued words) suggests public postings
  and resume collections.
- No CampusPe data was used. No paid APIs.

## Size & labels
| | Count |
|---|---|
| Pairs (raw) | 8,000 |
| Unique resumes | 643 |
| Unique job descriptions | 351 |
| Pairs after cleaning | 7,987 |

Labels: **No Fit 50% / Potential Fit 25% / Good Fit 25%**, exactly 4000/2000/2000, so the dataset was
deliberately sampled. Real-world proportions will differ (prior shift); always guessing "No Fit" already gets 50% accuracy.

## Ground truth
Labelling method undocumented. An independent blind relabelling of 150 pairs agreed with the dataset only at
κ ≈ 0.32 for fit vs no fit ([study](https://www.researchsquare.com/article/rs-11697563)). **I treat the labels as noisy**,
especially Good vs Potential. My own analysis supports this: in the median JD 0% of pairs are Good Fit, in others 84%,
so the label depends heavily on the JD itself (EDA finding 4).

## Data quality issues found and how I handled them
| Issue | How found | Action |
|---|---|---|
| 1 exact duplicate pair | quality report (M1) | removed |
| 6 resume–JD pairs with contradictory labels (12 rows) | quality report (M1) | removed all 12; can't tell which label is right |
| Official test split leaks: 476 of 477 test resumes appear in train | quality report (M1) | built my own resume- and JD-disjoint split |
| Resume reuse is uneven: median 7 pairs per resume, max 82 | EDA (M2) | group-aware splits only |
| Glued words from PDF scraping ("HighlightsProficient inObjective") | reading raw text | `clean()` splits them, protecting real names like JavaScript |
| JDs that are recruiter emails: signatures, addresses, company bios, awards | requirement splitter on real JDs (M4) | junk filter: 15 → 2 extracted lines on a sample; audit over all 351 JDs: 2.6% with 0 requirements |
| Education dates mistaken for work experience | extractor tests (M3, M5) | education check limited to the date's own clause |
| Empty / near-empty texts | quality report | none found (0 rows) |

## Assumptions
- "Present"/"Current" in a resume = the latest year mentioned in that resume (resumes are undated).
- Date ranges in the same clause as education words are education, not work. Internships count as experience.
- A JD's "Bachelor's or Master's" means a Bachelor's is sufficient.

## Limitations & potential biases
- **Population bias:** mostly experienced (median candidate 5–10 years), US-style, tech-heavy profiles. Freshers and
  Indian campus resumes, CampusPe's main users, are under-represented (only 46 fresher-like pairs in my test set).
- **Category imbalance:** software/web and finance dominate; healthcare (51) and cloud/devops (31) test pairs are too few for reliable per-category conclusions.
- **Label noise and JD-level leniency** (see Ground truth) cap achievable accuracy, especially for Good vs Potential.
- **Language:** English only.
- **Fairness:** names, gender and age signals are present in raw resumes. The model's features don't use them directly,
  but text embeddings could encode them indirectly. I did not run a bias audit; it would be needed before deployment.