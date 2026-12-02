# Deviations from the registered code (https://osf.io/3a7hs, commit a5e7600)

Every change to the code after registration is listed here: what changed, why,
when, and whether it touches any hypothesis, threshold or decision rule.

---

## 1. Column-name clash in the analysis tables (2026-10-04)

**What happened.** Phase 1 completed all scoring on Kaggle, then stopped at the
validity step with `KeyError: 'n_tokens'`. Score tables carry each scoring
model's own token count in a column called `n_tokens`; the document table
carries the registered length measure (the GPT-2 ruler count) under the same
name. Merging the two renamed both to `n_tokens_x` / `n_tokens_y`, so the
length-invariance check (and three later steps) could not find the column. The
synthetic dry run had not caught it because its fake score table lacked that
column.

**Change.** `refdist/analysis/tables.py::load` renames the scorer's count to
`scorer_n_tokens` when scores are loaded, so `n_tokens` always means the
registered GPT-2 ruler length. The synthetic dry run now includes the column,
and passes with unchanged verdicts.

**Effect on the registered analysis.** None. No hypothesis, model formula,
threshold, confirmation criterion or decision rule changed. Length in every
model is the registered measure, as before.

**Where the remaining Phase 1 steps ran.** The validity checks and the forecast
commit need no GPU, so they were run locally on the Phase 1 outputs downloaded
from Kaggle, with the fixed code. Thresholds had already been frozen on Kaggle
before the crash; re-running calibration reproduced them exactly (the code
refuses to refit a frozen threshold if any value would change).

---

## Recorded outcomes of the validity gates (as registered, no deviation)

- **Positive control** (AUROC ≥ 0.80): six instances pass (D1@R3 0.827,
  D1@R4 0.867, D2@R4 0.997, D2@R5 0.817, D4 0.961, D5 0.913). Four are
  excluded by the registered rule: D1@R1 0.788, D1@R2 0.792, D1@R5 0.779,
  D3 0.502. RADAR (D5) needed no label flip. Consequence, reported as such:
  the H2 reference swap retains only R3 and R4, and the R2/R3 matched-data
  pair cannot be tested under the registered rule. Any analysis that includes
  the excluded instances will be labelled exploratory.
- **Negative control:** every included instance flags 4.9% of S6 (registered
  range 4.5–5.5%). Pass.
- **Length check** (FPR spread across S6 length quartiles ≤ 3 points): D1@R4
  2.1 and D2@R4 2.7 pass; D2@R5 3.1, D4 3.1 and D1@R3 3.4 exceed it narrowly;
  D5 (RADAR) exceeds it clearly at 14.7. The registration attaches no exclusion
  to this check, so it is reported, not acted on. Note for the paper: with 250
  documents per quartile, chance alone produces spreads of about this size at
  a 5% base rate, so the 3-point margin was stricter than sampling noise
  allows; RADAR's length dependence is substantive.

## Forecast commit

- `prereg/forecast_S10_S12.json`, SHA-256
  `231444d74ae0fcfc3cfdced3e8c1ee69d5d08b5136cd9d787b135b568f54279f`,
  committed 2026-10-04 before any detector scored S10–S12.

---

## 2. Phase 2 input loading (2026-10-04)

**What happened.** Kaggle refused to attach the Phase 1 kernel as an input to
Phase 2, because that run had ended in the error described in section 1. On
the second attempt, with the Phase 1 outputs uploaded as a private Kaggle
dataset (`refdist-phase1-out`) instead, the input step picked up a cache file
that is also called `variants.parquet` in place of the H5 corpus, and stopped.

**Change.** `scripts/kaggle_phase.py` also accepts earlier outputs that come in
as a dataset. Corpus files are now read only from the top level of the code
bundle, and each one is checked for its expected columns before anything runs.
`kaggle/launch.py` attaches the Phase 1 dataset to Phase 2.

**Effect on the registered analysis.** None. This is plumbing only. The same
Phase 1 outputs (scores, frozen thresholds, committed forecast) went into
Phase 2.

## 3. H2 label when a reference pair is missing (2026-10-05)

**What happened.** The R2/R3 matched-data test of H2 needs both R2 and R3. The
positive-control gate excluded D1@R2, so only R3 was left, and the code fell
through to a REJECTED verdict on a test that could not be run.

**Change.** `refdist/analysis/hypotheses.py::h2` returns **NOT ESTIMABLE**
(with the reason) when fewer than two references remain.

**Effect on the registered analysis.** It corrects a label and changes no
number. The registration already says the matched pair "cannot be tested"
when a reference is excluded (see the validity outcomes above). The decision
rule uses H1, H2 and H5. The main H2 test (R3 and R4) is unaffected, and so is
the decision (SUGGESTIVE).

## 4. Faster bootstrap (2026-10-05)

**Change.** `refdist/analysis/bootstrap.py` selects resampled rows by position
instead of by merging tables (4.65 s down to 0.17 s per resample). The seed,
resampling scheme (documents within strata, 1,000 resamples) and models are
unchanged.

**Effect.** None on results: the old and new code give identical coefficients
for the same seed. This was checked before the switch.

## 5. Local re-run of the registered report (2026-10-05)

The full report (`python -m refdist.analysis.report`) was re-run locally on the
Phase 2 outputs with the code in sections 3 and 4. 305 of 307 reported values
match the Kaggle run exactly. The original Kaggle files are kept beside the new
ones (`results_kaggle_original.json` and `audit_model_kaggle_original.json`).
The two differences are p-values in the H2 pretraining-robustness model. That
model is close to saturated with only two references, so its p-values are
numerically unstable between machines. Its verdict, every other value and the
decision are the same.

## 6. Exploratory analysis with all ten instances (2026-10-05)

`scripts/exploratory_all_instances.py` re-runs H1–H6 with all ten detector
instances, ignoring the positive-control gate. Thresholds are calibrated on S6
by the same rule, in a scratch copy, so the frozen registered thresholds are
untouched. Its output (`exploratory_all_instances.json`, figure
`figS1_h2_all_references_EXPLORATORY`) is **exploratory**. It does not feed the
registered decision and will be reported in the paper only under that label.

## 7. Non-analysis changes and one software difference (2026-10-16)

**Changes to files that compute no result.**
- `refdist/figures/make.py`: layout and colours. Figure 3 now plots only the
  instances that passed the positive control, split into zero-shot and
  trained. Plotting only.
- `refdist/config.py`: the OSF link was filled in after registration. No
  setting changed; the configuration hash recorded in every output
  (`171eb9a991f0db4c`) is the same before and after.
- New scripts: `scripts/paper_tables.py` writes the paper's tables from the
  results files, and `scripts/make_release.py` writes the derived-statistics
  release (`release/`) promised in Section 10 of the registration. Neither
  computes anything new.

**Python version.** The registration (Section 7) lists Python 3.11. The
Kaggle scoring runs used Kaggle's Python 3.13 (recorded in `ledger.jsonl`).
The corpus, the H5 edits and every statistic in the registered report were
produced locally on Python 3.11.4 with the registered statsmodels 0.15.0 and
wordfreq 3.1.1. Scores are deterministic model outputs, and their fp16
precision was checked before registration.

**Check.** Regenerating all 5,085 H5 edited texts with the current code gives
byte-identical texts (same SHA-256) to the ones that were scored.

**Effect on the registered analysis.** None. No number, verdict or decision
changes.

## 8. Seed stated in the registration text (2026-10-18)

**What happened.** Section 7 of the registration says "The random seed is 42
throughout." The registered code (commit a5e7600) uses seeds derived from 42
for everything that builds the data: sampling the populations, choosing and
ordering the S6 answers for each edit, and sampling the positive-control
prompts. The bootstrap of the H1 and H2 coefficients
(`refdist/analysis/bootstrap.py::coefficients`) and the permutation tests of
H2, H3 and H6 (`refdist/analysis/hypotheses.py::h2`, `h3`, `h6`) use their
functions' default seed, 0, and `refdist/analysis/report.py` does not override
it. This was found on 2026-10-18 while checking the paper against the code.

**Change.** None to the code. The registered analysis ran exactly as the
registered code specifies. The paper now states which seed each step uses.

**Effect on the registered analysis.** None. A seed only fixes which random
draws are made; no model, threshold, confirmation criterion or decision rule
depends on it. The follow-up registration (https://osf.io/rd6jg) already
states seed 0 for the parent study's permutation test and seed 42 for its own
bootstrap, which is what its code uses.

## 9. Heatmap number colour (2026-10-20)

**Change.** `refdist/figures/make.py`: the heatmap uses only the lighter seven
steps of its blue scale, and every number is printed in dark ink. Before,
numbers on the darkest cells were white, which text-similarity checkers report
as hidden text. Plotting only; the plotted values are unchanged.

**Effect on the registered analysis.** None.

## 10. How short length bands were filled, and the order of the matched pairs (2026-12-01)

**What happened.** Section 5.1 of the registration says: "When a source has
too few documents in a band, the nearest bands make up the difference." The
registered code (commit a5e7600) does this, but four of the twelve populations
were not built that way. S1, S3, S6 and S12 were built on 2026-09-28, between
14:50 and 17:13 UTC (the times are in their build manifests), with an earlier
version of `refdist/corpora/build.py::length_matched_sample`. That version gave
each extra document to the cell with the fewest documents so far, which spreads
the shortfall evenly over the bands that have documents to spare. The function
was changed the same day to take extra documents from the nearest band first,
and the populations built after that, S4 (17:23 UTC) and S8 (2026-10-02), used
the new rule. Built populations are frozen, so the first four were never
rebuilt. The other six populations have no short band, so the rule does not
affect them. All twelve were built before the registration (2026-10-04) and
before any detector scored them.

A second point concerns the two within-source pairs. The member built second
copies its partner's counts per length band and field: S4 copied S3, and S5
copied S6. The registered code decided which member copies by which partner
already existed, so a rebuild in the default order (S1 to S12) would have built
S5 first and made S6 copy S5.

Both were found on 2026-12-01 while checking that the public code rebuilds the
frozen populations. With the registered code, the rebuilt S1, S3, S6 and S12
share 968, 965, 958 and 963 of their 1,000 documents with the frozen ones.

**Change.** `refdist/corpora/build.py` records the rule each population was
built with (`FILL_RULE`: "even" for S1, S3, S6 and S12, "nearest" otherwise)
and which member of each pair copies the other (`PAIR_FOLLOWER`: S4 copies S3,
S5 copies S6); the build runs a pair's second member after its partner.
`build_stratum` is split so that the selection step (`select_stratum`) can run
without writing anything. The new `scripts/check_rebuild.py` rebuilds every
population in memory from the cached source documents and compares it with the
frozen file. All twelve match row for row. Two tests cover the even rule and
the pair order. No setting in `refdist/config.py` changes, so the
configuration hash is the same.

**Effect on the registered analysis.** None. The frozen populations are the
ones that were scored and analysed, and no number, verdict or decision changes.
What was wrong is the description: the registration and the caption of the
length-band table in the paper said "nearest bands" for every population. The
paper now states the rule for each population.

## 11. Unregistered numbers added to the paper (2026-12-01)

`scripts/paper_tables.py` now writes its tables to `paper/tmlr/tables` and
computes three numbers that the registration does not define. Each is labelled
as unregistered where the paper reports it.
- The S10–S12 forecast error of the registered forecast model without
  perplexity (`FPR ~ length + instance`, fit on the same S1–S9 cells), as a
  baseline for the forecast.
- The H5 sensitivity ratios computed with the population standard deviation of
  the six edit-specific slopes, next to the sample standard deviation already
  reported.
- A grammar check of the T6 ("that") edit: how many insertions at full
  strength come before "it" or "you", and how many have no verb after the
  pronoun (part-of-speech tags from nltk).

It also gives the change in mean log-perplexity from R3 to R4 for S3, S4 and
S6, which the paper uses to compare the arXiv populations with S6.

**Effect on the registered analysis.** None. No registered number, verdict or
decision changes.

## 12. Documentation only (2026-12-01)

- `README.md`: links to both registrations, this log, the release and the
  licence; the Kaggle route as it was run (`kaggle/launch.py`); the test count.
- `scorer-distance-protocol.md`: a note at the top marking it as a superseded
  planning draft (2026-09-22) whose wording of the claim differs from the
  registered one.
- `release/README.md` (from `scripts/release_README.md`): the sentence on
  rebuilding the populations now says what section 10 found. Only this file's
  line in `release/SHA256SUMS` changes; the other fourteen files are untouched.
- `refdist/config.py`: two comments (the OSF embargo date, and the paper's name
  for S12). The configuration hash is still `171eb9a991f0db4c`.

**Effect on the registered analysis.** None.
