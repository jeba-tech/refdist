# REFDIST

**A Causal Reference-Swap Audit of False Positives in AI Text Detectors**

Do AI-text detectors flag human writing because of *who wrote it*, or because the text is *predictable to the detector's reference distribution*? REFDIST tests this on 12,000 human-written documents from 12 populations (Victorian novels, arXiv abstracts, forum answers, L2 learner essays, African American English tweets, court opinions, meeting transcripts) with two causal interventions:

- **Reference swap:** hold the text fixed, change the detector's scoring model, and see whether the population profile of false positives moves with that model's perplexity.
- **Text-side edits:** apply deterministic, rule-based edits to human text and see whether detector scores follow the resulting perplexity change, whatever kind of edit caused it.

**Result.** Under the registered decision rule the claim is *suggestive*: H5 (text-side edits) is confirmed, H1 and H2 are partial, and the mechanism holds for zero-shot detectors but not for trained classifiers. All registered results are in [`release/results/results.json`](release/results/results.json).

## Registration, deviations and data

| What | Where |
|---|---|
| Pre-registration | https://osf.io/3a7hs, text in [`prereg/osf_registration_final.md`](prereg/osf_registration_final.md); the registered code is the commit tagged `prereg` |
| Follow-up registration (entropy) | https://osf.io/rd6jg, text in [`prereg/followup_entropy_registration.md`](prereg/followup_entropy_registration.md) |
| Every change after registration | [`prereg/deviations.md`](prereg/deviations.md) |
| Committed forecast for S10–S12 | [`prereg/forecast_S10_S12.json`](prereg/forecast_S10_S12.json) and its SHA-256 |
| Derived-statistics release (scores, rates, results; no source text) | [`release/`](release/README.md), CC BY 4.0 |
| Licence of the code | [MIT](LICENSE) |

Every threshold and confirmation rule in the registration is also enforced in code (`refdist/config.py`, `refdist/analysis/hypotheses.py`).

## Layout

| Path | What |
|---|---|
| `refdist/config.py` | Frozen registries: strata, models (pinned SHAs), detectors, thresholds. Asserts that the H1 predictor is used by no detector. |
| `refdist/corpora/` | One adapter per source, plus `build.py`: year cutoff, length ruler, dedup, source caps, length matching |
| `refdist/transforms/` | T1–T6 rule-based edits (H5); `apply.py` builds the variants |
| `refdist/scoring/` | Cached per-token statistics, Fast-DetectGPT, Binoculars, trained classifiers, resumable runner, positive control |
| `refdist/analysis/` | Validity gates, H1–H6, forecast, bootstrap, report, follow-up E |
| `kaggle/launch.py`, `scripts/kaggle_phase.py` | GPU stages on a free Kaggle T4, driven from this machine with the Kaggle CLI |
| `scripts/milestone0_local.py` | Proves the scoring maths (analytic vs Monte-Carlo, batching, orientation) |
| `scripts/dry_run_analysis.py` | Runs the full analysis on synthetic data with and without a planted effect |
| `scripts/check_rebuild.py` | Rebuilds every population in memory and checks it against the frozen files |
| `scripts/exploratory_all_instances.py` | Exploratory re-analysis with all ten detector instances (not registered) |
| `scripts/paper_tables.py`, `scripts/make_release.py` | Paper tables and the derived-statistics release, from the results files |

## Runbook

```bash
pip install -e .
pytest tests/                               # 44 tests
python scripts/milestone0_local.py          # scoring maths, CPU, ~2 min
python scripts/dry_run_analysis.py          # analysis recovers planted effect, rejects null

# 1. corpus (CPU, local): S8 and S9 need manual downloads, see below
python -m refdist.corpora.build             # all strata; built strata are frozen
python scripts/check_rebuild.py             # every population rebuilds document for document
python -m refdist.transforms.apply          # H5 variants

# 2. GPU scoring on a free Kaggle T4 (private dataset and kernels)
python kaggle/launch.py bundle              # code + documents.parquet + variants.parquet
python kaggle/launch.py push 0              # harness check, positive-control texts
python kaggle/launch.py push 1              # score S1-S9, validity checks, thresholds, forecast commit
#    post the printed forecast SHA-256 on OSF before phase 2
python kaggle/launch.py push 2              # score S10-S12, reveal the forecast, registered report
python kaggle/launch.py pull 2              # outputs into data/kaggle/phase2

# 3. paper tables and release (local)
REFDIST_DATA=data/kaggle/phase2/data python scripts/paper_tables.py
REFDIST_DATA=data/kaggle/phase2/data python scripts/make_release.py
```

**Manual sources:** S8 ICNALE needs free registration at https://language.sakura.ne.jp/icnale/; extract the Written Essays into `data/raw/icnale/`. S9 ASAP needs you to accept the rules at https://www.kaggle.com/competitions/asap-aes, then place `training_set_rel3.tsv` in `data/raw/asap/`.

**Rebuilding the populations.** Given the same source files, the code picks exactly the documents that were scored. Four populations (S1, S3, S6, S12) were built with an earlier rule for filling short length bands; `build.py` records which rule each population used (deviations log, section 10). Some sources are live downloads rather than pinned versions, so a source that changes later can give a different population; the `doc_id` column in the release lets anyone check a rebuild against the scored documents.

## Integrity rules enforced in code

- The H1 predictor (SmolLM2-360M) is asserted absent from every detector. The code will not import if this is violated.
- The calibration stratum S6 cannot be rebuilt, and frozen thresholds cannot be refitted.
- Detector stages refuse the held-out strata S10–S12 until the forecast file exists. The forecast's hash is checked before it is revealed.
- Generated text exists only in `control.parquet`, a separate file that never enters a hypothesis test.
