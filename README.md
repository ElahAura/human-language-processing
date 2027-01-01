# Normalised language-model score · sensitivity analysis

This branch changes how the original interpolation handles missing histories. The **reading models have not been refitted**. The estimates in the [original results](docs/results_summary.md) use the previous score. No inference about a change in eye movements follows from the language-model evaluation below.

Use a fresh clone for this run. It writes processed files with the same names as the original pipeline. Reusing a working directory can mix the new predictor with cached models and predictions.

## What changes

Suppose *the old* never appeared as a pair in training, but *old* did. For the next word, the trigram component now uses the distribution after *old*. If that shorter history is absent too, both unavailable components use the unigram distribution. A history that did occur still gives its unseen continuations a raw maximum likelihood estimate of zero.

The same fallback is used for selecting weights on validation data, evaluating on the test split and scoring PROVO. The raw MLE baseline columns retain their original definitions.

| WikiText-2 calculation | Original scoring rule | Shorter-history fallback |
| --- | ---: | ---: |
| Validation-selected weights, unigram / bigram / trigram | 0.42 / 0.48 / 0.10 | 0.42 / 0.39 / 0.19 |
| Validation score, bits per prediction | 8.9255 | 8.8764 |
| Test score, bits per prediction | 8.8842 | 8.8365 |
| Two to the power of the test score | 472.51 | 457.15 |

The original score is unnormalised for missing histories. The last row is a conventional perplexity only for the normalised version. This check reuses the original test split. It is a diagnostic comparison, with no new test set.

## Reproduce the check

### Set up two neighbouring repositories

Run the following from a new parent directory on Linux or macOS. The commands use separate Python environments. The companion repository supplies the tokenizer, counts and three WikiText-2 Parquet files.

```bash
git clone --branch normalize-missing-histories https://github.com/ElahAura/human-language-processing.git
git clone https://github.com/ElahAura/statistical-language-model.git
python -m venv statistical-language-model/.venv
statistical-language-model/.venv/bin/python -m pip install -r statistical-language-model/requirements.txt
cd human-language-processing
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The original experiments used [this revision of the companion code](https://github.com/ElahAura/statistical-language-model/tree/def76feca2b81b08633bbf0ca7f08de2898c5b60). For a different directory layout, set `STATISTICAL_LANGUAGE_MODEL_ROOT` and adjust the companion Python path below.

### Obtain the source data

Download the two CSVs from the [Provo Corpus](https://osf.io/sjefs/) and extract the 74,286-word text file from [SUBTLEX-US](https://www.ugent.be/pp/experimentele-psychologie/en/research/documents/subtlexus/overview.htm). Place the files at these paths relative to this repository.

```text
data/raw/provo/Provo_Corpus-Eyetracking_Data.csv
data/raw/provo/Provo_Corpus-Predictability_Norms.csv
data/raw/external/subtlex_us/SUBTLEXus74286wordstextversion.txt
```

### Prepare and check the data

Run from the `human-language-processing` root. The first command creates a new database. It stops if a database already exists.

```bash
source .venv/bin/activate
python -m unittest discover -s scripts -p test_interpolation.py
python scripts/build_database.py
python scripts/build_analysis_datasets.py
python scripts/build_provo_lm_aoi_alignment.py
../statistical-language-model/.venv/bin/python scripts/build_interpolated_provo_model.py
python scripts/integrate_provo_aoi_surprisal_v2.py
python scripts/enrich_provo_subtlex_frequency.py
python scripts/integrate_provo_subtlex_frequency.py
python scripts/audit_provo_model_readiness.py
```

Check the `joint_core_human_measures` rows in `reports/results/provo_model_sample_size_audit.csv` against 107,197 gaze, 196,980 fixation and 128,463 dwell observations. To check for exact eight-token overlaps with the training data, run `../statistical-language-model/.venv/bin/python scripts/audit_provo_wikitext_overlap.py`.

### Pending work for this predictor

The original analysis used R 4.3.3 with `lme4` 1.1-35.1 and `glmmTMB` 1.1.8. Dispersion parameters are interpreted for that version. Run the primary models in dependency order.

```bash
Rscript scripts/fit_primary_gaze_M0.R
Rscript scripts/fit_primary_gaze_M1.R
Rscript scripts/fit_primary_gaze_M2.R
Rscript scripts/diagnose_primary_gaze_random_slopes.R
Rscript scripts/validate_glmmtmb_M2.R
Rscript scripts/fit_primary_gaze_dispersion.R
Rscript scripts/compare_primary_gaze_LM_increment.R
Rscript scripts/compare_primary_gaze_student_t.R
```

The original cross-validation run was interrupted and resumed in parts. The assembled predictions were audited for 107,197 distinct participant–passage–word records. Keep item identifiers as strings. For a fresh run, start with an empty output directory so that saved fits or predictions from a different run cannot be reused.

```bash
Rscript scripts/crossvalidate_primary_gaze_student_t.R
Rscript scripts/audit_cv_predictions.R
python scripts/summarize_cv_paired_comparison.py
python scripts/summarize_cv_stratified_bootstrap.py
```

For the secondary outcomes, use the same processed predictors.

```bash
Rscript scripts/prepare_secondary_outcomes.R
Rscript scripts/fit_secondary_fixation_probability.R
Rscript scripts/fit_secondary_fixation_random_slopes.R
Rscript scripts/compare_secondary_fixation_random_slopes.R
Rscript scripts/fit_secondary_positive_total_dwell.R
Rscript scripts/fit_secondary_dwell_random_slopes.R
Rscript scripts/fit_secondary_dwell_dispersion.R
Rscript scripts/compare_secondary_dwell_lm_effect.R
```

The PROVO and SUBTLEX-US source files, processed records, database, R objects and prediction files stay local. The [results summary](docs/results_summary.md) records the original numerical estimates and their limitations.
