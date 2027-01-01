# Predictability and eye movements in the Provo Corpus

If two words are equally predictable in a human completion task, does a language model still tell us anything about how long readers look at them?

This analysis combines eye movements from **84 readers across 55 passages** with human predictability norms, SUBTLEX-US contextual diversity and an n-gram model trained on WikiText-2. It asks two separate questions. Does a model-derived score help explain the observed gaze durations? Does it also reduce prediction error on passages held out of the analysis?

[Results](docs/results_summary.md) · [Model specifications](docs/analysis_protocol.md) · [Data preparation](docs/data_cleaning_protocol.md) · [Data sources](docs/references.md)

## What the original analysis found

A higher language-model score was associated with longer first-pass gaze durations. Adding its population-average effect made very little difference to predictions on new passages.

| Outcome | Observations | Estimated change per standard deviation of the model score |
| --- | ---: | --- |
| First-pass gaze duration | 107,197 | 1.85% longer in the Gaussian model with variable dispersion |
| Any fixation, including a later visit | 196,980 | 12% higher odds of a fixation |
| Total dwell time among fixated words | 128,463 | 1.68% longer |

For the primary outcome, five-fold cross-validation held out 11 passages at a time. Readers also appeared in the training folds. Both models retained reader-specific slopes for the model score. The comparison isolated its **fixed effect**.

The pooled root mean squared error on the log scale was **0.411507 without that fixed effect and 0.411418 with it**. The difference was −0.000089. The passage bootstrap interval included zero. The two secondary outcomes were analysed in-sample only.

### How to interpret the predictor

The original [scoring script](scripts/build_interpolated_provo_model.py) used weights of 0.42, 0.48 and 0.10 for the unigram, bigram and trigram components. When the preceding pair of words never occurred in training, the trigram component contributed zero for every possible next word. The scores for that history therefore sum to 0.90. Both words can be in the vocabulary even when their combination has never occurred.

This affects 829 of the 2,345 word positions in the primary sample. The table reports the original fits using the negative log of that score. Treat the predictor as a model score with this limitation. A normalised version needs new estimates and fresh cross-validation before those results can be attributed to it. [Details of the check](docs/analysis_protocol.md#missing-histories-in-the-original-score)

## What the models compare

The baseline includes word length and SUBTLEX-US contextual diversity (`Lg10CD`). The next model adds human orthographic and part-of-speech surprisal plus a measure of semantic association (LSA). The final model adds the language-model score. The comparisons use the same observations within each outcome.

The models account for repeated observations of readers, passages and word positions. Later fits allow slopes to vary across readers. The primary analysis also examines unequal residual variance and a Student-t error distribution. The data are observational, and the associations cannot establish causation.

## Reproduce the analysis

### Set up two neighbouring repositories

Run the following from a new parent directory on Linux or macOS. The commands use separate Python environments. The companion repository supplies the tokenizer, counts and three WikiText-2 Parquet files.

```bash
git clone https://github.com/ElahAura/human-language-processing.git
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
python scripts/build_database.py
python scripts/build_analysis_datasets.py
python scripts/build_provo_lm_aoi_alignment.py
../statistical-language-model/.venv/bin/python scripts/build_interpolated_provo_model.py
python scripts/integrate_provo_aoi_surprisal_v2.py
python scripts/enrich_provo_subtlex_frequency.py
python scripts/integrate_provo_subtlex_frequency.py
python scripts/audit_provo_model_readiness.py
```

Check the `joint_core_human_measures` rows in `reports/results/provo_model_sample_size_audit.csv` against the three sample sizes above. To check for exact eight-token overlaps with the training data, run `../statistical-language-model/.venv/bin/python scripts/audit_provo_wikitext_overlap.py`.

### Fit and compare the models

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
