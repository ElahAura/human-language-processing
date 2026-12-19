# Human Language Processing and Computational Models of Meaning

**An independent computational psycholinguistics research project**

## Project overview

This project investigates the relationship between linguistic predictability, statistical language models, and human reading behaviour.

It examines whether human-derived lexical, morphosyntactic, and semantic predictability measures explain variation in reading behaviour, and whether surprisal from a statistical language model provides additional information.

The investigation combines corpus processing, statistical language modelling, eye-tracking data, and mixed-effects statistical analysis.

## Research question

**To what extent do human-derived linguistic predictability measures explain human reading behaviour, and does statistical language-model surprisal provide additional explanatory and predictive information?**

The project uses the PROVO eye-tracking corpus and predictability norms to examine this question empirically.

## Data and computational methods

The project brings together three main data sources:

- **PROVO Corpus:** Eye-tracking observations and human predictability norms.
- **SUBTLEX-US:** Subtitle-based lexical frequency measures.
- **WikiText-2:** A corpus used to train an interpolated statistical n-gram language model.

The language model estimates word probabilities from preceding linguistic context. Its surprisal scores are aligned with word-level observations in the PROVO corpus.

The computational workflow includes:

1. Building a relational SQLite database from the source corpus.
2. Auditing source identifiers, word-token alignment, and data quality.
3. Integrating human-derived predictability measures and lexical frequency.
4. Training and evaluating an interpolated statistical language model.
5. Aligning language-model surprisal with PROVO word-level observations.
6. Constructing outcome-specific analysis datasets.
7. Fitting and comparing mixed-effects models.
8. Evaluating the primary outcome using passage-grouped cross-validation.

## Reading outcomes

Three distinct aspects of reading behaviour are investigated:

| Outcome | Operational definition |
|---|---|
| First-pass gaze duration | Duration of the first-pass gaze on a word |
| Any fixation | Whether a word received at least one fixation during reading |
| Positive total dwell time | Total dwell time for words that received at least one fixation |

These outcomes capture different aspects of reading and are analysed separately.

## Statistical modelling

The main model sequence progressively introduces additional linguistic information:

- **M0 — Baseline:** Word length and SUBTLEX-US frequency.
- **M1 — Human-derived predictors:** Adds human orthographic surprisal, POS surprisal, and LSA contextual association.
- **M2 — Language-model predictor:** Adds interpolated statistical language-model surprisal.

Mixed-effects models account for variation across participants, passages, and word-level areas of interest. Participant-specific random slopes are used to accommodate individual differences in predictor effects.

The primary gaze-duration analysis also includes dispersion modelling and a Student-t sensitivity analysis.

## Main findings

Language-model surprisal showed a positive conditional association with all three reading outcomes.

| Outcome | Main language-model surprisal result |
|---|---|
| First-pass gaze duration | Approximately 1.85% longer gaze duration per standard-deviation increase in surprisal |
| Any fixation | Approximately 12% higher odds of receiving a fixation per standard-deviation increase |
| Positive total dwell time | Approximately 1.68% longer dwell time per standard-deviation increase, conditional on fixation |

The primary result was robust across the Gaussian and Student-t model specifications examined.

However, statistical significance did not translate into a meaningful predictive improvement in the primary cross-validation analysis.

In five-fold passage-grouped cross-validation, adding the fixed language-model surprisal effect improved pooled RMSE by approximately 0.022% and MAE by approximately 0.017%. Bootstrap confidence intervals included zero.

This distinction is important: the language model captured information conditionally associated with reading behaviour, but the analysis did not establish a reliable practical improvement in prediction on unseen passages.

## Generalisation and limitations

The primary cross-validation design holds out passages and their associated word-level AOIs while retaining readers represented in the training data. It therefore evaluates generalisation to unseen passages for known readers, not generalisation to entirely unseen readers.

The secondary fixation and positive-dwell analyses provide complementary evidence, but equivalent cross-validation was not conducted for these outcomes.

The project uses observational data. Its results support conditional associations rather than causal conclusions. Residual heteroscedasticity also remains a limitation in the positive total-dwell analysis.

## Repository structure

```text
human-language-processing/
├── docs/
│   ├── analysis_protocol.md
│   ├── data_cleaning_protocol.md
│   ├── references.md
│   └── results_summary.md
├── scripts/
│   ├── project_paths.py
│   ├── build_database.py
│   ├── build_analysis_datasets.py
│   ├── build_provo_lm_aoi_alignment.py
│   ├── build_interpolated_provo_model.py
│   ├── integrate_provo_aoi_surprisal_v2.py
│   ├── integrate_provo_subtlex_frequency.py
│   ├── prepare_secondary_outcomes.R
│   └── archive/
│       └── integrate_provo_aoi_surprisal_legacy.py
├── data/
│   ├── raw/          # Excluded from version control
│   └── processed/    # Excluded from version control
├── database/         # Local SQLite database; excluded
├── reports/
│   ├── figures/      # Generated; excluded
│   └── results/      # Generated; excluded
├── src/
│   └── analysis/
├── requirements.txt
└── README.md


## Reproducibility

### Repository dependencies

This project uses a companion repository:

- [ElahAura/statistical-language-model](https://github.com/ElahAura/statistical-language-model)
- Reference commit inspected during documentation: `def76feca2b81b08633bbf0ca7f08de2898c5b60`
- Branch: `main`

The companion repository supplies the tokenizer, vocabulary construction, n-gram counting, and language-model implementation.

### Repository configuration

By default, place both repositories in the same parent directory:

```text
parent-directory/
├── human-language-processing/
└── statistical-language-model/
```

The active scripts use `scripts/project_paths.py` to locate both repositories.

For a different directory layout, set the environment variable:

```bash
export STATISTICAL_LANGUAGE_MODEL_ROOT="/path/to/statistical-language-model"
```

### Python environments

The projects use separate Python environments.

**Human language processing:**

```bash
cd human-language-processing
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Statistical language model:**

```bash
cd statistical-language-model
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The interpolated language-model workflow requires the companion environment because it uses PyArrow to read WikiText-2 Parquet files.

From the human-language-processing repository root:

```bash
cd ../statistical-language-model
.venv/bin/python ../human-language-processing/scripts/build_interpolated_provo_model.py
```

### R environment

The reported mixed-effects analyses used:

- R 4.3.3
- `lme4` 1.1-35.1
- `glmmTMB` 1.1.8

The dispersion-model interpretation is specific to `glmmTMB` 1.1.8.

### Required datasets

The following data are not included in version control:

- PROVO source CSV files under `data/raw/provo/`.
- SUBTLEX-US frequency data under `data/raw/external/subtlex_us/`.
- WikiText-2 training, validation, and test files under the companion repository's `data/raw/wikitext-2/`.

See [`docs/references.md`](docs/references.md) for publication details and dataset links.

### Main processing sequence

1. `build_database.py` — construct the PROVO SQLite database.
2. `build_analysis_datasets.py` — construct outcome-specific candidate datasets.
3. `build_provo_lm_aoi_alignment.py` — align PROVO AOIs with language-model tokens.
4. `build_interpolated_provo_model.py` — tune interpolation weights using WikiText-2 and score PROVO.
5. `integrate_provo_aoi_surprisal_v2.py` — integrate language-model surprisal.
6. `enrich_provo_subtlex_frequency.py` — match SUBTLEX-US frequencies to LM tokens.
7. `integrate_provo_subtlex_frequency.py` — integrate lexical frequency into candidate datasets.
8. `audit_provo_model_readiness.py` — audit model eligibility and sample sizes.
9. `prepare_secondary_outcomes.R` — construct the secondary-outcome analysis datasets.

The primary gaze models are fitted using the M0, M1, and M2 scripts. Subsequent scripts perform random-slope modelling, dispersion analysis, sensitivity testing, matched comparisons, and cross-validation.

Separate scripts handle the secondary fixation and positive-dwell analyses.

### Cross-validation

The primary analysis uses five passage-grouped folds to evaluate prediction on unseen passages and AOIs for readers represented in the training data. It does not test generalisation to entirely unseen readers.

The combined prediction file contains 107,197 observations and 107,197 unique participant-passage-AOI identifiers. AOI identifiers must be preserved as character strings rather than converted to numeric values.

The original cross-validation driver was interrupted. The five-fold predictions were subsequently assembled, audited, and used in the reported bootstrap comparisons.

### Data and generated outputs

Raw source data, processed datasets, the local SQLite database, and generated model objects are excluded from version control.

The repository contains the preparation and analysis scripts and documentation, but not all data and generated outputs needed for a self-contained reproduction.

## Project documentation

- [Data cleaning and analysis-set protocol](docs/data_cleaning_protocol.md)
- [Statistical analysis protocol](docs/analysis_protocol.md)
- [Detailed numerical results](docs/results_summary.md)
- [References and dataset sources](docs/references.md)
