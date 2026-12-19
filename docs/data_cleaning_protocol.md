# PROVO Data Cleaning and Analysis-Set Protocol

**Project:** Human Language Processing and Computational Models of Meaning: A Data-Driven Investigation  
**Protocol version:** 1.0  
**Status:** Retrospective documentation of data preparation, alignment, and model-sample construction  
**Data:** PROVO eye-tracking corpus and predictability norms; SUBTLEX-US frequency data; WikiText-2 language-model scores

> This document records the data preparation and sample-construction decisions used in the completed analyses. It is not a preregistration. The procedures developed iteratively through source inspection, database construction, alignment audits, predictor integration, and model-readiness checks.

## 1. Purpose

This protocol documents how the original PROVO data are represented in the project database, how linguistic predictors are aligned with eye-tracking observations, and how outcome-specific candidate and model-ready datasets are constructed.

The SQLite database serves as the project's local analytical source. Original CSV files are retained unchanged in `data/raw/`. Processing and analysis scripts write separate datasets and reports to `data/processed/` and `reports/`; they do not overwrite the raw source files.

The protocol distinguishes:

- Source records and identifiers;
- Word-token and eye-tracking alignment;
- Candidate outcome datasets;
- Predictor-specific eligibility;
- Final model-ready samples.

A candidate dataset is not automatically a final model sample. Final sample sizes depend on outcome eligibility, predictor availability, and the requirements of each model comparison.

## 2. Source data and observational structure

The project uses the following sources:

- PROVO eye-tracking data: `Provo_Corpus-Eyetracking_Data.csv`;
- PROVO predictability norms: `Provo_Corpus-Predictability_Norms.csv`;
- SUBTLEX-US lexical frequency data;
- WikiText-2, used to train the statistical n-gram language model.

The relational database contains eye-tracking observations, predictability responses, participant and passage information, word-token records, source metadata, and data-quality information.

The principal eye-tracking observational unit is a participant-by-interest-area observation (`observation_id`). Linguistic predictors such as word length, frequency, and human predictability scores are associated with word tokens and can therefore be repeated across readers.

Descriptive summaries and predictor correlations must distinguish unique word tokens from participant-by-token observations. Treating every repeated eye-tracking observation as an independent lexical item would inflate the apparent amount of linguistic information.

## 3. Identifier and source-alignment policy

The following principles govern source alignment:

1. Preserve original source identifiers, including `Text_ID`, `Word_Unique_ID`, word positions, and original word labels.
2. Use the database's internal `word_token_id` as the stable relational key within this project.
3. Do not assume `Word_Unique_ID` is globally unique across passages.
4. Do not use `Text_ID + Word_Number` as an unquestioned unique key: source inspection identified positional and label conflicts.
5. Retain source-label agreement and source-presence information in the analytical data.
6. Do not automatically delete, relabel, or merge records with source-label disagreements. Differences can arise from source normalisation conventions, but genuine conflicts also exist.
7. Retain the known `QID2687` conflict and flag it. Do not treat an uncertain human-norm match as reliable without a documented resolution.
8. Keep norms-only tokens in the database and token inventory. Tokens without eye-tracking observations cannot contribute to eye-tracking outcome models.
9. Preserve missing original identifiers as missing. Any reconstructed analytical link must not be presented as an original source identifier.

The internal token key supports relational integrity without changing the source identifiers or concealing their limitations.

## 4. Alignment and data-quality decisions

The alignment process links eye-tracking interest areas to lexical tokens and then links available human-derived predictors to those tokens.

The alignment audit identified several nonstandard cases, including:

- Missing source word identifiers;
- Label and position disagreements;
- Nonlexical interest areas;
- Multiword interest areas;
- Passage-specific text variants.

These cases are not all equivalent. A nonlexical interest area should not be treated as an ordinary word, and a multiword interest area should not automatically be treated as a single-token lexical observation.

The analysis preserves original source values and uses explicit quality checks rather than silently forcing every observation into a word-token match.

The following decisions apply:

- Source-label disagreements are retained and flagged.
- The known conflicting identifier is not silently resolved.
- Nonlexical regions are excluded from analyses requiring a single lexical token.
- Multiword AOIs are not treated as ordinary single-word observations in the clean core language-model analyses.
- Uncertain or missing predictor matches remain ineligible for models requiring those predictors.

The detailed alignment and source-quality evidence is retained in the database and audit outputs.

## 5. Outcome definitions and candidate samples

The outcome definitions are separate because first-pass processing, any fixation, and total dwell time represent different aspects of reading behaviour.

### 5.1 First-pass gaze duration — primary outcome

Outcome: `IA_FIRST_RUN_DWELL_TIME`.

Candidate inclusion rules:

- `word_token_id` is present;
- `IA_SKIP = 0`;
- `IA_FIRST_FIX_PROGRESSIVE = 1`; and
- `IA_FIRST_RUN_DWELL_TIME` is non-missing.

The source audit identified 125,884 linked candidate observations before the final predictor-specific filtering.

The first-pass outcome measures first-pass processing time on an interest area. It does not measure all subsequent attention to that word. An interest area skipped on the first pass may still receive a later fixation, but that later visit does not contribute to this primary first-pass duration outcome.

The final clean language-model sample contains **107,197 observations**, from 84 participants, 55 passages, and 2,345 AOI item levels.

### 5.2 Probability of any fixation — secondary outcome

Define `any_fixation` as:

- `1` when `IA_FIXATION_COUNT > 0`;
- `0` when `IA_FIXATION_COUNT = 0`.

Candidate inclusion rules:

- `word_token_id` is present;
- `IA_FIXATION_COUNT` is observed.

The source audit identified 225,624 linked observations with a known fixation count.

In the audited linked observations, zero total dwell time coincided with zero fixation count, while positive dwell time coincided with a positive fixation count. This is recorded as an empirical validation finding for this dataset, not assumed to be a universal property of eye-tracking data.

This outcome represents whether an interest area received any recorded fixation during reading. It is not restricted to first-pass fixations.

The final core matched model sample contains **196,980 observations**.

### 5.3 Positive total dwell time — secondary conditional-duration outcome

Outcome: `IA_DWELL_TIME`.

Candidate inclusion rules:

- `word_token_id` is present;
- `IA_DWELL_TIME > 0`.

The source audit identified 149,982 linked positive-duration observations.

Zero-dwell observations are not treated as very short reading times. They represent interest areas with no recorded fixation in this dataset and are represented in the binary fixation analysis instead.

The positive-duration analysis is conditional on an interest area receiving at least one fixation. Its population therefore differs from the population of all word observations.

The final core matched model sample contains **128,463 observations**.

### 5.4 Why final sample sizes differ

The three outcomes have different eligibility rules. Their predictor coverage and complete-case requirements also differ.

The final model samples are therefore:

| Outcome | Final core model sample |
|---|---:|
| First-pass gaze duration | 107,197 |
| Probability of any fixation | 196,980 |
| Positive total dwell time | 128,463 |

These are model-ready sample sizes, not the original candidate counts. Sample-size audits record the exclusions and eligibility requirements used to construct the model samples.

## 6. Predictor preparation and eligibility

### 6.1 Human-derived predictability measures

The PROVO norms provide the following probability-based measures:

- `OrthoMatchModel`;
- `POSMatchModel`;
- `InflectionMatchModel`.

For valid probabilities \(p\) in \((0,1]\), surprisal in bits is calculated as:

\[
S(x)=-\log_2(p)
\]

The derived measures are:

- `human_orthographic_surprisal_bits`;
- `human_pos_surprisal_bits`;
- `human_inflection_surprisal_bits`.

Missing or invalid probabilities remain missing. They are not imputed or arbitrarily clipped.

The core M0–M2 model sequence uses orthographic and POS surprisal. Inflectional surprisal is retained as a separate measure for analyses where its coverage and linguistic applicability support its use.

### 6.2 Inflectional predictability

The PROVO inflection measure is defined for noun number and verb tense. Inflection-specific analyses are therefore restricted to tokens labelled `Noun` or `Verb` with an observed `InflectionMatchModel`.

The audit identified two noun tokens (`food` and `world`, passage 36) with missing raw and model-adjusted inflection values. Their values remain missing. They are omitted only from analyses requiring the inflection predictor.

No values are reconstructed from aggregate response counts.

### 6.3 Semantic measures

Retain:

- `LSA_Context_Score`;
- `LSA_Response_Match_Score`.

These are semantic similarity/context measures, not probabilities. They must not be transformed using `-log2` or described as surprisal.

`LSA_Context_Score` measures semantic association with the preceding passage context and is included in the core model sequence.

`LSA_Response_Match_Score` measures semantic similarity to human cloze responses. Its coverage is highly restricted for function words, so analyses using it are limited to an appropriate content-word population. It is not treated as interchangeable with the context score.

### 6.4 Word length and lexical frequency

- `Word_Length` is retained as a lexical control.
- `Word_POS` and `Word_Content_Or_Function` are retained for linguistic classification, stratification, and relevant restricted analyses.
- `SUBTLEX_Lg10CD` is the primary external lexical-frequency predictor.

SUBTLEX-US frequency values were aligned with PROVO lexical tokens through an explicit token-matching procedure. Unmatched tokens are not assigned invented frequency values.

Alternative SUBTLEX frequency measures were retained for sensitivity checks rather than entered simultaneously with the primary frequency measure.

The source, matching procedure, and relevant bibliographic reference for SUBTLEX-US are documented in `references.md`.

### 6.5 Statistical language-model surprisal

A statistical n-gram language model was trained on WikiText-2. An interpolated model was selected using validation data and used to calculate target-word surprisal for PROVO lexical tokens.

The resulting predictor is `Interpolated_AOI_Surprisal_Bits`.

The PROVO integration distinguishes target-token OOV cases from context OOV cases. An observation is considered eligible for the clean language-model analysis only when the required surprisal value is available and the target and context OOV checks pass.

Unknown-token substitutions are not treated as ordinary language-model predictions.

The overlap audit found no exact full-passage matches and no matches of eight or more consecutive tokens between the PROVO passages and WikiText-2. This provides evidence against longer exact textual overlap, but does not establish that shorter phrase overlap or paraphrasing is absent.

## 7. Model-ready sample construction

Candidate outcome datasets are filtered further according to the predictors required by each model.

The core model sequence uses six predictors:

1. Word length;
2. SUBTLEX-US frequency (`SUBTLEX_Lg10CD`);
3. Human orthographic surprisal;
4. Human POS surprisal;
5. `LSA_Context_Score`; and
6. Interpolated language-model surprisal.

The following additional eligibility rules apply to the clean core language-model samples:

- Required participant, passage, and AOI identifiers must be available.
- The observation must satisfy the outcome-specific inclusion rules.
- Word length and SUBTLEX frequency must be available.
- The AOI must be confirmed as a single-token AOI; unknown multiword status is not automatically treated as false.
- The required human-derived predictors must be available.
- The interpolated language-model surprisal must be available.
- Target and context OOV checks must pass.

The multiword-AOI eligibility check uses an explicit boolean interpretation. Missing or unknown values are not silently converted to `FALSE`.

Complete-case eligibility is determined separately for each outcome and model specification. Measures with narrower coverage, such as inflectional surprisal and response-match similarity, are not imposed as universal requirements on the six-predictor core model.

The model-readiness audit records the sample construction and sample sizes for the different predictor requirements.

## 8. Missingness, duplicate responses, and label disagreements

1. Do not impute predictor values in the core analysis datasets.
2. Do not automatically remove source response rows flagged as exact or repeated target-response duplicates.
3. Do not reconstruct human completion proportions by summing response counts unless the inconsistencies in the supplied norms file have been resolved and the procedure is documented.
4. The two missing noun inflection scores remain missing.
5. Tokens with no grouped POS label are not assigned a POS category by guesswork.
6. Candidate datasets preserve outcome-eligible observations when candidate predictors are missing. Complete-case sample sizes are reported separately for each model.
7. Missing source identifiers remain distinguishable from internal analytical identifiers.
8. Source-label disagreements and uncertain alignments are retained as documented quality issues rather than silently corrected.

## 9. Reproducibility and generated outputs

Run scripts from the repository root.

The dataset-building workflow includes:

```bash
python scripts/build_analysis_datasets.py
```

The build script writes the candidate datasets and associated reports, including:

- `data/processed/gaze_duration_candidates.csv`;
- `data/processed/fixation_probability_candidates.csv`;
- `data/processed/positive_total_dwell_candidates.csv`;
- `data/processed/word_token_predictors.csv`;
- `reports/results/analysis_sample_flow.csv`;
- `reports/results/analysis_model_sample_sizes.csv`;
- `reports/results/human_probability_transform_checks.csv`; and
- `reports/results/analysis_dataset_build_report.txt`.

Subsequent predictor integration and model-readiness steps produce additional processed datasets and audit outputs. In particular, `scripts/audit_provo_model_readiness.py` records the eligibility and sample sizes used in the core outcome models. Its outputs include:

- `reports/results/provo_model_sample_size_audit.csv`;
- `reports/results/provo_model_sample_size_metadata.json`.

The generated candidate datasets must not be confused with the final model-ready samples. The relevant audit outputs and model scripts determine the final observation sets used in estimation.

Raw source files, processed datasets, the local SQLite database, and generated model objects are excluded from version control. Reproduction requires obtaining the original source data and relevant external frequency data separately, then running the preparation and analysis scripts in the documented software environment.



## 10. References

See `references.md` for the bibliographic details and dataset links for PROVO, SUBTLEX-US, and WikiText-2.
