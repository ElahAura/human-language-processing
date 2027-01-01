# Analysis Protocol

**Project:** Human Language Processing and Computational Models of Meaning: A Data-Driven Investigation  
**Status:** Retrospective documentation of the completed analysis  
**Data:** PROVO eye-tracking corpus and predictability norms

> This document records the analysis actually conducted. It is not a preregistration. The analysis developed iteratively through data inspection, alignment checks, model diagnostics, and sensitivity analyses.

## 1. Research question

To what extent do human-derived lexical, morphosyntactic, and semantic predictability measures explain human reading behaviour, and does surprisal from a statistical language model provide additional predictive information?

The analysis examines whether statistical language-model surprisal contributes information beyond the human-derived predictors included in the core models. It distinguishes statistical association and explanatory contribution from out-of-sample predictive performance. No causal inference is intended.

## 2. Data and analytical units

The study uses the PROVO eye-tracking corpus and its associated predictability norms.

The data contain repeated observations from participants reading passages. The principal analytical units are:

- **Eye-tracking observation:** a participant-by-interest-area observation.
- **Word token:** the lexical item associated with an interest area.
- **Passage:** the text in which the word occurs.
- **Participant:** the reader contributing the observation.
- **AOI item:** an interest area identified within a passage.

Source identifiers are preserved. The internal `word_token_id` is used as a relational key; `Word_Unique_ID` is not assumed to be globally unique. The analysis does not silently repair conflicting source identifiers or treat uncertain alignments as valid matches.

The raw source files are preserved separately from processed analytical datasets. Identifier, alignment, and data-quality decisions are documented in `data_cleaning_protocol.md`.

## 3. Predictors

### 3.1 Lexical controls

The core models include:

- **Word length:** length of the target word.
- **SUBTLEX-US frequency:** `SUBTLEX_Lg10CD` is the primary frequency measure.

Alternative SUBTLEX frequency measures were retained for sensitivity checks rather than entered simultaneously with the primary frequency measure.

### 3.2 Human-derived measures

The PROVO norms provide several human-derived measures:

- `OrthoMatchModel`: orthographic predictability.
- `POSMatchModel`: part-of-speech predictability.
- `InflectionMatchModel`: inflectional predictability.
- `LSA_Context_Score`: semantic association with the preceding passage context.
- `LSA_Response_Match_Score`: semantic similarity to human cloze responses.

The probability-based orthographic and POS measures used in the core models were transformed into surprisal:

\[
S(x)=-\log_2 P(x)
\]

The core M0–M2 model sequence includes:

- Human orthographic surprisal;
- Human POS surprisal; and
- `LSA_Context_Score`.

The LSA context score is a semantic association measure, not a probability or surprisal measure.

Inflectional predictability and LSA response-match scores were also examined in the data-coverage and sample-readiness work. They are not included in the six-predictor core model specification described below. The response-match measure has more restricted coverage and is relevant only to analyses using the appropriate content-word observations. Inflectional missingness is not treated as zero.

### 3.3 Statistical language-model score

A statistical n-gram language model was trained on WikiText-2. An interpolated model was selected using validation data and then used to score PROVO word tokens.

The resulting target-word surprisal measure, `Interpolated_AOI_Surprisal_Bits`, is evaluated as an additional predictor alongside the human-derived measures.

#### Missing histories in the original score

The original analysis uses a weighted sum of unigram, bigram and trigram estimates. The weights, selected on WikiText-2 validation data, are 0.42, 0.48 and 0.10. When a two-word history is absent from training, the trigram denominator is zero. The [scorer](../scripts/build_interpolated_provo_model.py) assigns zero to that component for every continuation. The remaining components sum to 0.90 across the prediction vocabulary, including the end marker. This differs from a known history with an unseen continuation, where a zero estimate for that particular continuation is valid.

To check the scope of the issue, map tokens through the training vocabulary, reset the two start markers at each passage boundary and look up each preceding pair in the training trigram context counts. There are 903 such missing histories among 2,741 PROVO tokens. Restricting the check to single-token regions and the complete first-pass sample leaves 829 of 2,345 word positions, or 36,389 of 107,197 observations. Removing individual unknown words does not remove all unseen combinations.

The name `Interpolated_AOI_Surprisal_Bits` is retained for reproducibility. Here and in the original results, it denotes the negative base-2 logarithm of the original score. A normalised alternative can use the bigram distribution when a two-word history is missing and the unigram distribution if the shorter history is missing too. This requires tuning the weights again on validation data, recomputing predictors and refitting the reading models.

Target-word and context OOV cases are excluded from the clean language-model analysis samples. This avoids treating unknown-token substitutions as ordinary language-model predictions.

The PROVO/WikiText-2 overlap audit found no exact full-passage matches and no matches of eight or more consecutive tokens. This is evidence against longer exact textual overlap, not proof that no shorter phrase overlap or paraphrasing exists.

### 3.4 Core predictor set

The six predictors used in the final core models are:

1. Word length;
2. SUBTLEX-US frequency (`SUBTLEX_Lg10CD`);
3. Human orthographic surprisal;
4. Human POS surprisal;
5. `LSA_Context_Score`; and
6. Interpolated language-model surprisal.

Predictors are standardised for model estimation. The primary gaze models reuse the saved scaling parameters across their model comparisons.

## 4. Outcome definitions

Three outcomes were analysed. They represent different aspects of reading behaviour and are not interchangeable.

### 4.1 Primary outcome: first-pass gaze duration

The primary outcome is `IA_FIRST_RUN_DWELL_TIME`.

An observation is eligible when:

- A valid word-token link is available;
- `IA_SKIP = 0`;
- `IA_FIRST_FIX_PROGRESSIVE = 1`; and
- First-run dwell time is non-missing.

This outcome measures first-pass processing time on an interest area. It does not measure all subsequent attention to that word.

The final clean language-model analysis sample contains **107,197 observations**, from 84 participants, 55 passages, and 2,345 AOI item levels.

### 4.2 Secondary outcome: probability of any fixation

The binary outcome is defined as:

- `IA_FIXATION_COUNT > 0`: at least one recorded fixation;
- `IA_FIXATION_COUNT = 0`: no recorded fixation.

This outcome includes fixations beyond the first pass. It must therefore be interpreted as the probability of any fixation during reading, not as first-pass fixation probability.

The core matched analysis sample contains **196,980 observations**.

### 4.3 Secondary outcome: positive total dwell time

The outcome is `IA_DWELL_TIME`, analysed only for observations with positive total dwell time.

The analysis is therefore conditional on an interest area receiving at least one fixation. Zero-dwell observations are not included in this positive-duration model; they are represented in the binary fixation analysis instead.

The core matched sample contains **128,463 observations**.

### 4.4 Why sample sizes differ

The three outcomes have different eligibility rules. Their predictor coverage and complete-case requirements also differ. Consequently, their sample sizes are not expected to be identical.

The model-readiness audit records the outcome-specific sample construction and predictor eligibility. The sample-size audit outputs are retained under `reports/results/`.

## 5. Model-building strategy

The main model comparisons follow a nested structure:

- **M0 — Baseline:** lexical controls, including word length and SUBTLEX frequency.
- **M1 — Human predictability:** baseline predictors plus human orthographic surprisal, human POS surprisal, and LSA context score.
- **M2 — Language-model increment:** M1 plus statistical language-model surprisal.

The central comparison is M1 against M2. It tests whether adding language-model surprisal improves model fit after accounting for the other predictors.

The initial M0–M2 sequence uses random-intercept models. More developed models then allow participant-specific predictor relationships through random slopes.

### 5.1 Random-effects structure

The models account for repeated observations and grouping by participant, passage, and AOI item.

The final primary gaze model includes:

- A participant random intercept;
- Six uncorrelated participant-specific random slopes, one for each core predictor;
- A passage (`Text_ID`) random intercept; and
- An AOI item (`Item_ID`) random intercept.

The uncorrelated random-slope specification allows the predictor relationships to vary across participants without estimating correlations among the participant-level random effects.

The secondary fixation-probability and positive total-dwell models also use participant-specific random slopes for the six core predictors, alongside passage and AOI item random intercepts.

This structure allows predictor relationships to vary across readers rather than assuming that every participant responds identically.

### 5.2 Matched full-versus-reduced comparisons

Matched full-versus-reduced comparisons retain the same observations and random-effects structure.

The full model includes the population-level language-model surprisal effect. The reduced model removes that fixed effect while retaining the participant-specific random slope for language-model surprisal.

This comparison tests the contribution of the population-level fixed effect without removing participant-level variation associated with that predictor.

## 6. Distributional and sensitivity analyses

### 6.1 Dispersion modelling

Residual diagnostics indicated that residual variability was not constant across the fitted range.

For primary gaze duration and positive total dwell time, dispersion structures were compared:

- **D0:** constant dispersion;
- **D1:** dispersion modelled as a function of word length;
- **D2:** dispersion modelled as a function of word length and SUBTLEX frequency.

These models were compared using likelihood-based model comparisons and information criteria, alongside residual diagnostics.

The dispersion models reduced some residual heteroscedasticity, but did not eliminate it. This limitation is retained in the interpretation.

The binary fixation-probability models use a binomial response and are not part of these Gaussian dispersion comparisons.

### 6.2 Student-t sensitivity analysis

For the primary gaze outcome, a Student-t error distribution was fitted as a robustness check against the Gaussian specification.

The full and reduced Student-t models used the same 107,197 observations and the same participant-specific random-slope structure. Their dispersion formula included word length and SUBTLEX frequency.

The language-model surprisal effect remained positive and statistically significant.

This is a sensitivity analysis, not a replacement for the primary model.

### 6.3 Matched model comparisons

Where the contribution of language-model surprisal was tested directly, the full and reduced models were fitted to the same observations and retained the same random-effects and dispersion structures.

This avoids attributing differences in model fit to changes in sample composition or random-effects specification.

## 7. Out-of-sample evaluation

Cross-validation was conducted for the primary first-pass gaze-duration outcome.

A **five-fold passage-grouped cross-validation** design was used. The 55 passages were assigned to five folds, with 11 passages in each test fold. The fold assignment was generated using seed `20261217`.

Passages, rather than individual observation rows, were assigned to folds. This prevents observations from the same passage from being split between training and test sets.

The full and reduced Student-t models were fitted separately within each fold. Predictor means and standard deviations were recalculated using unique AOIs in the training data and then applied to both the training and test observations. This ensures that the fold-specific standardisation parameters are estimated from training data only.

The evaluation tests prediction for **unseen passages and their associated AOIs, with readers represented in the training data**. It does not test generalisation to entirely unseen readers.

Predictions retain estimated participant-level effects for known readers. Random effects for held-out passage and AOI levels, which are not observed in the training fold, are not estimated from those held-out observations and are set to zero for prediction.

Evaluation used:

- Root mean squared error (RMSE);
- Mean absolute error (MAE);
- Paired passage-level comparisons; and
- Passage-level bootstrap intervals.

The cross-validation results are interpreted separately from in-sample likelihood-ratio tests. A statistically significant model-fit improvement does not automatically imply a meaningful improvement in prediction on held-out passages.

No equivalent cross-validation was conducted for the two secondary outcomes. Their results are treated as complementary outcome analyses, not as independently validated out-of-sample prediction results.

## 8. Interpretation principles

The analysis follows these principles:

1. A positive coefficient indicates a positive conditional association, not a causal effect.
2. A statistically significant likelihood-ratio test indicates improved in-sample model fit under the comparison being made; it does not establish practical predictive value.
3. The magnitude and uncertainty of the effect must be considered alongside its p-value.
4. Results from first-pass gaze, any fixation, and positive total dwell time must be interpreted according to their distinct outcome definitions.
5. Differences in sample size across outcomes are explained by eligibility and complete-case requirements.
6. Cross-validation conclusions apply to the specific generalisation design used: unseen passages and AOIs with known readers.
7. Remaining model limitations, including residual heteroscedasticity, must be reported rather than treated as resolved.
8. Statistical significance and out-of-sample predictive improvement are distinct forms of evidence and must not be conflated.

## 9. Reproducibility and implementation

The analysis uses Python for data processing and auditing, SQLite for relational data management, and R for mixed-effects modelling and cross-validation.

The repository's `scripts/` directory contains the data preparation, audit, model-fitting, comparison, and validation scripts. Raw source data, processed datasets, the local analytical database, and generated model objects are excluded from version control. Reproduction therefore requires obtaining the original source data separately and running the documented preparation and analysis scripts in the appropriate software environment.

The Python dependencies are listed in `requirements.txt`. The R environment used for the reported model analyses included R 4.3.3, `lme4` 1.1-35.1, and `glmmTMB` 1.1.8.

**Version note:** the reported Gaussian dispersion-model interpretation is specific to `glmmTMB` 1.1.8. The package's dispersion parameterisation changed in later versions, so reproducing the analysis with a different version requires checking the relevant documentation and interpretation.

For the full numerical results, see `results_summary.md`. For source publications and dataset references, see `references.md`.
