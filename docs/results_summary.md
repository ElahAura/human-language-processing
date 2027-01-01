# Results Summary

**Project:** Human Language Processing and Computational Models of Meaning: A Data-Driven Investigation

**Scope of these estimates.** All coefficients, model comparisons and prediction errors below refer to the original scoring procedure. For a two-word context absent from training, that procedure assigns total probability mass of 0.90. Throughout this summary, “language-model surprisal” refers to the negative log of the original score. The [methodological note](analysis_protocol.md#missing-histories-in-the-original-score) explains the consequence for interpretation. These estimates have not been recomputed with a normalised predictor.

## 1. Scope and interpretation

This project examines whether human-derived linguistic predictability measures and statistical language-model surprisal are associated with human reading behaviour.

Three outcomes were analysed:

1. First-pass gaze duration.
2. Probability of any fixation on a word.
3. Positive total dwell time, conditional on a word receiving at least one fixation.

The outcomes represent different aspects of reading behaviour and must not be treated as interchangeable.

All reported effects are conditional statistical associations. They do not establish causal effects. In particular, statistically significant model comparisons do not necessarily imply practically meaningful improvements in prediction.

## 2. Primary outcome: first-pass gaze duration

### Sample and model structure

The primary analysis used **107,197 observations**, covering 84 participants, 55 passages, and 2,345 word-level AOIs.

The outcome was log-transformed first-pass gaze duration.

The initial model sequence was:

- **M0:** word length and SUBTLEX-US frequency.
- **M1:** M0 plus human orthographic surprisal, human POS surprisal, and LSA contextual association.
- **M2:** M1 plus interpolated statistical language-model surprisal.

### Initial model comparisons

| Model | AIC | BIC | Log-likelihood |
|---|---:|---:|---:|
| M0 | 109,418.0 | 109,485.1 | -54,702.01 |
| M1 | 109,338.7 | 109,434.5 | -54,659.3 |
| M2 | 109,325.4 | 109,430.8 | -54,651.7 |

Adding the human-derived predictors improved fit over M0: likelihood-ratio test χ²(3) = 85.331, p < .001.

Adding language-model surprisal improved fit over M1: χ²(1) = 15.277, p = 9.285 × 10⁻⁵.

### Participant-specific random slopes

The M2 model was extended with participant-specific random slopes for the six fixed-effect predictors, alongside participant, passage, and AOI random intercepts. The primary model used uncorrelated participant-specific slopes.

The random-slope model had AIC = 108,102.4, BIC = 108,265.3, and log-likelihood = -54,034.18.

In this model, the language-model surprisal coefficient was positive (β = 0.018089). This indicates that higher surprisal was associated with longer first-pass gaze duration, conditional on the other predictors and the model's random effects.

### Dispersion modelling and matched LM comparison

The Gaussian model's residual dispersion was not constant. Three dispersion specifications were compared:

- D0: constant dispersion.
- D1: dispersion modelled as a function of word length.
- D2: dispersion modelled as a function of word length and SUBTLEX-US frequency.

| Model | AIC |
|---|---:|
| D0 | 108,102.4 |
| D1 | 106,851.0 |
| D2 | 106,690.7 |

Both additions improved model fit. However, the dispersion model did not eliminate residual heteroscedasticity.

A matched comparison tested the contribution of the fixed language-model surprisal effect while retaining its participant-specific random slope in the reduced model.

In D2, the full model estimated:

- β = 0.01831
- SE = 0.00500
- 95% CI = [0.00852, 0.02811]
- Likelihood-ratio test: χ²(1) = 13.318, p = .000263

The estimated association corresponds to approximately 1.85% longer gaze duration per standard-deviation increase in language-model surprisal.

### Student-t sensitivity analysis

A Student-t error distribution was fitted as a robustness check using the same observations and random-effects structure.

The language-model surprisal coefficient remained positive:

- β = 0.018712
- SE = 0.005044
- 95% CI = [0.00882, 0.02860]
- p = .000208

The matched full-versus-reduced comparison also favoured the full model: χ²(1) = 13.648, p = .000221.

The result was therefore robust to this alternative residual distribution.

### Passage-grouped cross-validation

Five-fold cross-validation evaluated prediction on unseen passages and AOIs for readers represented in the training data. Each fold held out 11 passages.

| Metric | Full model | Reduced model |
|---|---:|---:|
| Pooled RMSE | 0.411418 | 0.411507 |
| Pooled MAE | 0.318730 | 0.318784 |

The full model's improvements were extremely small:

- RMSE improvement: approximately 0.022%.
- MAE improvement: approximately 0.017%.

Passage-level bootstrap confidence intervals for the full-minus-reduced metric differences included zero:

- RMSE difference: [-0.00024585, 0.00006374].
- MAE difference: [-0.00019614, 0.00009370].

Thus, the fixed language-model surprisal effect showed a statistically significant conditional association in the fitted models, but the cross-validation results did not establish a reliable practical improvement in prediction on unseen passages.

This validation design does **not** test generalisation to entirely unseen readers, because participant-specific effects were retained for known readers.

## 3. Secondary outcome: probability of any fixation

### Outcome and sample

The binary outcome was defined as whether `IA_FIXATION_COUNT` was greater than zero.

This means **any fixation during reading**, including later fixations. It does not mean first-pass fixation probability.

The final matched sample contained **196,980 observations**, from 84 participants, 55 passages, and 2,345 AOIs.

### Initial model comparisons

| Model | AIC | BIC | Log-likelihood |
|---|---:|---:|---:|
| M0 | 207,262.0 | 207,323.1 | -103,625.0 |
| M1 | 206,830.4 | 206,922.1 | -103,406.2 |
| M2 | 206,797.5 | 206,899.4 | -103,388.8 |

Adding human-derived predictors improved fit over M0: χ²(3) = 437.636, p < .001.

Adding language-model surprisal improved fit over M1: χ²(1) = 34.824, p = 3.609 × 10⁻⁹.

### Random-slope model and LM effect

The participant-specific random-slope M2 model converged with a positive-definite Hessian.

A matched comparison retained the participant-specific language-model surprisal random slope in both the full and reduced models, while removing the fixed LM effect only from the reduced model.

For the full model:

- β = 0.113447
- SE = 0.023798
- Odds ratio = 1.120
- Approximate 95% OR CI = [1.069, 1.174]
- p = 1.868 × 10⁻⁶

A one-standard-deviation increase in language-model surprisal was associated with approximately 12% higher odds of any fixation, conditional on the other predictors.

This is an association with whether a word received a fixation at any point in reading. It should not be interpreted as a first-pass skipping effect.

## 4. Secondary outcome: positive total dwell time

### Outcome and sample

This analysis used positive total dwell time only. Consequently, it is conditional on the word having received at least one fixation.

The final matched sample contained **128,463 observations**, from 84 participants, 55 passages, and 2,345 AOIs.

### Initial model comparisons

| Model | AIC | BIC | Log-likelihood |
|---|---:|---:|---:|
| M0 | 163,783.2 | 163,851.5 | -81,884.59 |
| M1 | 163,621.3 | 163,718.9 | -81,800.63 |
| M2 | 163,612.2 | 163,719.6 | -81,795.08 |

Adding human-derived predictors improved fit over M0: χ²(3) = 167.917, p < .001.

Adding language-model surprisal improved fit over M1: χ²(1) = 11.097, p = .000865.

### Random slopes and dispersion

The M2 model was extended with participant-specific random slopes.

As with the primary gaze outcome, the residual dispersion was not constant. D0, D1, and D2 dispersion specifications were compared.

| Model | AIC | BIC | Log-likelihood |
|---|---:|---:|---:|
| D0 | 162,160.1 | 162,326.1 | -81,063.06 |
| D1 | 161,784.7 | 161,960.4 | -80,874.35 |
| D2 | 161,762.4 | 161,947.9 | -80,862.21 |

The dispersion model improved fit, but residual heteroscedasticity remained.

### Matched LM comparison

The full and reduced D2 models used the same observations and dispersion specification. The reduced model retained the participant-specific LM random slope but omitted the fixed LM effect.

For the full model:

- β = 0.016622
- SE = 0.005341
- 95% CI = [0.00615, 0.02709]
- p = .001856
- Likelihood-ratio test: χ²(1) = 9.629, p = .001916

The estimated association corresponds to approximately 1.68% longer positive total dwell time per standard-deviation increase in language-model surprisal.

This finding applies only to observations with positive dwell time. It does not describe the probability of a word being fixated.

## 5. Overall interpretation

Across all three outcomes, language-model surprisal had a positive conditional association with human reading behaviour:

- **First-pass gaze duration:** approximately 1.85% longer per standard-deviation increase in surprisal in the matched Gaussian D2 comparison.
- **Any fixation:** approximately 12% higher odds per standard-deviation increase in surprisal.
- **Positive total dwell time:** approximately 1.68% longer per standard-deviation increase in surprisal, conditional on a fixation occurring.

The consistency of the positive association across distinct reading measures provides supporting evidence that the statistical language model captures information relevant to human reading behaviour beyond the other predictors included in these models.

However, the primary cross-validation results show that this statistically significant contribution did not translate into a reliable practical improvement in prediction on unseen passages. The distinction between conditional association and out-of-sample predictive performance is central to the interpretation.

## 6. Limitations

1. **Observational data:** the analyses identify conditional associations, not causal effects.
2. **Generalisation:** primary cross-validation evaluated unseen passages and AOIs for known readers, not unseen readers.
3. **Secondary outcomes:** equivalent cross-validation was not conducted for the fixation and positive-dwell outcomes.
4. **Outcome definitions:** any fixation includes later fixations, while positive total dwell time is conditional on a fixation occurring.
5. **Complete-case samples:** sample sizes differ because outcome definitions and predictor availability impose different eligibility requirements.
6. **Residual heteroscedasticity:** dispersion modelling improved fit but did not fully resolve residual variation patterns, particularly for positive total dwell time.
7. **Dataset alignment:** source data, token alignment, and predictor coverage impose constraints on which observations can enter each model.
8. **Predictive scope:** the very small cross-validation differences should not be presented as evidence of a meaningful predictive advantage.

## 7. Software and reproducibility

The project uses Python for data processing and auditing, SQLite for relational data management, and R for mixed-effects modelling and cross-validation.

The reported model analyses used R 4.3.3, `lme4` 1.1-35.1, and `glmmTMB` 1.1.8.

The preparation, audit, model-fitting, comparison, and validation scripts are maintained in the repository's `scripts/` directory. Raw source data, processed datasets, the local SQLite database, and generated model objects are excluded from version control. Reproduction therefore requires obtaining the original source data and recreating the analytical datasets and models using the documented procedures.

For data preparation and sample construction, see [`data_cleaning_protocol.md`](data_cleaning_protocol.md). For model specifications and validation procedures, see [`analysis_protocol.md`](analysis_protocol.md). For source publications and dataset links, see [`references.md`](references.md).
