
#!/usr/bin/env Rscript

suppressPackageStartupMessages(library(glmmTMB))

# ------------------------------------------------------------
# Any-fixation probability: nested logistic mixed-effects models
# ------------------------------------------------------------

DATA_PATH <- paste0(
  "data/processed/model_ready/",
  "fixation_probability_core_clean_lm.rds"
)

OUT <- "reports/results"

dir.create(OUT, recursive = TRUE, showWarnings = FALSE)

cat("Loading model-ready fixation dataset.\n")
flush.console()

analysis <- readRDS(DATA_PATH)

# ------------------------------------------------------------
# 1. Validate data
# ------------------------------------------------------------

stopifnot(
  nrow(analysis) == 196980,
  nlevels(analysis$Participant_ID) == 84,
  nlevels(analysis$Text_ID) == 55,
  nlevels(analysis$Item_ID) == 2345,
  !anyDuplicated(analysis$observation_id),
  all(analysis$Any_Fixation %in% c(0, 1))
)

predictors <- c(
  "z_Word_Length",
  "z_SUBTLEX_Lg10CD",
  "z_human_orthographic_surprisal_bits",
  "z_human_pos_surprisal_bits",
  "z_LSA_Context_Score",
  "z_Interpolated_AOI_Surprisal_Bits"
)

stopifnot(
  all(complete.cases(analysis[, predictors])),
  all(is.finite(as.matrix(analysis[, predictors])))
)

cat("\n=== SAMPLE VALIDATION ===\n")
cat("Observations:", nrow(analysis), "\n")
cat("Participants:", nlevels(analysis$Participant_ID), "\n")
cat("Passages:", nlevels(analysis$Text_ID), "\n")
cat("AOIs:", nlevels(analysis$Item_ID), "\n")

cat("\nOutcome distribution:\n")
print(table(analysis$Any_Fixation))

cat(
  "\nObserved fixation proportion:",
  mean(analysis$Any_Fixation),
  "\n"
)

# ------------------------------------------------------------
# 2. Define nested model formulas
# ------------------------------------------------------------

random_intercepts <- paste(
  "(1 | Participant_ID) +",
  "(1 | Text_ID) +",
  "(1 | Item_ID)"
)

formula_M0 <- as.formula(paste(
  "Any_Fixation ~",
  "z_Word_Length +",
  "z_SUBTLEX_Lg10CD +",
  random_intercepts
))

formula_M1 <- as.formula(paste(
  "Any_Fixation ~",
  "z_Word_Length +",
  "z_SUBTLEX_Lg10CD +",
  "z_human_orthographic_surprisal_bits +",
  "z_human_pos_surprisal_bits +",
  "z_LSA_Context_Score +",
  random_intercepts
))

formula_M2 <- as.formula(paste(
  "Any_Fixation ~",
  "z_Word_Length +",
  "z_SUBTLEX_Lg10CD +",
  "z_human_orthographic_surprisal_bits +",
  "z_human_pos_surprisal_bits +",
  "z_LSA_Context_Score +",
  "z_Interpolated_AOI_Surprisal_Bits +",
  random_intercepts
))

# ------------------------------------------------------------
# 3. Model fitting with individual checkpoints
# ------------------------------------------------------------

control_settings <- glmmTMBControl(
  optCtrl = list(
    iter.max = 10000,
    eval.max = 10000
  )
)

fit_or_load <- function(formula, label) {

  path <- file.path(
    OUT,
    paste0("secondary_fixation_", label, ".rds")
  )

  if (file.exists(path)) {
    cat("\nLoading saved model:", label, "\n")
    flush.console()

    return(readRDS(path))
  }

  cat("\n========================================\n")
  cat("FITTING", label, "\n")
  cat("========================================\n")
  flush.console()

  model <- glmmTMB(
    formula = formula,
    data = analysis,
    family = binomial(link = "logit"),
    control = control_settings
  )

  saveRDS(model, path)

  cat("Saved model:", path, "\n")
  cat("Convergence code:", model$fit$convergence, "\n")
  cat("Positive-definite Hessian:", model$sdr$pdHess, "\n")
  flush.console()

  model
}

M0 <- fit_or_load(formula_M0, "M0_baseline")
M1 <- fit_or_load(formula_M1, "M1_human_predictability")
M2 <- fit_or_load(formula_M2, "M2_lm_surprisal")

# ------------------------------------------------------------
# 4. Validate fitted models
# ------------------------------------------------------------

models <- list(M0 = M0, M1 = M1, M2 = M2)

for (name in names(models)) {

  model <- models[[name]]

  cat("\n", name, "\n")
  cat("Observations:", nobs(model), "\n")
  cat("Convergence:", model$fit$convergence, "\n")
  cat("Positive-definite Hessian:", model$sdr$pdHess, "\n")

  stopifnot(nobs(model) == 196980)
}

# ------------------------------------------------------------
# 5. Nested likelihood-ratio comparisons
# ------------------------------------------------------------

cat("\n=== NESTED MODEL COMPARISONS ===\n")

comparison <- anova(M0, M1, M2)

print(comparison)

comparison_path <- file.path(
  OUT,
  "secondary_fixation_model_comparisons.csv"
)

write.csv(
  as.data.frame(comparison),
  comparison_path
)

# ------------------------------------------------------------
# 6. Save model coefficient tables
# ------------------------------------------------------------

coefficient_tables <- list()

for (name in names(models)) {

  model <- models[[name]]

  coefficient_matrix <- summary(model)$coefficients$cond

  coefficients <- data.frame(
    Model = name,
    Term = rownames(coefficient_matrix),
    Estimate = coefficient_matrix[, "Estimate"],
    SE = coefficient_matrix[, "Std. Error"],
    z_value = coefficient_matrix[, "z value"],
    p_value = coefficient_matrix[, "Pr(>|z|)"],
    OR = exp(coefficient_matrix[, "Estimate"]),
    OR_CI_Lower = exp(
      coefficient_matrix[, "Estimate"] -
        1.96 * coefficient_matrix[, "Std. Error"]
    ),
    OR_CI_Upper = exp(
      coefficient_matrix[, "Estimate"] +
        1.96 * coefficient_matrix[, "Std. Error"]
    ),
    row.names = NULL
  )

  coefficient_tables[[name]] <- coefficients

  summary_path <- file.path(
    OUT,
    paste0("secondary_fixation_", name, "_summary.txt")
  )

  writeLines(
    capture.output(summary(model)),
    summary_path
  )
}

all_coefficients <- do.call(
  rbind,
  coefficient_tables
)

write.csv(
  all_coefficients,
  file.path(
    OUT,
    "secondary_fixation_coefficients.csv"
  ),
  row.names = FALSE
)

# ------------------------------------------------------------
# 7. Model fit statistics and diagnostics
# ------------------------------------------------------------

fit_statistics <- do.call(
  rbind,
  lapply(names(models), function(name) {

    model <- models[[name]]

    data.frame(
      Model = name,
      N = nobs(model),
      AIC = AIC(model),
      BIC = BIC(model),
      LogLik = as.numeric(logLik(model)),
      Parameters = attr(logLik(model), "df"),
      Convergence = model$fit$convergence,
      Positive_Definite_Hessian = model$sdr$pdHess
    )
  })
)

write.csv(
  fit_statistics,
  file.path(
    OUT,
    "secondary_fixation_model_fit_statistics.csv"
  ),
  row.names = FALSE
)

cat("\n=== MODEL FIT STATISTICS ===\n")
print(fit_statistics, row.names = FALSE)

cat("\nAll three fixation models have been processed.\n")
