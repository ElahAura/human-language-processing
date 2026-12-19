
#!/usr/bin/env Rscript

suppressPackageStartupMessages(library(glmmTMB))

# Positive total dwell duration: Gaussian models of log duration.
# M0: lexical controls
# M1: controls + human-derived predictability
# M2: M1 + statistical language-model surprisal

OUT <- "reports/results"

DATA_PATH <- paste0(
  "data/processed/model_ready/",
  "positive_total_dwell_core_clean_lm.rds"
)

cat("Loading positive total dwell dataset.\n")
flush.console()

analysis <- readRDS(DATA_PATH)

# ------------------------------------------------------------
# 1. Validate the analysis dataset
# ------------------------------------------------------------

stopifnot(
  nrow(analysis) == 128463,
  nlevels(analysis$Participant_ID) == 84,
  nlevels(analysis$Text_ID) == 55,
  nlevels(analysis$Item_ID) == 2345,
  !anyDuplicated(analysis$observation_id),
  all(analysis$IA_DWELL_TIME > 0),
  all(is.finite(analysis$Log_Total_Dwell))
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

cat("\nPositive total dwell duration (ms):\n")
print(summary(analysis$IA_DWELL_TIME))

cat("\nLog total dwell duration:\n")
print(summary(analysis$Log_Total_Dwell))

cat("\nLog-duration skewness:\n")
print(
  mean(
    (analysis$Log_Total_Dwell -
       mean(analysis$Log_Total_Dwell))^3
  ) / sd(analysis$Log_Total_Dwell)^3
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
  "Log_Total_Dwell ~",
  "z_Word_Length +",
  "z_SUBTLEX_Lg10CD +",
  random_intercepts
))

formula_M1 <- as.formula(paste(
  "Log_Total_Dwell ~",
  "z_Word_Length +",
  "z_SUBTLEX_Lg10CD +",
  "z_human_orthographic_surprisal_bits +",
  "z_human_pos_surprisal_bits +",
  "z_LSA_Context_Score +",
  random_intercepts
))

formula_M2 <- as.formula(paste(
  "Log_Total_Dwell ~",
  "z_Word_Length +",
  "z_SUBTLEX_Lg10CD +",
  "z_human_orthographic_surprisal_bits +",
  "z_human_pos_surprisal_bits +",
  "z_LSA_Context_Score +",
  "z_Interpolated_AOI_Surprisal_Bits +",
  random_intercepts
))

control_settings <- glmmTMBControl(
  optCtrl = list(
    iter.max = 10000,
    eval.max = 10000
  )
)

# ------------------------------------------------------------
# 3. Fit or load individual models
# ------------------------------------------------------------

fit_or_load <- function(formula, label) {

  path <- file.path(
    OUT,
    paste0("secondary_dwell_", label, ".rds")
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
    family = gaussian(),
    REML = FALSE,
    control = control_settings
  )

  saveRDS(model, path)

  cat("Saved:", path, "\n")
  cat("Convergence:", model$fit$convergence, "\n")
  cat("Positive-definite Hessian:", model$sdr$pdHess, "\n")
  flush.console()

  model
}

M0 <- fit_or_load(formula_M0, "M0_baseline")
M1 <- fit_or_load(formula_M1, "M1_human_predictability")
M2 <- fit_or_load(formula_M2, "M2_lm_surprisal")

# ------------------------------------------------------------
# 4. Validate models
# ------------------------------------------------------------

models <- list(M0 = M0, M1 = M1, M2 = M2)

for (name in names(models)) {

  model <- models[[name]]

  cat("\n", name, "\n")
  cat("Observations:", nobs(model), "\n")
  cat("Convergence:", model$fit$convergence, "\n")
  cat("Positive-definite Hessian:", model$sdr$pdHess, "\n")

  stopifnot(nobs(model) == 128463)
}

# ------------------------------------------------------------
# 5. Nested comparisons
# ------------------------------------------------------------

cat("\n=== NESTED MODEL COMPARISONS ===\n")

comparison <- anova(M0, M1, M2)
print(comparison)

write.csv(
  as.data.frame(comparison),
  file.path(OUT, "secondary_dwell_model_comparisons.csv")
)

# ------------------------------------------------------------
# 6. Fixed-effect coefficients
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
    Relative_Percent_Change = (
      exp(coefficient_matrix[, "Estimate"]) - 1
    ) * 100,
    row.names = NULL
  )

  coefficient_tables[[name]] <- coefficients

  writeLines(
    capture.output(summary(model)),
    file.path(
      OUT,
      paste0("secondary_dwell_", name, "_summary.txt")
    )
  )
}

all_coefficients <- do.call(rbind, coefficient_tables)

write.csv(
  all_coefficients,
  file.path(OUT, "secondary_dwell_coefficients.csv"),
  row.names = FALSE
)

# ------------------------------------------------------------
# 7. Fit statistics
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
  file.path(OUT, "secondary_dwell_model_fit_statistics.csv"),
  row.names = FALSE
)

cat("\n=== MODEL FIT STATISTICS ===\n")
print(fit_statistics, row.names = FALSE)

cat("\nAll positive total dwell models completed.\n")
