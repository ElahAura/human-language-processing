library(glmmTMB)

OUT <- "reports/results"

analysis <- readRDS(
  "data/processed/model_ready/positive_total_dwell_core_clean_lm.rds"
)

D0 <- readRDS(
  file.path(OUT, "secondary_dwell_M2_random_slopes.rds")
)

cat("glmmTMB version:", as.character(packageVersion("glmmTMB")), "\n")
cat("Observations:", nrow(analysis), "\n")

stopifnot(
  nrow(analysis) == 128463,
  nobs(D0) == 128463,
  D0$fit$convergence == 0,
  isTRUE(D0$sdr$pdHess)
)

# Preserve the exact conditional mean formula and random effects.
mean_formula <- formula(D0)

control_settings <- glmmTMBControl(
  optCtrl = list(
    iter.max = 10000,
    eval.max = 10000
  )
)

fit_or_load <- function(dispersion_formula, label) {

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
    formula = mean_formula,
    dispformula = dispersion_formula,
    data = analysis,
    family = gaussian(),
    REML = FALSE,
    control = control_settings
  )

  saveRDS(model, path)

  cat("Checkpoint saved:", path, "\n")
  cat("Convergence:", model$fit$convergence, "\n")
  cat("Positive-definite Hessian:", model$sdr$pdHess, "\n")
  flush.console()

  model
}

# D1: dispersion varies with word length.
D1 <- fit_or_load(
  ~ z_Word_Length,
  "D1_length_dispersion"
)

# D2: dispersion varies with word length and frequency.
D2 <- fit_or_load(
  ~ z_Word_Length + z_SUBTLEX_Lg10CD,
  "D2_lexical_dispersion"
)

# Validate all models.
models <- list(D0 = D0, D1 = D1, D2 = D2)

for (name in names(models)) {

  model <- models[[name]]

  cat("\n", name, "\n")
  cat("N:", nobs(model), "\n")
  cat("Convergence:", model$fit$convergence, "\n")
  cat("Positive-definite Hessian:", model$sdr$pdHess, "\n")

  stopifnot(
    nobs(model) == 128463,
    model$fit$convergence == 0,
    isTRUE(model$sdr$pdHess)
  )
}

# Nested likelihood-ratio comparisons.
cat("\n=== DISPERSION MODEL COMPARISONS ===\n")

comparison <- anova(D0, D1, D2)
print(comparison)

write.csv(
  as.data.frame(comparison),
  file.path(OUT, "secondary_dwell_dispersion_comparisons.csv")
)

# Model fit statistics.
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
  file.path(OUT, "secondary_dwell_dispersion_fit_statistics.csv"),
  row.names = FALSE
)

cat("\n=== MODEL FIT STATISTICS ===\n")
print(fit_statistics, row.names = FALSE)

# Conditional mean effects and dispersion coefficients.
for (name in c("D1", "D2")) {

  model <- models[[name]]

  cat("\n=== ", name, " CONDITIONAL FIXED EFFECTS ===\n")
  print(fixef(model)$cond)

  cat("\n=== ", name, " DISPERSION EFFECTS ===\n")
  print(fixef(model)$disp)
}

cat("\nDispersion modelling completed.\n")
