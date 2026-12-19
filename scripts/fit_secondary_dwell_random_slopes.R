library(glmmTMB)

OUT <- "reports/results"

analysis <- readRDS(
  "data/processed/model_ready/positive_total_dwell_core_clean_lm.rds"
)

M2 <- readRDS(
  file.path(OUT, "secondary_dwell_M2_lm_surprisal.rds")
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
  nrow(analysis) == 128463,
  nobs(M2) == 128463,
  all(complete.cases(analysis[, predictors]))
)

random_slope_formula <- as.formula(
  paste(
    "Log_Total_Dwell ~",
    paste(predictors, collapse = " + "),
    "+ diag(1 +",
    paste(predictors, collapse = " + "),
    "| Participant_ID)",
    "+ (1 | Text_ID) + (1 | Item_ID)"
  )
)

output_path <- file.path(
  OUT, "secondary_dwell_M2_random_slopes.rds"
)

cat("=== FITTING PARTICIPANT RANDOM-SLOPE MODEL ===\n")
cat("Observations:", nrow(analysis), "\n")
flush.console()

M2_random_slopes <- glmmTMB(
  formula = random_slope_formula,
  data = analysis,
  family = gaussian(),
  REML = FALSE,
  control = glmmTMBControl(
    optCtrl = list(
      iter.max = 10000,
      eval.max = 10000
    )
  )
)

saveRDS(M2_random_slopes, output_path)

cat("\n=== CONVERGENCE ===\n")
cat("Code:", M2_random_slopes$fit$convergence, "\n")
cat("Positive-definite Hessian:", M2_random_slopes$sdr$pdHess, "\n")

cat("\n=== MODEL COMPARISON ===\n")

print(data.frame(
  Model = c("Random intercepts", "Participant random slopes"),
  AIC = c(AIC(M2), AIC(M2_random_slopes)),
  BIC = c(BIC(M2), BIC(M2_random_slopes)),
  LogLik = c(
    as.numeric(logLik(M2)),
    as.numeric(logLik(M2_random_slopes))
  )
))

cat("\n=== RANDOM EFFECTS ===\n")
print(VarCorr(M2_random_slopes))

cat("\n=== FIXED EFFECTS ===\n")

beta <- fixef(M2_random_slopes)$cond
se <- sqrt(diag(vcov(M2_random_slopes)$cond))

results <- data.frame(
  Estimate = beta,
  SE = se,
  z = beta / se,
  p = 2 * pnorm(abs(beta / se), lower.tail = FALSE),
  Percentage_Change = (exp(beta) - 1) * 100,
  CI_Lower_Percent = (exp(beta - 1.96 * se) - 1) * 100,
  CI_Upper_Percent = (exp(beta + 1.96 * se) - 1) * 100
)

print(results)

cat("\nRandom-slope model completed.\n")
flush.console()
