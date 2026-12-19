library(glmmTMB)

OUT <- "reports/results"

analysis <- readRDS(
  "data/processed/model_ready/fixation_probability_core_clean_lm.rds"
)

full <- readRDS(
  file.path(OUT, "secondary_fixation_M2_random_slopes.rds")
)

stopifnot(nobs(full) == 196980)

# Reduced model:
# Remove the population-average LM fixed effect,
# but retain its participant-specific random slope.

formula_reduced <- Any_Fixation ~
  z_Word_Length +
  z_SUBTLEX_Lg10CD +
  z_human_orthographic_surprisal_bits +
  z_human_pos_surprisal_bits +
  z_LSA_Context_Score +
  diag(
    1 +
      z_Word_Length +
      z_SUBTLEX_Lg10CD +
      z_human_orthographic_surprisal_bits +
      z_human_pos_surprisal_bits +
      z_LSA_Context_Score +
      z_Interpolated_AOI_Surprisal_Bits |
      Participant_ID
  ) +
  (1 | Text_ID) +
  (1 | Item_ID)

cat("=== REDUCED MODEL FORMULA ===\n")
print(formula_reduced)

cat("\n=== FITTING REDUCED MODEL ===\n")
flush.console()

reduced <- glmmTMB(
  formula = formula_reduced,
  data = analysis,
  family = binomial(link = "logit"),
  control = glmmTMBControl(
    optCtrl = list(
      iter.max = 10000,
      eval.max = 10000
    )
  )
)

# Save immediately after fitting.
saveRDS(
  reduced,
  file.path(
    OUT,
    "secondary_fixation_M2_random_slopes_without_LM_fixed.rds"
  )
)

cat("\n=== CONVERGENCE ===\n")
cat("Code:", reduced$fit$convergence, "\n")
cat("Positive-definite Hessian:", reduced$sdr$pdHess, "\n")

stopifnot(
  nobs(reduced) == nobs(full),
  reduced$fit$convergence == 0,
  full$fit$convergence == 0,
  isTRUE(reduced$sdr$pdHess),
  isTRUE(full$sdr$pdHess)
)

cat("\n=== MATCHED NESTED MODEL COMPARISON ===\n")
comparison <- anova(reduced, full)
print(comparison)

write.csv(
  as.data.frame(comparison),
  file.path(
    OUT,
    "secondary_fixation_random_slope_LM_increment.csv"
  )
)

cat("\n=== MODEL FIT STATISTICS ===\n")

print(data.frame(
  Model = c("Reduced", "Full"),
  AIC = c(AIC(reduced), AIC(full)),
  BIC = c(BIC(reduced), BIC(full)),
  LogLik = c(
    as.numeric(logLik(reduced)),
    as.numeric(logLik(full))
  )
))

cat("\n=== COMPARISON COMPLETED ===\n")
