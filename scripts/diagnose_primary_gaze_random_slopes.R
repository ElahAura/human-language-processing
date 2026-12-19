library(lme4)

M2 <- readRDS(
  "reports/results/primary_gaze_M2_lm_surprisal.rds"
)

# Reuse the exact observations and predictors from M2.
model_data <- model.frame(M2)

random_slope_formula <- update(
  formula(M2),
  . ~ . +
    (0 +
      z_Word_Length +
      z_SUBTLEX_Lg10CD +
      z_human_orthographic_surprisal_bits +
      z_human_pos_surprisal_bits +
      z_LSA_Context_Score +
      z_Interpolated_AOI_Surprisal_Bits
      || Participant_ID)
)

cat("\n=== FITTING PARTICIPANT RANDOM-SLOPE MODEL ===\n")

M2_RS <- lmer(
  random_slope_formula,
  data = model_data,
  REML = FALSE,
  control = lmerControl(
    optimizer = "bobyqa",
    optCtrl = list(maxfun = 300000)
  )
)

cat("\n=== MODEL SUMMARY ===\n")
print(summary(M2_RS))

cat("\n=== RANDOM EFFECTS ===\n")
print(VarCorr(M2_RS))

cat("\n=== MODEL CHECKS ===\n")
cat("Observations:", nobs(M2_RS), "\n")
cat("Convergence messages:\n")
print(M2_RS@optinfo$conv$lme4$messages)
cat("Singular fit:", isSingular(M2_RS), "\n")

cat("\n=== MODEL COMPARISON ===\n")
print(AIC(M2, M2_RS))
print(BIC(M2, M2_RS))

dir.create("reports/results", recursive = TRUE, showWarnings = FALSE)

saveRDS(
  M2_RS,
  "reports/results/primary_gaze_M2_random_slopes.rds"
)

capture.output(
  summary(M2_RS),
  file = "reports/results/primary_gaze_M2_random_slopes_summary.txt"
)

cat("\nRandom-slope diagnostic complete.\n")
