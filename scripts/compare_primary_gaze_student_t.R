library(glmmTMB)

# Load the verified Gaussian model
D2_gaussian <- readRDS(
  "reports/results/primary_gaze_D2_lexical_dispersion.rds"
)

# Recover the exact analysis observations
model_data <- as.data.frame(model.frame(D2_gaussian))

stopifnot(nrow(model_data) == 107197)

cat("Observations:", nrow(model_data), "\n")

# Same random-effects structure for both models.
# The LM random slope remains in BOTH model 
# Full model: includes population-average LM surprisal.
formula_full <- Log_Gaze ~
  z_Word_Length +
  z_SUBTLEX_Lg10CD +
  z_human_orthographic_surprisal_bits +
  z_human_pos_surprisal_bits +
  z_LSA_Context_Score +
  z_Interpolated_AOI_Surprisal_Bits +
  (1 | Text_ID) +
  (1 | Item_ID) +
  diag(
    1 +
    z_Word_Length +
    z_SUBTLEX_Lg10CD +
    z_human_orthographic_surprisal_bits +
    z_human_pos_surprisal_bits +
    z_LSA_Context_Score +
    z_Interpolated_AOI_Surprisal_Bits |
    Participant_ID
  )

# Reduced model: removes only the population-average LM effect.
# The participant-specific LM slope is retained.
formula_reduced <- Log_Gaze ~
  z_Word_Length +
  z_SUBTLEX_Lg10CD +
  z_human_orthographic_surprisal_bits +
  z_human_pos_surprisal_bits +
  z_LSA_Context_Score +
  (1 | Text_ID) +
  (1 | Item_ID) +
  diag(
    1 +
    z_Word_Length +
    z_SUBTLEX_Lg10CD +
    z_human_orthographic_surprisal_bits +
    z_human_pos_surprisal_bits +
    z_LSA_Context_Score +
    z_Interpolated_AOI_Surprisal_Bits |
    Participant_ID
  )

# Keep the same scale predictors in both models.
scale_formula <- ~
  z_Word_Length +
  z_SUBTLEX_Lg10CD

# --------------------------------------------------
# 1. Fit the full Student-t model
# --------------------------------------------------

cat("\n=== FITTING STUDENT-T FULL MODEL ===\n")

T_full <- glmmTMB(
  formula = formula_full,
  dispformula = scale_formula,
  data = model_data,
  family = t_family(),
  REML = FALSE,
  control = glmmTMBControl(
    optCtrl = list(iter.max = 10000, eval.max = 10000)
  )
)

# Save immediately
saveRDS(
  T_full,
  "reports/results/primary_gaze_T_full_student_t.rds"
)

cat("\nFull Student-t model saved.\n")

# --------------------------------------------------
# 2. Fit the reduced Student-t model
# --------------------------------------------------

cat("\n=== FITTING STUDENT-T REDUCED MODEL ===\n")

T_reduced <- glmmTMB(
  formula = formula_reduced,
  dispformula = scale_formula,
  data = model_data,
  family = t_family(),
  REML = FALSE,
  control = glmmTMBControl(
    optCtrl = list(iter.max = 10000, eval.max = 10000)
  )
)

# Save immediately
saveRDS(
  T_reduced,
  "reports/results/primary_gaze_T_reduced_student_t.rds"
)

cat("\nReduced Student-t model saved.\n")

# --------------------------------------------------
# 3. Compare the matched models
# --------------------------------------------------

stopifnot(
  nobs(T_full) == 107197,
  nobs(T_reduced) == 107197
)

cat("\n=== FULL STUDENT-T MODEL ===\n")
print(summary(T_full))

cat("\n=== REDUCED STUDENT-T MODEL ===\n")
print(summary(T_reduced))

cat("\n=== LM SURPRISAL LIKELIHOOD-RATIO TEST ===\n")
print(anova(T_reduced, T_full))

cat("\n=== AIC COMPARISON ===\n")
print(AIC(T_reduced, T_full))

cat("\n=== BIC COMPARISON ===\n")
print(BIC(T_reduced, T_full))

# --------------------------------------------------
# 4. Inspect Student-t degrees of freedom
# --------------------------------------------------

cat("\n=== STUDENT-T FAMILY PARAMETERS ===\n")

cat("Full model:\n")
print(family_params(T_full))

cat("Reduced model:\n")
print(family_params(T_reduced))

# --------------------------------------------------
# 5. Inspect LM effect
# --------------------------------------------------

cat("\n=== LM SURPRISAL FIXED EFFECT ===\n")

coef_table <- summary(T_full)$coefficients$cond

lm_name <- "z_Interpolated_AOI_Surprisal_Bits"

estimate <- coef_table[lm_name, "Estimate"]
se <- coef_table[lm_name, "Std. Error"]

cat("Estimate:", estimate, "\n")
cat("Standard error:", se, "\n")
cat(
  "Approximate 95% interval:",
  estimate - 1.96 * se,
  "to",
  estimate + 1.96 * se,
  "\n"
)

cat(
  "Percentage association:",
  100 * (exp(estimate) - 1),
  "% per SD increase\n"
)

# --------------------------------------------------
# 6. Convergence checks
# --------------------------------------------------

for (name in c("T_reduced", "T_full")) {

  model <- get(name)

  cat("\n=== ", name, " CHECKS ===\n", sep = "")
  cat("Convergence code:", model$fit$convergence, "\n")
  cat("Positive-definite Hessian:", model$sdr$pdHess, "\n")
}

cat("\nStudent-t sensitivity analysis completed.\n")
