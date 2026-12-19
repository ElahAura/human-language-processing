library(glmmTMB)

# Load the full model
D2_full <- readRDS(
  "reports/results/primary_gaze_D2_lexical_dispersion.rds"
)

# Recover its exact analysis sample
model_data <- as.data.frame(model.frame(D2_full))

stopifnot(nrow(model_data) == 107197)

# Preserve all random slopes, including the LM surprisal slope.
# The reduced model tests whether the population-average LM effect
# is needed, while allowing participant-specific deviations around zero.


# Reduced model: no population-average LM surprisal coefficient.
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

cat("\n=== FITTING REDUCED MODEL ===\n")

D2_reduced <- glmmTMB(
  formula = formula_reduced,
  dispformula = ~
    z_Word_Length +
    z_SUBTLEX_Lg10CD,
  data = model_data,
  family = gaussian(),
  REML = FALSE
)

# The full model is the previously fitted D2.
cat("\n=== SAMPLE VALIDATION ===\n")
cat("Full model observations:", nobs(D2_full), "\n")
cat("Reduced model observations:", nobs(D2_reduced), "\n")

stopifnot(nobs(D2_full) == nobs(D2_reduced))

# Compare nested models.
cat("\n=== PRIMARY LM SURPRISAL TEST ===\n")
print(anova(D2_reduced, D2_full))

cat("\n=== AIC COMPARISON ===\n")
print(AIC(D2_reduced, D2_full))

cat("\n=== BIC COMPARISON ===\n")
print(BIC(D2_reduced, D2_full))

# Full-model LM effect and approximate Wald interval.
coef_table <- summary(D2_full)$coefficients$cond

lm_name <- "z_Interpolated_AOI_Surprisal_Bits"

estimate <- coef_table[lm_name, "Estimate"]
se <- coef_table[lm_name, "Std. Error"]

cat("\n=== FULL MODEL LM EFFECT ===\n")
cat("Estimate:", estimate, "\n")
cat("Standard error:", se, "\n")
cat("Approximate 95% CI:", estimate - 1.96 * se,
    "to", estimate + 1.96 * se, "\n")
cat("Approximate percentage association:",
    100 * (exp(estimate) - 1), "% per SD increase\n")

# Convergence checks.
for (name in c("D2_reduced", "D2_full")) {

  model <- get(name)

  cat("\n=== ", name, " CONVERGENCE ===\n", sep = "")
  cat("Convergence code:", model$fit$convergence, "\n")
  cat("Positive-definite Hessian:", model$sdr$pdHess, "\n")
}

# Save the reduced model and comparison table.
dir.create("reports/results", recursive = TRUE, showWarnings = FALSE)

saveRDS(
  D2_reduced,
  "reports/results/primary_gaze_D2_without_LM_fixed_effect.rds"
)

comparison <- anova(D2_reduced, D2_full)

write.csv(
  as.data.frame(comparison),
  "reports/results/primary_gaze_LM_increment_comparison.csv"
)

cat("\nMatched comparison completed.\n")
