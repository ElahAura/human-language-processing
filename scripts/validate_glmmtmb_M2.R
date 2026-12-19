library(glmmTMB)
library(lme4)

# Load the existing random-slope model
M2_RS <- readRDS(
  "reports/results/primary_gaze_M2_random_slopes.rds"
)

# Reuse precisely the same observations
model_data <- as.data.frame(model.frame(M2_RS))

cat("Observations:", nrow(model_data), "\n")

stopifnot(nrow(model_data) == 107197)

# Seven independent participant-level random effects:
# one intercept and six slopes.
conditional_formula <- Log_Gaze ~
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

cat("\n=== FITTING CONSTANT-DISPERSION MODEL ===\n")

G0 <- glmmTMB(
  formula = conditional_formula,
  data = model_data,
  family = gaussian(),
  dispformula = ~1,
  REML = FALSE
)

cat("\n=== GLMMTMB MODEL SUMMARY ===\n")
print(summary(G0))

cat("\n=== ORIGINAL LME4 MODEL ===\n")
print(AIC(M2_RS))
print(logLik(M2_RS))

cat("\n=== GLMMTMB MODEL ===\n")
print(AIC(G0))
print(logLik(G0))

cat("\n=== FIXED EFFECTS COMPARISON ===\n")
print(fixef(G0)$cond)
print(fixef(M2_RS))

cat("\n=== RANDOM EFFECTS ===\n")
print(VarCorr(G0))

cat("\n=== MODEL CHECKS ===\n")
cat("Convergence code:", G0$fit$convergence, "\n")
cat("Positive-definite Hessian:", G0$sdr$pdHess, "\n")

dir.create(
  "reports/results",
  recursive = TRUE,
  showWarnings = FALSE
)

saveRDS(
  G0,
  "reports/results/primary_gaze_glmmtmb_constant_dispersion.rds"
)

capture.output(
  summary(G0),
  file = "reports/results/primary_gaze_glmmtmb_constant_dispersion.txt"
)

cat("\nVerification model saved.\n")
