library(glmmTMB)

cat("Loading full D2 model...\n")

full <- readRDS(
  "reports/results/secondary_dwell_D2_lexical_dispersion.rds"
)

cat("Full model loaded.\n")

# Verify the model structure
print(formula(full))

# Extract the original model frame
analysis <- model.frame(full)

cat("Observations:", nrow(analysis), "\n")

# Reduced model:
# Remove only the population-level LM surprisal effect.
# Retain all participant-specific random slopes,
# including the LM surprisal slope.

reduced_formula <- formula(full, component = "cond")

reduced_formula <- update(
  reduced_formula,
  . ~ . - z_Interpolated_AOI_Surprisal_Bits
)

# Preserve the dispersion formula from D2
dispersion_formula <- formula(full, component = "disp")

cat("\nReduced conditional formula:\n")
print(reduced_formula)

cat("\nDispersion formula:\n")
print(dispersion_formula)

cat("\nFitting reduced model...\n")

reduced <- glmmTMB(
  formula = reduced_formula,
  dispformula = dispersion_formula,
  family = gaussian(),
  data = analysis,
  REML = FALSE
)

cat("\nConvergence:", reduced$fit$convergence, "\n")
cat("Positive-definite Hessian:",
    reduced$sdr$pdHess, "\n")

# Save reduced model
saveRDS(
  reduced,
  "reports/results/secondary_dwell_D2_reduced_without_LM_fixed.rds"
)

# Compare models
cat("\n=== FULL VS REDUCED MODEL ===\n")

comparison <- anova(reduced, full)
print(comparison)

cat("\n=== FULL MODEL LM EFFECT ===\n")

print(
  summary(full)$coefficients$cond[
    "z_Interpolated_AOI_Surprisal_Bits",
    ,
    drop = FALSE
  ]
)

cat("\n=== MODEL FIT STATISTICS ===\n")

print(
  data.frame(
    Model = c("Reduced", "Full"),
    N = c(nobs(reduced), nobs(full)),
    AIC = c(AIC(reduced), AIC(full)),
    BIC = c(BIC(reduced), BIC(full)),
    LogLik = c(
      as.numeric(logLik(reduced)),
      as.numeric(logLik(full))
    ),
    Convergence = c(
      reduced$fit$convergence,
      full$fit$convergence
    )
  )
)

cat("\nComparison completed.\n")
