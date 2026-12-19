library(glmmTMB)

OUT <- "reports/results"

analysis <- readRDS(
  "data/processed/model_ready/fixation_probability_core_clean_lm.rds"
)

M2 <- readRDS(
  file.path(OUT, "secondary_fixation_M2_lm_surprisal.rds")
)

# Preserve the original fixed-effects structure.
fixed_formula <- formula(M2)[[3]]

# Participant-specific, uncorrelated random intercept and slopes.
random_slope_formula <- as.formula(
  paste(
    "Any_Fixation ~",
    paste(
      c(
        "z_Word_Length",
        "z_SUBTLEX_Lg10CD",
        "z_human_orthographic_surprisal_bits",
        "z_human_pos_surprisal_bits",
        "z_LSA_Context_Score",
        "z_Interpolated_AOI_Surprisal_Bits"
      ),
      collapse = " + "
    ),
    "+ diag(1 +",
    paste(
      c(
        "z_Word_Length",
        "z_SUBTLEX_Lg10CD",
        "z_human_orthographic_surprisal_bits",
        "z_human_pos_surprisal_bits",
        "z_LSA_Context_Score",
        "z_Interpolated_AOI_Surprisal_Bits"
      ),
      collapse = " + "
    ),
    "| Participant_ID)",
    "+ (1 | Text_ID) + (1 | Item_ID)"
  )
)

cat("=== FITTING PARTICIPANT RANDOM-SLOPE MODEL ===\n")
cat("Observations:", nrow(analysis), "\n")
flush.console()

M2_random_slopes <- glmmTMB(
  formula = random_slope_formula,
  data = analysis,
  family = binomial(link = "logit"),
  control = glmmTMBControl(
    optCtrl = list(
      iter.max = 10000,
      eval.max = 10000
    )
  )
)

saveRDS(
  M2_random_slopes,
  file.path(OUT, "secondary_fixation_M2_random_slopes.rds")
)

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
  OR = exp(beta),
  OR_CI_Lower = exp(beta - 1.96 * se),
  OR_CI_Upper = exp(beta + 1.96 * se),
  z = beta / se,
  p = 2 * pnorm(abs(beta / se), lower.tail = FALSE)
)

print(results)

cat("\nRandom-slope model analysis completed.\n")
