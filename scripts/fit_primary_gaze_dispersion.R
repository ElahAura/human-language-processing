library(glmmTMB)
library(lme4)

# Load verified models
D0 <- readRDS(
  "reports/results/primary_gaze_glmmtmb_constant_dispersion.rds"
)

M2_RS <- readRDS(
  "reports/results/primary_gaze_M2_random_slopes.rds"
)

# Recover precisely the same observations
model_data <- as.data.frame(model.frame(M2_RS))

stopifnot(nrow(model_data) == 107197)

# Preserve the verified conditional formula
conditional_formula <- formula(D0)

cat("Observations:", nrow(model_data), "\n")

# D1: residual variance varies with word length
cat("\n=== FITTING D1 ===\n")

D1 <- glmmTMB(
  formula = conditional_formula,
  dispformula = ~ z_Word_Length,
  data = model_data,
  family = gaussian(),
  REML = FALSE
)

# D2: residual variance varies with word length and frequency
cat("\n=== FITTING D2 ===\n")

D2 <- glmmTMB(
  formula = conditional_formula,
  dispformula = ~
    z_Word_Length +
    z_SUBTLEX_Lg10CD,
  data = model_data,
  family = gaussian(),
  REML = FALSE
)
# Save models immediately after successful fitting.
saveRDS(
  D1,
  "reports/results/primary_gaze_D1_length_dispersion.rds"
)

saveRDS(
  D2,
  "reports/results/primary_gaze_D2_lexical_dispersion.rds"
)
# Compare all three models
cat("\n=== MODEL COMPARISON ===\n")
print(anova(D0, D1, D2))

cat("\n=== AIC ===\n")
print(AIC(D0, D1, D2))

cat("\n=== BIC ===\n")
print(BIC(D0, D1, D2))

# Inspect dispersion coefficients
cat("\n=== D1 DISPERSION COEFFICIENTS ===\n")
print(fixef(D1)$disp)

cat("\n=== D2 DISPERSION COEFFICIENTS ===\n")
print(fixef(D2)$disp)

# Inspect convergence
for (name in c("D1", "D2")) {
  model <- get(name)

  cat("\n=== ", name, " CHECKS ===\n", sep = "")
  cat("Convergence code:", model$fit$convergence, "\n")
  cat("Positive-definite Hessian:", model$sdr$pdHess, "\n")
}

# Pearson residual diagnostics
diagnose_dispersion <- function(model, name) {

  residuals_pearson <- as.numeric(
    residuals(model, type = "pearson")
  )

  fitted_values <- as.numeric(
    predict(model, type = "response")
  )

  cat("\n=== ", name, " RESIDUAL VALIDATION ===\n", sep = "")

  cat("Total residuals:", length(residuals_pearson), "\n")
  cat("Non-finite residuals:",
      sum(!is.finite(residuals_pearson)), "\n")

  cat("Non-finite fitted values:",
      sum(!is.finite(fitted_values)), "\n")

  keep <- (
    is.finite(residuals_pearson) &
    is.finite(fitted_values)
  )

  residuals_pearson <- residuals_pearson[keep]
  fitted_values <- fitted_values[keep]

  if (length(residuals_pearson) < 100) {
    stop("Too few valid residuals for diagnostics.")
  }

  breaks <- unique(
    as.numeric(
      quantile(
        fitted_values,
        seq(0, 1, 0.1),
        na.rm = TRUE
      )
    )
  )

  groups <- cut(
    fitted_values,
    breaks = breaks,
    include.lowest = TRUE
  )

  spread <- do.call(
    rbind,
    lapply(split(residuals_pearson, groups), function(x) {

      x <- x[is.finite(x)]

      data.frame(
        N = length(x),
        Median = median(x),
        SD = sd(x),
        AbsResidual90th = unname(
          quantile(abs(x), 0.90, na.rm = TRUE)
        )
      )
    })
  )

  cat("\n=== ", name, " PEARSON RESIDUAL SPREAD ===\n", sep = "")
  print(spread)

  write.csv(
    spread,
    paste0(
      "reports/results/primary_gaze_",
      name,
      "_pearson_residual_spread.csv"
    )
  )

  return(spread)
}
 
# Save models
saveRDS(
  D1,
  "reports/results/primary_gaze_D1_length_dispersion.rds"
)

saveRDS(
  D2,
  "reports/results/primary_gaze_D2_lexical_dispersion.rds"
)

capture.output(
  summary(D1),
  file = "reports/results/primary_gaze_D1_summary.txt"
)

capture.output(
  summary(D2),
  file = "reports/results/primary_gaze_D2_summary.txt"
)

cat("\nDispersion investigation completed.\n")
