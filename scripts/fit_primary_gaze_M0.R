
library(lme4)

# --------------------------------------------------
# 1. Load the research dataset
# --------------------------------------------------

input_file <- "data/processed/gaze_duration_candidates_with_lm_surprisal_frequency.csv"

df <- read.csv(
  input_file,
  stringsAsFactors = FALSE,
  check.names = FALSE
)

to_num <- function(x) {
  suppressWarnings(as.numeric(as.character(x)))
}

# --------------------------------------------------
# 2. Reconstruct the primary analysis sample
# --------------------------------------------------

multi <- tolower(trimws(as.character(df$Is_Multiword_AOI)))

single_token <- !is.na(multi) & multi %in% c(
  "0", "0.0", "false", "no", "n"
)

outcome <- to_num(df$IA_FIRST_RUN_DWELL_TIME)
word_length <- to_num(df$Word_Length)
frequency <- to_num(df$SUBTLEX_Lg10CD)

lm_surprisal <- to_num(df$Interpolated_AOI_Surprisal_Bits)
target_oov <- to_num(df$OOV_Token_Count)
context_oov <- to_num(df$Context_OOV_Token_Count)

clean_lm <- (
  !is.na(lm_surprisal) &
  target_oov == 0 &
  context_oov == 0
)

core_predictors <- c(
  "human_orthographic_surprisal_bits",
  "human_pos_surprisal_bits",
  "LSA_Context_Score"
)

for (column in core_predictors) {
  df[[column]] <- to_num(df[[column]])
}

core_complete <- complete.cases(df[, core_predictors])

valid <- (
  !is.na(df$Participant_ID) &
  !is.na(df$Text_ID) &
  !is.na(df$IA_ID) &
  !is.na(outcome) &
  !is.na(word_length) &
  !is.na(frequency) &
  single_token &
  clean_lm &
  core_complete
)

analysis <- df[valid, ]

analysis$First_Pass_Gaze <- outcome[valid]
analysis$Word_Length <- word_length[valid]
analysis$SUBTLEX_Lg10CD <- frequency[valid]

cat("\n=== SAMPLE VALIDATION ===\n")
cat("Observations:", nrow(analysis), "\n")

# --------------------------------------------------
# 3. Define grouping variables
# --------------------------------------------------

analysis$Participant_ID <- factor(analysis$Participant_ID)
analysis$Text_ID <- factor(analysis$Text_ID)
analysis$IA_ID <- factor(analysis$IA_ID)

# An AOI identifier must be unique across passages.
analysis$Item_ID <- interaction(
  analysis$Text_ID,
  analysis$IA_ID,
  drop = TRUE
)

cat("Participants:", nlevels(analysis$Participant_ID), "\n")
cat("Passages:", nlevels(analysis$Text_ID), "\n")
cat("Unique AOIs:", nlevels(analysis$Item_ID), "\n")

# --------------------------------------------------
# 4. Check that predictors are constant within AOIs
# --------------------------------------------------

scale_columns <- c(
  "Word_Length",
  "SUBTLEX_Lg10CD",
  core_predictors,
  "Interpolated_AOI_Surprisal_Bits"
)

for (column in scale_columns) {

  values <- if (column %in% names(analysis)) {
    to_num(analysis[[column]])
  } else {
    to_num(df[[column]][valid])
  }

  unique_counts <- tapply(
    values,
    analysis$Item_ID,
    function(x) length(unique(x))
  )

  if (any(unique_counts > 1)) {
    stop(
      paste("Predictor varies within AOI:", column)
    )
  }
}

# --------------------------------------------------
# 5. Standardise predictors using unique AOIs
# --------------------------------------------------

# Each word contributes once to the scaling parameters,
# rather than being weighted by its number of observations.

unique_items <- !duplicated(analysis$Item_ID)

scale_parameters <- list()

for (column in scale_columns) {

  values <- to_num(analysis[[column]])
  item_values <- values[unique_items]

  centre <- mean(item_values)
  spread <- sd(item_values)

  if (!is.finite(spread) || spread == 0) {
    stop(paste("Cannot standardise:", column))
  }

  new_column <- paste0("z_", column)

  analysis[[new_column]] <- (
    values - centre
  ) / spread

  scale_parameters[[column]] <- list(
    mean = centre,
    sd = spread
  )
}

# Log-transform the duration outcome.
if (any(analysis$First_Pass_Gaze <= 0)) {
  stop("Non-positive gaze duration found.")
}

analysis$Log_Gaze <- log(analysis$First_Pass_Gaze)

# --------------------------------------------------
# 6. Fit M0: baseline mixed-effects model
# --------------------------------------------------

cat("\n=== FITTING M0 ===\n")

control_settings <- lmerControl(
  optimizer = "bobyqa",
  optCtrl = list(maxfun = 200000)
)

M0 <- lmer(
  Log_Gaze ~
    z_Word_Length +
    z_SUBTLEX_Lg10CD +
    (1 | Participant_ID) +
    (1 | Text_ID) +
    (1 | Item_ID),
  data = analysis,
  REML = FALSE,
  control = control_settings
)

# --------------------------------------------------
# 7. Inspect the model
# --------------------------------------------------

cat("\n=== MODEL SUMMARY ===\n")
print(summary(M0))

cat("\n=== RANDOM EFFECTS ===\n")
print(VarCorr(M0))

cat("\n=== MODEL CHECKS ===\n")
cat("Observations:", nobs(M0), "\n")
cat("Converged:", is.null(M0@optinfo$conv$lme4$messages), "\n")
cat("Singular fit:", isSingular(M0), "\n")

cat("\n=== MODEL INFORMATION ===\n")
cat("AIC:", AIC(M0), "\n")
cat("BIC:", BIC(M0), "\n")
cat("Log likelihood:", as.numeric(logLik(M0)), "\n")

# --------------------------------------------------
# 8. Save model and diagnostics
# --------------------------------------------------

dir.create(
  "reports/results",
  recursive = TRUE,
  showWarnings = FALSE
)

saveRDS(
  M0,
  "reports/results/primary_gaze_M0_baseline.rds"
)

saveRDS(
  scale_parameters,
  "reports/results/primary_gaze_scaling_parameters.rds"
)

capture.output(
  summary(M0),
  file = "reports/results/primary_gaze_M0_summary.txt"
)

# Residuals versus fitted values
png(
  "reports/results/primary_gaze_M0_residuals.png",
  width = 1200,
  height = 800
)

plot(
  fitted(M0),
  residuals(M0),
  xlab = "Fitted values",
  ylab = "Residuals",
  main = "M0: Residuals versus fitted values",
  pch = 16,
  cex = 0.35
)

abline(h = 0, lty = 2)
dev.off()

# Normal Q-Q plot
png(
  "reports/results/primary_gaze_M0_qqplot.png",
  width = 1200,
  height = 800
)

qqnorm(
  residuals(M0),
  main = "M0: Residual Q-Q plot",
  pch = 16,
  cex = 0.35
)

qqline(residuals(M0))
dev.off()

cat("\nBaseline model completed.\n")
