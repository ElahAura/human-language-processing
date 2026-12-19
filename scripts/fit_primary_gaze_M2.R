library(lme4)

# 1. Load dataset
df <- read.csv(
  "data/processed/gaze_duration_candidates_with_lm_surprisal_frequency.csv",
  stringsAsFactors = FALSE,
  check.names = FALSE
)

to_num <- function(x) {
  suppressWarnings(as.numeric(as.character(x)))
}

# 2. Reconstruct the primary sample
multi <- tolower(trimws(as.character(df$Is_Multiword_AOI)))

single <- !is.na(multi) & multi %in% c(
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
  single &
  clean_lm &
  core_complete
)

analysis <- df[valid, , drop = FALSE]

analysis$First_Pass_Gaze <- outcome[valid]
analysis$Word_Length <- word_length[valid]
analysis$SUBTLEX_Lg10CD <- frequency[valid]
analysis$Interpolated_AOI_Surprisal_Bits <- lm_surprisal[valid]

# 3. Verify sample and grouping structure
stopifnot(nrow(analysis) == 107197)

analysis$Participant_ID <- factor(analysis$Participant_ID)
analysis$Text_ID <- factor(analysis$Text_ID)

analysis$Item_ID <- interaction(
  analysis$Text_ID,
  analysis$IA_ID,
  drop = TRUE
)

cat("\n=== SAMPLE VALIDATION ===\n")
cat("Observations:", nrow(analysis), "\n")
cat("Participants:", nlevels(analysis$Participant_ID), "\n")
cat("Passages:", nlevels(analysis$Text_ID), "\n")
cat("Unique AOIs:", nlevels(analysis$Item_ID), "\n")

# 4. Reuse exactly the M0 scaling parameters
scale_parameters <- readRDS(
  "reports/results/primary_gaze_scaling_parameters.rds"
)

scale_columns <- c(
  "Word_Length",
  "SUBTLEX_Lg10CD",
  core_predictors,
  "Interpolated_AOI_Surprisal_Bits"
)

for (column in scale_columns) {

  parameters <- scale_parameters[[column]]

  if (is.null(parameters)) {
    stop(paste("Missing scaling parameters:", column))
  }

  analysis[[paste0("z_", column)]] <- (
    to_num(analysis[[column]]) - parameters$mean
  ) / parameters$sd
}

analysis$Log_Gaze <- log(analysis$First_Pass_Gaze)

# 5. Load previously fitted models
M0 <- readRDS(
  "reports/results/primary_gaze_M0_baseline.rds"
)

M1 <- readRDS(
  "reports/results/primary_gaze_M1_human_predictability.rds"
)

stopifnot(
  nobs(M0) == nrow(analysis),
  nobs(M1) == nrow(analysis)
)

# 6. Fit M2
cat("\n=== FITTING M2 ===\n")

control_settings <- lmerControl(
  optimizer = "bobyqa",
  optCtrl = list(maxfun = 200000)
)

M2 <- lmer(
  Log_Gaze ~
    z_Word_Length +
    z_SUBTLEX_Lg10CD +
    z_human_orthographic_surprisal_bits +
    z_human_pos_surprisal_bits +
    z_LSA_Context_Score +
    z_Interpolated_AOI_Surprisal_Bits +
    (1 | Participant_ID) +
    (1 | Text_ID) +
    (1 | Item_ID),
  data = analysis,
  REML = FALSE,
  control = control_settings
)

cat("\n=== M2 SUMMARY ===\n")
print(summary(M2))

# 7. Nested model comparisons
cat("\n=== MODEL COMPARISONS ===\n")
print(anova(M0, M1, M2))

cat("\n=== AIC ===\n")
print(AIC(M0, M1, M2))

cat("\n=== BIC ===\n")
print(BIC(M0, M1, M2))

# 8. Model checks
cat("\n=== MODEL CHECKS ===\n")
cat("Observations:", nobs(M2), "\n")
cat("Convergence messages:\n")
print(M2@optinfo$conv$lme4$messages)
cat("Singular fit:", isSingular(M2), "\n")

# 9. Residual spread by fitted-value decile
r <- residuals(M2)
f <- fitted(M2)

groups <- cut(
  f,
  breaks = unique(quantile(f, seq(0, 1, 0.1))),
  include.lowest = TRUE
)

spread <- do.call(rbind, lapply(split(r, groups), function(x) {
  data.frame(
    N = length(x),
    Median = median(x),
    SD = sd(x),
    AbsResidual90th = unname(quantile(abs(x), 0.90))
  )
}))

cat("\n=== RESIDUAL SPREAD ===\n")
print(spread)

# 10. Save results
dir.create("reports/results", recursive = TRUE, showWarnings = FALSE)

saveRDS(
  M2,
  "reports/results/primary_gaze_M2_lm_surprisal.rds"
)

write.csv(
  spread,
  "reports/results/primary_gaze_M2_residual_spread.csv"
)

capture.output(
  summary(M2),
  file = "reports/results/primary_gaze_M2_summary.txt"
)

png(
  "reports/results/primary_gaze_M2_residuals.png",
  width = 1200,
  height = 800
)

plot(
  f, r,
  xlab = "Fitted values",
  ylab = "Residuals",
  main = "M2: Residuals versus fitted values",
  pch = 16,
  cex = 0.35
)

abline(h = 0, lty = 2)
dev.off()

png(
  "reports/results/primary_gaze_M2_qqplot.png",
  width = 1200,
  height = 800
)

qqnorm(r, main = "M2: Residual Q-Q plot", pch = 16, cex = 0.35)
qqline(r)
dev.off()

cat("\nM2 completed.\n")
