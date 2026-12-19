
#!/usr/bin/env Rscript

# Prepare matched model-ready samples for the two secondary outcomes.
# No statistical models are fitted and no source data are modified.

ROOT <- getwd()

DATA_DIR <- file.path(ROOT, "data", "processed")
OUTPUT_DIR <- file.path(DATA_DIR, "model_ready")
REPORT_DIR <- file.path(ROOT, "reports", "results")

dir.create(OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)
dir.create(REPORT_DIR, recursive = TRUE, showWarnings = FALSE)

# ------------------------------------------------------------
# 1. Shared predictor definitions
# ------------------------------------------------------------

core_predictors <- c(
  "human_orthographic_surprisal_bits",
  "human_pos_surprisal_bits",
  "LSA_Context_Score"
)

scale_columns <- c(
  "Word_Length",
  "SUBTLEX_Lg10CD",
  core_predictors,
  "Interpolated_AOI_Surprisal_Bits"
)

expected_samples <- c(
  FIXATION_PROBABILITY = 196980L,
  POSITIVE_TOTAL_DWELL = 128463L
)

files <- list(
  FIXATION_PROBABILITY = list(
    file = "fixation_probability_candidates_with_lm_surprisal_frequency.csv",
    outcome = "any_fixation"
  ),
  POSITIVE_TOTAL_DWELL = list(
    file = "positive_total_dwell_candidates_with_lm_surprisal_frequency.csv",
    outcome = "IA_DWELL_TIME"
  )
)

# ------------------------------------------------------------
# 2. Numeric conversion
# ------------------------------------------------------------

to_num <- function(x) {
  value <- suppressWarnings(as.numeric(as.character(x)))
  value[!is.finite(value)] <- NA_real_
  value
}

# ------------------------------------------------------------
# 3. Strict AOI classification
# ------------------------------------------------------------

parse_single_token <- function(x) {

  normalized <- tolower(trimws(as.character(x)))

  true_values <- c("true", "1", "1.0", "yes", "y")
  false_values <- c("false", "0", "0.0", "no", "n")

  missing <- is.na(x)

  recognised <- missing |
    normalized %in% c(true_values, false_values)

  if (!all(recognised)) {
    stop(
      "Unrecognised Is_Multiword_AOI values: ",
      paste(unique(normalized[!recognised]), collapse = ", ")
    )
  }

  # Missing classifications remain ineligible.
  !missing & normalized %in% false_values
}

# ------------------------------------------------------------
# 4. Load the primary analysis scaling parameters
# ------------------------------------------------------------

scale_parameters <- readRDS(
  file.path(
    REPORT_DIR,
    "primary_gaze_scaling_parameters.rds"
  )
)

for (column in scale_columns) {

  parameters <- scale_parameters[[column]]

  if (
    is.null(parameters) ||
    !is.finite(parameters$mean) ||
    !is.finite(parameters$sd) ||
    parameters$sd <= 0
  ) {
    stop("Invalid or missing primary scaling parameters: ", column)
  }
}

cat("\nPrimary gaze scaling parameters loaded.\n")

# ------------------------------------------------------------
# 5. Prepare each secondary outcome
# ------------------------------------------------------------

manifest <- list()

for (outcome_name in names(files)) {

  specification <- files[[outcome_name]]

  path <- file.path(DATA_DIR, specification$file)
  outcome_column <- specification$outcome

  cat("\n========================================\n")
  cat("Preparing:", outcome_name, "\n")
  cat("========================================\n")

  if (!file.exists(path)) {
    stop("Dataset not found: ", path)
  }

  df <- read.csv(
    path,
    stringsAsFactors = FALSE,
    check.names = FALSE
  )

  # Check required columns.
  required_columns <- c(
    "observation_id",
    "Participant_ID",
    "Text_ID",
    "IA_ID",
    "Is_Multiword_AOI",
    outcome_column,
    "Word_Length",
    "SUBTLEX_Lg10CD",
    "OOV_Token_Count",
    "Context_OOV_Token_Count",
    core_predictors,
    "Interpolated_AOI_Surprisal_Bits"
  )

  missing_columns <- setdiff(required_columns, names(df))

  if (length(missing_columns) > 0) {
    stop(
      "Missing columns in ", outcome_name, ": ",
      paste(missing_columns, collapse = ", ")
    )
  }

  if (anyDuplicated(df$observation_id)) {
    stop("Duplicate observation_id values in ", outcome_name)
  }

  input_rows <- nrow(df)

  # Convert numerical fields.
  outcome <- to_num(df[[outcome_column]])
  word_length <- to_num(df$Word_Length)
  frequency <- to_num(df$SUBTLEX_Lg10CD)

  lm_surprisal <- to_num(
    df$Interpolated_AOI_Surprisal_Bits
  )

  target_oov <- to_num(df$OOV_Token_Count)
  context_oov <- to_num(df$Context_OOV_Token_Count)

  for (column in core_predictors) {
    df[[column]] <- to_num(df[[column]])
  }

  # AOI classification.
  single_token_aoi <- parse_single_token(
    df$Is_Multiword_AOI
  )

  # Required identifiers.
  identifiers_ok <- (
    !is.na(df$Participant_ID) &
    !is.na(df$Text_ID) &
    !is.na(df$IA_ID)
  )

  # Valid outcome.
  outcome_ok <- !is.na(outcome)

  # Word-length and frequency controls.
  controls_ok <- (
    !is.na(word_length) &
    !is.na(frequency)
  )

  # Clean LM estimate: valid value and zero target/context OOV.
  clean_lm <- (
    !is.na(lm_surprisal) &
    !is.na(target_oov) &
    !is.na(context_oov) &
    target_oov == 0 &
    context_oov == 0
  )

  # All three core human-derived predictors must be available.
  core_complete <- complete.cases(
    df[, core_predictors, drop = FALSE]
  )

  # Reproduce the existing model-readiness sample definition.
  control_sample <- (
    identifiers_ok &
    outcome_ok &
    controls_ok &
    single_token_aoi
  )

  common_lm_sample <- control_sample & clean_lm

  final_sample <- common_lm_sample & core_complete

  # Outcome-specific validation.
  if (outcome_name == "FIXATION_PROBABILITY") {

    observed_values <- sort(unique(outcome[!is.na(outcome)]))

    if (!all(observed_values %in% c(0, 1))) {
      stop("Any-fixation outcome is not strictly binary.")
    }

  }

  if (outcome_name == "POSITIVE_TOTAL_DWELL") {

    if (any(outcome <= 0, na.rm = TRUE)) {
      stop("Positive dwell dataset contains zero or negative durations.")
    }
  }

  # Expected sample size from the previous readiness audit.
  final_n <- sum(final_sample)

  if (final_n != expected_samples[[outcome_name]]) {
    stop(
      "Sample-size mismatch for ", outcome_name,
      ": expected ", expected_samples[[outcome_name]],
      ", obtained ", final_n
    )
  }

  # ----------------------------------------------------------
  # 6. Construct model-ready dataset
  # ----------------------------------------------------------

  analysis <- df[final_sample, , drop = FALSE]

  analysis[[outcome_column]] <- outcome[final_sample]
  analysis$Word_Length <- word_length[final_sample]
  analysis$SUBTLEX_Lg10CD <- frequency[final_sample]
  analysis$Interpolated_AOI_Surprisal_Bits <-
    lm_surprisal[final_sample]

  # Match the primary gaze model's grouping convention.
  analysis$Participant_ID <- factor(
    analysis$Participant_ID
  )

  analysis$Text_ID <- factor(
    analysis$Text_ID
  )

  analysis$Item_ID <- interaction(
    analysis$Text_ID,
    analysis$IA_ID,
    drop = TRUE
  )

  # Apply exactly the primary gaze standardisation parameters.
  for (column in scale_columns) {

    parameters <- scale_parameters[[column]]

    analysis[[paste0("z_", column)]] <- (
      to_num(analysis[[column]]) - parameters$mean
    ) / parameters$sd
  }

  # Create an analysis-friendly outcome variable.
  if (outcome_name == "FIXATION_PROBABILITY") {

    analysis$Any_Fixation <- as.integer(
      analysis$any_fixation
    )

  } else {

    analysis$Log_Total_Dwell <- log(
      analysis$IA_DWELL_TIME
    )
  }

  # Final integrity checks.
  stopifnot(
    nrow(analysis) == expected_samples[[outcome_name]],
    !anyDuplicated(analysis$observation_id),
    !anyNA(analysis$Item_ID)
  )

  model_predictors <- c(
    "z_Word_Length",
    "z_SUBTLEX_Lg10CD",
    "z_human_orthographic_surprisal_bits",
    "z_human_pos_surprisal_bits",
    "z_LSA_Context_Score",
    "z_Interpolated_AOI_Surprisal_Bits"
  )

  stopifnot(
    all(complete.cases(
      analysis[, model_predictors, drop = FALSE]
    ))
  )

  # Save both R and CSV versions.
  output_stub <- if (
    outcome_name == "FIXATION_PROBABILITY"
  ) {
    "fixation_probability_core_clean_lm"
  } else {
    "positive_total_dwell_core_clean_lm"
  }

  rds_path <- file.path(
    OUTPUT_DIR,
    paste0(output_stub, ".rds")
  )

  csv_path <- file.path(
    OUTPUT_DIR,
    paste0(output_stub, ".csv")
  )

  saveRDS(analysis, rds_path)

  write.csv(
    analysis,
    csv_path,
    row.names = FALSE
  )

  # ----------------------------------------------------------
  # 7. Report sample and grouping structure
  # ----------------------------------------------------------

  cat("Input rows:", input_rows, "\n")
  cat("Eligible control sample:", sum(control_sample), "\n")
  cat("Clean LM sample:", sum(common_lm_sample), "\n")
  cat("Final matched core sample:", nrow(analysis), "\n")

  cat("Participants:", nlevels(analysis$Participant_ID), "\n")
  cat("Passages:", nlevels(analysis$Text_ID), "\n")
  cat("Unique AOIs:", nlevels(analysis$Item_ID), "\n")

  if (outcome_name == "FIXATION_PROBABILITY") {
    cat("\nAny-fixation distribution:\n")
    print(table(analysis$Any_Fixation))
  } else {
    cat("\nPositive total dwell (milliseconds):\n")
    print(summary(analysis$IA_DWELL_TIME))

    cat("\nLog total dwell:\n")
    print(summary(analysis$Log_Total_Dwell))
  }

  cat("\nSaved:", rds_path, "\n")
  cat("Saved:", csv_path, "\n")

  manifest[[outcome_name]] <- data.frame(
    Outcome = outcome_name,
    Input_Rows = input_rows,
    Control_Sample = sum(control_sample),
    Common_Clean_LM_Sample = sum(common_lm_sample),
    Final_Core_Sample = nrow(analysis),
    Participants = nlevels(analysis$Participant_ID),
    Passages = nlevels(analysis$Text_ID),
    Unique_AOIs = nlevels(analysis$Item_ID),
    Duplicate_Observation_IDs = sum(
      duplicated(analysis$observation_id)
    )
  )
}

# ------------------------------------------------------------
# 8. Save combined preparation manifest
# ------------------------------------------------------------

manifest_df <- do.call(rbind, manifest)

manifest_path <- file.path(
  REPORT_DIR,
  "secondary_outcome_preparation_manifest.csv"
)

write.csv(
  manifest_df,
  manifest_path,
  row.names = FALSE
)

cat("\n========================================\n")
cat("SECONDARY OUTCOME PREPARATION COMPLETED\n")
cat("========================================\n")

print(manifest_df, row.names = FALSE)

cat("\nManifest saved:", manifest_path, "\n")
cat("No statistical models were fitted.\n")

#!/usr/bin/env Rscript

# Prepare matched model-ready samples for the two secondary outcomes.
# No statistical models are fitted and no source data are modified.

ROOT <- getwd()

DATA_DIR <- file.path(ROOT, "data", "processed")
OUTPUT_DIR <- file.path(DATA_DIR, "model_ready")
REPORT_DIR <- file.path(ROOT, "reports", "results")

dir.create(OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)
dir.create(REPORT_DIR, recursive = TRUE, showWarnings = FALSE)

# ------------------------------------------------------------
# 1. Shared predictor definitions
# ------------------------------------------------------------

core_predictors <- c(
  "human_orthographic_surprisal_bits",
  "human_pos_surprisal_bits",
  "LSA_Context_Score"
)

scale_columns <- c(
  "Word_Length",
  "SUBTLEX_Lg10CD",
  core_predictors,
  "Interpolated_AOI_Surprisal_Bits"
)

expected_samples <- c(
  FIXATION_PROBABILITY = 196980L,
  POSITIVE_TOTAL_DWELL = 128463L
)

files <- list(
  FIXATION_PROBABILITY = list(
    file = "fixation_probability_candidates_with_lm_surprisal_frequency.csv",
    outcome = "any_fixation"
  ),
  POSITIVE_TOTAL_DWELL = list(
    file = "positive_total_dwell_candidates_with_lm_surprisal_frequency.csv",
    outcome = "IA_DWELL_TIME"
  )
)

# ------------------------------------------------------------
# 2. Numeric conversion
# ------------------------------------------------------------

to_num <- function(x) {
  value <- suppressWarnings(as.numeric(as.character(x)))
  value[!is.finite(value)] <- NA_real_
  value
}

# ------------------------------------------------------------
# 3. Strict AOI classification
# ------------------------------------------------------------

parse_single_token <- function(x) {

  normalized <- tolower(trimws(as.character(x)))

  true_values <- c("true", "1", "1.0", "yes", "y")
  false_values <- c("false", "0", "0.0", "no", "n")

  missing <- is.na(x)

  recognised <- missing |
    normalized %in% c(true_values, false_values)

  if (!all(recognised)) {
    stop(
      "Unrecognised Is_Multiword_AOI values: ",
      paste(unique(normalized[!recognised]), collapse = ", ")
    )
  }

  # Missing classifications remain ineligible.
  !missing & normalized %in% false_values
}

# ------------------------------------------------------------
# 4. Load the primary analysis scaling parameters
# ------------------------------------------------------------

scale_parameters <- readRDS(
  file.path(
    REPORT_DIR,
    "primary_gaze_scaling_parameters.rds"
  )
)

for (column in scale_columns) {

  parameters <- scale_parameters[[column]]

  if (
    is.null(parameters) ||
    !is.finite(parameters$mean) ||
    !is.finite(parameters$sd) ||
    parameters$sd <= 0
  ) {
    stop("Invalid or missing primary scaling parameters: ", column)
  }
}

cat("\nPrimary gaze scaling parameters loaded.\n")

# ------------------------------------------------------------
# 5. Prepare each secondary outcome
# ------------------------------------------------------------

manifest <- list()

for (outcome_name in names(files)) {

  specification <- files[[outcome_name]]

  path <- file.path(DATA_DIR, specification$file)
  outcome_column <- specification$outcome

  cat("\n========================================\n")
  cat("Preparing:", outcome_name, "\n")
  cat("========================================\n")

  if (!file.exists(path)) {
    stop("Dataset not found: ", path)
  }

  df <- read.csv(
    path,
    stringsAsFactors = FALSE,
    check.names = FALSE
  )

  # Check required columns.
  required_columns <- c(
    "observation_id",
    "Participant_ID",
    "Text_ID",
    "IA_ID",
    "Is_Multiword_AOI",
    outcome_column,
    "Word_Length",
    "SUBTLEX_Lg10CD",
    "OOV_Token_Count",
    "Context_OOV_Token_Count",
    core_predictors,
    "Interpolated_AOI_Surprisal_Bits"
  )

  missing_columns <- setdiff(required_columns, names(df))

  if (length(missing_columns) > 0) {
    stop(
      "Missing columns in ", outcome_name, ": ",
      paste(missing_columns, collapse = ", ")
    )
  }

  if (anyDuplicated(df$observation_id)) {
    stop("Duplicate observation_id values in ", outcome_name)
  }

  input_rows <- nrow(df)

  # Convert numerical fields.
  outcome <- to_num(df[[outcome_column]])
  word_length <- to_num(df$Word_Length)
  frequency <- to_num(df$SUBTLEX_Lg10CD)

  lm_surprisal <- to_num(
    df$Interpolated_AOI_Surprisal_Bits
  )

  target_oov <- to_num(df$OOV_Token_Count)
  context_oov <- to_num(df$Context_OOV_Token_Count)

  for (column in core_predictors) {
    df[[column]] <- to_num(df[[column]])
  }

  # AOI classification.
  single_token_aoi <- parse_single_token(
    df$Is_Multiword_AOI
  )

  # Required identifiers.
  identifiers_ok <- (
    !is.na(df$Participant_ID) &
    !is.na(df$Text_ID) &
    !is.na(df$IA_ID)
  )

  # Valid outcome.
  outcome_ok <- !is.na(outcome)

  # Word-length and frequency controls.
  controls_ok <- (
    !is.na(word_length) &
    !is.na(frequency)
  )

  # Clean LM estimate: valid value and zero target/context OOV.
  clean_lm <- (
    !is.na(lm_surprisal) &
    !is.na(target_oov) &
    !is.na(context_oov) &
    target_oov == 0 &
    context_oov == 0
  )

  # All three core human-derived predictors must be available.
  core_complete <- complete.cases(
    df[, core_predictors, drop = FALSE]
  )

  # Reproduce the existing model-readiness sample definition.
  control_sample <- (
    identifiers_ok &
    outcome_ok &
    controls_ok &
    single_token_aoi
  )

  common_lm_sample <- control_sample & clean_lm

  final_sample <- common_lm_sample & core_complete

  # Outcome-specific validation.
  if (outcome_name == "FIXATION_PROBABILITY") {

    observed_values <- sort(unique(outcome[!is.na(outcome)]))

    if (!all(observed_values %in% c(0, 1))) {
      stop("Any-fixation outcome is not strictly binary.")
    }

  }

  if (outcome_name == "POSITIVE_TOTAL_DWELL") {

    if (any(outcome <= 0, na.rm = TRUE)) {
      stop("Positive dwell dataset contains zero or negative durations.")
    }
  }

  # Expected sample size from the previous readiness audit.
  final_n <- sum(final_sample)

  if (final_n != expected_samples[[outcome_name]]) {
    stop(
      "Sample-size mismatch for ", outcome_name,
      ": expected ", expected_samples[[outcome_name]],
      ", obtained ", final_n
    )
  }

  # ----------------------------------------------------------
  # 6. Construct model-ready dataset
  # ----------------------------------------------------------

  analysis <- df[final_sample, , drop = FALSE]

  analysis[[outcome_column]] <- outcome[final_sample]
  analysis$Word_Length <- word_length[final_sample]
  analysis$SUBTLEX_Lg10CD <- frequency[final_sample]
  analysis$Interpolated_AOI_Surprisal_Bits <-
    lm_surprisal[final_sample]

  # Match the primary gaze model's grouping convention.
  analysis$Participant_ID <- factor(
    analysis$Participant_ID
  )

  analysis$Text_ID <- factor(
    analysis$Text_ID
  )

  analysis$Item_ID <- interaction(
    analysis$Text_ID,
    analysis$IA_ID,
    drop = TRUE
  )

  # Apply exactly the primary gaze standardisation parameters.
  for (column in scale_columns) {

    parameters <- scale_parameters[[column]]

    analysis[[paste0("z_", column)]] <- (
      to_num(analysis[[column]]) - parameters$mean
    ) / parameters$sd
  }

  # Create an analysis-friendly outcome variable.
  if (outcome_name == "FIXATION_PROBABILITY") {

    analysis$Any_Fixation <- as.integer(
      analysis$any_fixation
    )

  } else {

    analysis$Log_Total_Dwell <- log(
      analysis$IA_DWELL_TIME
    )
  }

  # Final integrity checks.
  stopifnot(
    nrow(analysis) == expected_samples[[outcome_name]],
    !anyDuplicated(analysis$observation_id),
    !anyNA(analysis$Item_ID)
  )

  model_predictors <- c(
    "z_Word_Length",
    "z_SUBTLEX_Lg10CD",
    "z_human_orthographic_surprisal_bits",
    "z_human_pos_surprisal_bits",
    "z_LSA_Context_Score",
    "z_Interpolated_AOI_Surprisal_Bits"
  )

  stopifnot(
    all(complete.cases(
      analysis[, model_predictors, drop = FALSE]
    ))
  )

  # Save both R and CSV versions.
  output_stub <- if (
    outcome_name == "FIXATION_PROBABILITY"
  ) {
    "fixation_probability_core_clean_lm"
  } else {
    "positive_total_dwell_core_clean_lm"
  }

  rds_path <- file.path(
    OUTPUT_DIR,
    paste0(output_stub, ".rds")
  )

  csv_path <- file.path(
    OUTPUT_DIR,
    paste0(output_stub, ".csv")
  )

  saveRDS(analysis, rds_path)

  write.csv(
    analysis,
    csv_path,
    row.names = FALSE
  )

  # ----------------------------------------------------------
  # 7. Report sample and grouping structure
  # ----------------------------------------------------------

  cat("Input rows:", input_rows, "\n")
  cat("Eligible control sample:", sum(control_sample), "\n")
  cat("Clean LM sample:", sum(common_lm_sample), "\n")
  cat("Final matched core sample:", nrow(analysis), "\n")

  cat("Participants:", nlevels(analysis$Participant_ID), "\n")
  cat("Passages:", nlevels(analysis$Text_ID), "\n")
  cat("Unique AOIs:", nlevels(analysis$Item_ID), "\n")

  if (outcome_name == "FIXATION_PROBABILITY") {
    cat("\nAny-fixation distribution:\n")
    print(table(analysis$Any_Fixation))
  } else {
    cat("\nPositive total dwell (milliseconds):\n")
    print(summary(analysis$IA_DWELL_TIME))

    cat("\nLog total dwell:\n")
    print(summary(analysis$Log_Total_Dwell))
  }

  cat("\nSaved:", rds_path, "\n")
  cat("Saved:", csv_path, "\n")

  manifest[[outcome_name]] <- data.frame(
    Outcome = outcome_name,
    Input_Rows = input_rows,
    Control_Sample = sum(control_sample),
    Common_Clean_LM_Sample = sum(common_lm_sample),
    Final_Core_Sample = nrow(analysis),
    Participants = nlevels(analysis$Participant_ID),
    Passages = nlevels(analysis$Text_ID),
    Unique_AOIs = nlevels(analysis$Item_ID),
    Duplicate_Observation_IDs = sum(
      duplicated(analysis$observation_id)
    )
  )
}

# ------------------------------------------------------------
# 8. Save combined preparation manifest
# ------------------------------------------------------------

manifest_df <- do.call(rbind, manifest)

manifest_path <- file.path(
  REPORT_DIR,
  "secondary_outcome_preparation_manifest.csv"
)

write.csv(
  manifest_df,
  manifest_path,
  row.names = FALSE
)

cat("\n========================================\n")
cat("SECONDARY OUTCOME PREPARATION COMPLETED\n")
cat("========================================\n")

print(manifest_df, row.names = FALSE)

cat("\nManifest saved:", manifest_path, "\n")
cat("No statistical models were fitted.\n")
