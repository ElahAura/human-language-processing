library(glmmTMB)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) {
  stop("Supply exactly one fold number: 1, 2, 3, 4, or 5.")
}

fold <- as.integer(args[1])
if (is.na(fold) || !fold %in% 1:5) {
  stop("Fold number must be between 1 and 5.")
}

OUT <- "reports/results/cv_student_t"
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)

cat("Starting independent fold:", fold, "\n")
flush.console()

# 1. Load original model specifications and analysis data

T_full <- readRDS(
  "reports/results/primary_gaze_T_full_student_t.rds"
)

T_reduced <- readRDS(
  "reports/results/primary_gaze_T_reduced_student_t.rds"
)

model_data <- as.data.frame(model.frame(T_full))
stopifnot(nrow(model_data) == 107197)

formula_full <- formula(T_full)
formula_reduced <- formula(T_reduced)

dispersion_formula <- ~
  z_Word_Length + z_SUBTLEX_Lg10CD

predictors <- c(
  "z_Word_Length",
  "z_SUBTLEX_Lg10CD",
  "z_human_orthographic_surprisal_bits",
  "z_human_pos_surprisal_bits",
  "z_LSA_Context_Score",
  "z_Interpolated_AOI_Surprisal_Bits"
)

control_settings <- glmmTMBControl(
  optCtrl = list(
    iter.max = 10000,
    eval.max = 10000
  )
)

# 2. Read the EXISTING fold assignments.
# Never regenerate them during a resumed analysis.

assignment_path <- file.path(
  OUT, "passage_fold_assignments.csv"
)

if (!file.exists(assignment_path)) {
  stop("Existing passage fold assignments are missing.")
}

assignments <- read.csv(
  assignment_path,
  stringsAsFactors = FALSE
)

passages <- sort(unique(as.character(model_data$Text_ID)))

stopifnot(
  nrow(assignments) == 55,
  setequal(assignments$Text_ID, passages),
  all(assignments$Fold %in% 1:5)
)

fold_map <- setNames(
  assignments$Fold,
  assignments$Text_ID
)

fold_id <- unname(
  fold_map[as.character(model_data$Text_ID)]
)

stopifnot(!anyNA(fold_id))

# 3. Construct this fold's training and test sets

train <- droplevels(
  model_data[fold_id != fold, , drop = FALSE]
)

test <- model_data[
  fold_id == fold, ,
  drop = FALSE
]

cat("Training observations:", nrow(train), "\n")
cat("Testing observations:", nrow(test), "\n")
cat("Training passages:", length(unique(train$Text_ID)), "\n")
cat("Testing passages:", length(unique(test$Text_ID)), "\n")

known_participants <- unique(as.character(train$Participant_ID))
test_participants <- unique(as.character(test$Participant_ID))

cat(
  "Unseen test participants:",
  length(setdiff(test_participants, known_participants)),
  "\n"
)

# Preserve original factor levels for prediction.

for (column in c("Participant_ID", "Text_ID", "Item_ID")) {
  test[[column]] <- factor(
    as.character(test[[column]]),
    levels = levels(model_data[[column]])
  )
}

# 4. Standardise using training AOIs only.

unique_train_items <- !duplicated(train$Item_ID)
scaling_records <- list()

for (column in predictors) {

  centre <- mean(train[[column]][unique_train_items])
  spread <- sd(train[[column]][unique_train_items])

  if (!is.finite(spread) || spread == 0) {
    stop(paste("Invalid training scale for", column))
  }

  train[[column]] <- (train[[column]] - centre) / spread
  test[[column]] <- (test[[column]] - centre) / spread

  scaling_records[[column]] <- data.frame(
    Fold = fold,
    Predictor = column,
    Training_Mean = centre,
    Training_SD = spread
  )
}

# 5. Fit or load the full model.

full_path <- file.path(OUT, paste0("fold_", fold, "_full.rds"))

if (file.exists(full_path)) {
  cat("Loading saved full model.\n")
  model_full <- readRDS(full_path)
} else {
  cat("Fitting full Student-t model.\n")
  flush.console()

  model_full <- glmmTMB(
    formula = formula_full,
    dispformula = dispersion_formula,
    data = train,
    family = t_family(),
    REML = FALSE,
    control = control_settings
  )

  saveRDS(model_full, full_path)
  cat("Full model checkpoint saved.\n")
  flush.console()
}

# 6. Fit or load the reduced model.

reduced_path <- file.path(
  OUT, paste0("fold_", fold, "_reduced.rds")
)

if (file.exists(reduced_path)) {
  cat("Loading saved reduced model.\n")
  model_reduced <- readRDS(reduced_path)
} else {
  cat("Fitting reduced Student-t model.\n")
  flush.console()

  model_reduced <- glmmTMB(
    formula = formula_reduced,
    dispformula = dispersion_formula,
    data = train,
    family = t_family(),
    REML = FALSE,
    control = control_settings
  )

  saveRDS(model_reduced, reduced_path)
  cat("Reduced model checkpoint saved.\n")
  flush.console()
}

# 7. Check convergence.

cat("Full convergence:", model_full$fit$convergence, "\n")
cat("Full Hessian:", model_full$sdr$pdHess, "\n")
cat("Reduced convergence:", model_reduced$fit$convergence, "\n")
cat("Reduced Hessian:", model_reduced$sdr$pdHess, "\n")
# 8. Predict unseen passages in resumable chunks.

predict_in_chunks <- function(model, newdata, model_label,
                              chunk_size = 1000) {

  n <- nrow(newdata)
  n_chunks <- ceiling(n / chunk_size)

  chunk_dir <- file.path(
    OUT,
    paste0("fold_", fold, "_", model_label, "_prediction_chunks")
  )

  dir.create(chunk_dir, recursive = TRUE, showWarnings = FALSE)

  predictions <- vector("list", n_chunks)

  for (i in seq_len(n_chunks)) {

    start <- (i - 1L) * chunk_size + 1L
    end <- min(i * chunk_size, n)
    indices <- seq.int(start, end)

    chunk_path <- file.path(
      chunk_dir,
      sprintf("chunk_%02d.rds", i)
    )

    if (file.exists(chunk_path)) {

      cat(model_label, "chunk", i, "already saved; loading.\n")
      predictions[[i]] <- readRDS(chunk_path)

    } else {

      cat(
        "Predicting", model_label,
        "chunk", i, "of", n_chunks,
        "(rows", start, "to", end, ")\n"
      )
      flush.console()

      prediction_data <- newdata[indices, , drop = FALSE]

# Zero random effects for unseen passages and items.
prediction_data$Text_ID[] <- NA
prediction_data$Item_ID[] <- NA

# Retain participant-specific random effects.
chunk_prediction <- as.numeric(predict(
  model,
  newdata = prediction_data,
  type = "response",
  re.form = NULL,
  allow.new.levels = TRUE
))
      if (length(chunk_prediction) != length(indices) ||
          any(!is.finite(chunk_prediction))) {
        stop("Invalid predictions in ", model_label, " chunk ", i)
      }

      saveRDS(chunk_prediction, chunk_path)
      predictions[[i]] <- chunk_prediction

      cat(model_label, "chunk", i, "saved.\n")
      flush.console()
    }
  }

  unlist(predictions, use.names = FALSE)
}

full_prediction_path <- file.path(
  OUT, paste0("fold_", fold, "_pred_full.rds")
)

reduced_prediction_path <- file.path(
  OUT, paste0("fold_", fold, "_pred_reduced.rds")
)

if (file.exists(full_prediction_path)) {
  pred_full <- readRDS(full_prediction_path)
} else {
  cat("Starting chunked full-model prediction.\n")
  pred_full <- predict_in_chunks(model_full, test, "full")
  saveRDS(pred_full, full_prediction_path)
}

if (file.exists(reduced_prediction_path)) {
  pred_reduced <- readRDS(reduced_prediction_path)
} else {
  cat("Starting chunked reduced-model prediction.\n")
  pred_reduced <- predict_in_chunks(model_reduced, test, "reduced")
  saveRDS(pred_reduced, reduced_prediction_path)
}

stopifnot(
  length(pred_full) == nrow(test),
  length(pred_reduced) == nrow(test),
  all(is.finite(pred_full)),
  all(is.finite(pred_reduced))
)

cat("Both prediction sets completed successfully.\n")
flush.console()
# 8.5. Calculate metrics and assemble predictions.

actual <- test$Log_Gaze

calculate_metrics <- function(actual, predicted) {
  errors <- actual - predicted

  c(
    RMSE = sqrt(mean(errors^2)),
    MAE = mean(abs(errors))
  )
}

metrics_full <- calculate_metrics(actual, pred_full)
metrics_reduced <- calculate_metrics(actual, pred_reduced)

fold_metrics <- data.frame(
  Fold = fold,
  Test_Passages = length(unique(test$Text_ID)),
  Test_Observations = nrow(test),
  Full_RMSE = unname(metrics_full["RMSE"]),
  Reduced_RMSE = unname(metrics_reduced["RMSE"]),
  RMSE_Difference = unname(
    metrics_full["RMSE"] - metrics_reduced["RMSE"]
  ),
  Full_MAE = unname(metrics_full["MAE"]),
  Reduced_MAE = unname(metrics_reduced["MAE"]),
  MAE_Difference = unname(
    metrics_full["MAE"] - metrics_reduced["MAE"]
  )
)

predictions <- data.frame(
  Fold = fold,
  Text_ID = as.character(test$Text_ID),
  Participant_ID = as.character(test$Participant_ID),
  Item_ID = as.character(test$Item_ID),
  Actual_Log_Gaze = actual,
  Full_Prediction = pred_full,
  Reduced_Prediction = pred_reduced,
  Full_Residual = actual - pred_full,
  Reduced_Residual = actual - pred_reduced
)

stopifnot(
  nrow(predictions) == nrow(test),
  is.finite(fold_metrics$Full_RMSE),
  is.finite(fold_metrics$Reduced_RMSE)
)

# 9. Save this fold's results.

write.csv(
  predictions,
  file.path(OUT, paste0("fold_", fold, "_predictions.csv")),
  row.names = FALSE
)

metrics_path <- file.path(OUT, "fold_metrics_progress.csv")

if (file.exists(metrics_path)) {
  previous <- read.csv(metrics_path)
  previous <- previous[previous$Fold != fold, , drop = FALSE]
  updated <- rbind(previous, fold_metrics)
} else {
  updated <- fold_metrics
}

updated <- updated[order(updated$Fold), ]

write.csv(updated, metrics_path, row.names = FALSE)

scaling_path <- file.path(OUT, "fold_scaling_parameters.csv")

if (file.exists(scaling_path)) {
  previous_scaling <- read.csv(scaling_path)
  previous_scaling <- previous_scaling[
    previous_scaling$Fold != fold, , drop = FALSE
  ]
  updated_scaling <- rbind(
    previous_scaling,
    do.call(rbind, scaling_records)
  )
} else {
  updated_scaling <- do.call(rbind, scaling_records)
}

updated_scaling <- updated_scaling[
  order(updated_scaling$Fold, updated_scaling$Predictor),
]

write.csv(updated_scaling, scaling_path, row.names = FALSE)

cat("\nFold", fold, "results:\n")
print(fold_metrics)
cat("\nFold", fold, "completed successfully.\n")
flush.console()
