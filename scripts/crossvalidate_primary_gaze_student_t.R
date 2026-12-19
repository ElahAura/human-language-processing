library(glmmTMB)

set.seed(20261217)

OUT <- "reports/results/cv_student_t"
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)

# --------------------------------------------------
# 1. Load saved Student-t models and analysis data
# --------------------------------------------------

T_full <- readRDS(
  "reports/results/primary_gaze_T_full_student_t.rds"
)

T_reduced <- readRDS(
  "reports/results/primary_gaze_T_reduced_student_t.rds"
)

model_data <- as.data.frame(model.frame(T_full))

stopifnot(nrow(model_data) == 107197)

# --------------------------------------------------
# 2. Construct five passage-level folds
# --------------------------------------------------

passages <- sort(unique(as.character(model_data$Text_ID)))

stopifnot(length(passages) == 55)

fold_assignment <- sample(
  rep(1:5, length.out = length(passages))
)

fold_map <- setNames(fold_assignment, passages)

fold_id <- unname(
  fold_map[as.character(model_data$Text_ID)]
)

write.csv(
  data.frame(
    Text_ID = passages,
    Fold = as.integer(fold_assignment)
  ),
  file.path(OUT, "passage_fold_assignments.csv"),
  row.names = FALSE
)

cat("Passages:", length(passages), "\n")
cat("Observations:", nrow(model_data), "\n")

# --------------------------------------------------
# 3. Define the model formulas
# --------------------------------------------------

formula_full <- formula(T_full)
formula_reduced <- formula(T_reduced)

dispersion_formula <- ~
  z_Word_Length +
  z_SUBTLEX_Lg10CD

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

# --------------------------------------------------
# 4. Metric function
# --------------------------------------------------

calculate_metrics <- function(actual, predicted) {

  errors <- actual - predicted

  c(
    RMSE = sqrt(mean(errors^2)),
    MAE = mean(abs(errors))
  )
}

# --------------------------------------------------
# 5. Fit and evaluate each fold
# --------------------------------------------------

all_predictions <- list()
fold_metrics <- list()
scaling_records <- list()

for (fold in 1:5) {

  cat("\n====================================\n")
  cat("FOLD", fold, "\n")
  cat("====================================\n")

  train <- droplevels(
    model_data[fold_id != fold, , drop = FALSE]
  )

  test <- model_data[
    fold_id == fold,
    ,
    drop = FALSE
  ]

  cat("Training observations:", nrow(train), "\n")
  cat("Testing observations:", nrow(test), "\n")
  cat("Training passages:",
      length(unique(train$Text_ID)), "\n")
  cat("Testing passages:",
      length(unique(test$Text_ID)), "\n")

  # Check participant overlap.
  known_participants <- unique(
    as.character(train$Participant_ID)
  )

  test_participants <- unique(
    as.character(test$Participant_ID)
  )

  unseen_participants <- setdiff(
    test_participants,
    known_participants
  )

  cat("Unseen test participants:",
      length(unseen_participants), "\n")

  # Preserve full levels in test data.
  for (column in c(
    "Participant_ID",
    "Text_ID",
    "Item_ID"
  )) {
    test[[column]] <- factor(
      as.character(test[[column]]),
      levels = levels(model_data[[column]])
    )
  }

  # ------------------------------------------------
  # 6. Re-standardise using training AOIs only.
  # This prevents predictor-scaling leakage.
  # ------------------------------------------------

  unique_train_items <- !duplicated(train$Item_ID)

  for (column in predictors) {

    centre <- mean(
      train[[column]][unique_train_items]
    )

    spread <- sd(
      train[[column]][unique_train_items]
    )

    if (!is.finite(spread) || spread == 0) {
      stop(paste("Invalid training scale for", column))
    }

    train[[column]] <- (
      train[[column]] - centre
    ) / spread

    test[[column]] <- (
      test[[column]] - centre
    ) / spread

    scaling_records[[paste0(fold, "_", column)]] <- data.frame(
      Fold = fold,
      Predictor = column,
      Training_Mean = centre,
      Training_SD = spread
    )
  }

  # ------------------------------------------------
  # 7. Full model
  # ------------------------------------------------

  full_path <- file.path(
    OUT,
    paste0("fold_", fold, "_full.rds")
  )

  if (file.exists(full_path)) {

    cat("Loading saved full model.\n")
    model_full <- readRDS(full_path)

  } else {

    cat("Fitting full Student-t model.\n")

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
  }

  # ------------------------------------------------
  # 8. Reduced model
  # ------------------------------------------------

  reduced_path <- file.path(
    OUT,
    paste0("fold_", fold, "_reduced.rds")
  )

  if (file.exists(reduced_path)) {

    cat("Loading saved reduced model.\n")
    model_reduced <- readRDS(reduced_path)

  } else {

    cat("Fitting reduced Student-t model.\n")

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
  }

  # ------------------------------------------------
  # 9. Check model convergence
  # ------------------------------------------------

  cat("\nFull convergence:",
      model_full$fit$convergence, "\n")

  cat("Full Hessian:",
      model_full$sdr$pdHess, "\n")

  cat("Reduced convergence:",
      model_reduced$fit$convergence, "\n")

  cat("Reduced Hessian:",
      model_reduced$sdr$pdHess, "\n")

  # ------------------------------------------------
  # 10. Predict unseen passages.
  # Known participant effects are retained.
  # New passage and AOI effects are set to zero.
  # ------------------------------------------------

  pred_full <- as.numeric(
    predict(
      model_full,
      newdata = test,
      type = "response",
      re.form = NULL,
      allow.new.levels = TRUE
    )
  )

  pred_reduced <- as.numeric(
    predict(
      model_reduced,
      newdata = test,
      type = "response",
      re.form = NULL,
      allow.new.levels = TRUE
    )
  )

  if (any(!is.finite(pred_full)) ||
      any(!is.finite(pred_reduced))) {
    stop(paste("Invalid predictions in fold", fold))
  }

  actual <- test$Log_Gaze

  metrics_full <- calculate_metrics(
    actual,
    pred_full
  )

  metrics_reduced <- calculate_metrics(
    actual,
    pred_reduced
  )

  fold_metrics[[fold]] <- data.frame(
    Fold = fold,
    Test_Passages = length(unique(test$Text_ID)),
    Test_Observations = nrow(test),
    Full_RMSE = metrics_full["RMSE"],
    Reduced_RMSE = metrics_reduced["RMSE"],
    RMSE_Difference = (
      metrics_full["RMSE"] - metrics_reduced["RMSE"]
    ),
    Full_MAE = metrics_full["MAE"],
    Reduced_MAE = metrics_reduced["MAE"],
    MAE_Difference = (
      metrics_full["MAE"] - metrics_reduced["MAE"]
    )
  )

  predictions <- data.frame(
    Fold = fold,
    Text_ID = as.character(test$Text_ID),
    Participant_ID = as.character(test$Participant_ID),
    Actual = actual,
    Full_Prediction = pred_full,
    Reduced_Prediction = pred_reduced
  )

  prediction_path <- file.path(
    OUT,
    paste0("fold_", fold, "_predictions.csv")
  )

  write.csv(
    predictions,
    prediction_path,
    row.names = FALSE
  )

  all_predictions[[fold]] <- predictions

  cat("\nFold", fold, "results:\n")
  print(fold_metrics[[fold]])

  # Save progress after each completed fold.
  write.csv(
    do.call(rbind, fold_metrics),
    file.path(OUT, "fold_metrics_progress.csv"),
    row.names = FALSE
  )

  cat("Fold", fold, "completed.\n")
}

# --------------------------------------------------
# 11. Aggregate out-of-fold predictions
# --------------------------------------------------

predictions_all <- do.call(
  rbind,
  all_predictions
)

metrics_all <- data.frame(
  Model = c("Full", "Reduced"),
  RMSE = c(
    calculate_metrics(
      predictions_all$Actual,
      predictions_all$Full_Prediction
    )["RMSE"],
    calculate_metrics(
      predictions_all$Actual,
      predictions_all$Reduced_Prediction
    )["RMSE"]
  ),
  MAE = c(
    calculate_metrics(
      predictions_all$Actual,
      predictions_all$Full_Prediction
    )["MAE"],
    calculate_metrics(
      predictions_all$Actual,
      predictions_all$Reduced_Prediction
    )["MAE"]
  )
)

write.csv(
  predictions_all,
  file.path(OUT, "all_out_of_fold_predictions.csv"),
  row.names = FALSE
)

write.csv(
  do.call(rbind, fold_metrics),
  file.path(OUT, "final_fold_metrics.csv"),
  row.names = FALSE
)

write.csv(
  do.call(rbind, scaling_records),
  file.path(OUT, "fold_scaling_parameters.csv"),
  row.names = FALSE
)

write.csv(
  metrics_all,
  file.path(OUT, "pooled_cross_validation_metrics.csv"),
  row.names = FALSE
)

cat("\n====================================\n")
cat("FINAL CROSS-VALIDATION RESULTS\n")
cat("====================================\n")

print(metrics_all)

cat("\nPositive RMSE/MAE differences favour the reduced model.\n")
cat("Negative differences favour the full model.\n")

cat("\nFive-fold passage-grouped cross-validation completed.\n")
