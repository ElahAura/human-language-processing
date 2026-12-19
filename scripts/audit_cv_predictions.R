library(glmmTMB)

OUT <- "reports/results/cv_student_t"

# 1. Reconstruct the original model-data frame.

T_full <- readRDS(
  "reports/results/primary_gaze_T_full_student_t.rds"
)

model_data <- as.data.frame(model.frame(T_full))

stopifnot(nrow(model_data) == 107197)

# 2. Load the original passage-fold assignments.

assignments <- read.csv(
  file.path(OUT, "passage_fold_assignments.csv"),
  stringsAsFactors = FALSE
)

assignments$Text_ID <- as.character(assignments$Text_ID)
assignments$Fold <- as.integer(assignments$Fold)

passages <- sort(unique(as.character(model_data$Text_ID)))

stopifnot(
  nrow(assignments) == 55,
  setequal(assignments$Text_ID, passages),
  all(assignments$Fold %in% 1:5)
)

fold_map <- setNames(assignments$Fold, assignments$Text_ID)

fold_id <- unname(
  fold_map[as.character(model_data$Text_ID)]
)

stopifnot(!anyNA(fold_id))

audited_frames <- list()

# 3. Audit each fold.

for (fold in 1:5) {

  cat("\nChecking fold", fold, "\n")

  test <- model_data[fold_id == fold, , drop = FALSE]

  path <- file.path(
    OUT,
    paste0("fold_", fold, "_predictions.csv")
  )

  # Read the header first.
  header <- names(read.csv(
    path,
    nrows = 0,
    stringsAsFactors = FALSE
  ))

  # IMPORTANT: preserve Item_ID as character.
  if ("Item_ID" %in% header) {
    saved <- read.csv(
      path,
      stringsAsFactors = FALSE,
      colClasses = c(Item_ID = "character")
    )
  } else {
    saved <- read.csv(
      path,
      stringsAsFactors = FALSE
    )
  }

  actual_column <- if ("Actual" %in% names(saved)) {
    "Actual"
  } else {
    "Actual_Log_Gaze"
  }

  # 4. Verify row alignment before reconstructing IDs.

  stopifnot(
    nrow(saved) == nrow(test),

    all(as.character(saved$Text_ID) ==
        as.character(test$Text_ID)),

    all(as.character(saved$Participant_ID) ==
        as.character(test$Participant_ID)),

    isTRUE(all.equal(
      as.numeric(saved[[actual_column]]),
      as.numeric(test$Log_Gaze),
      tolerance = 1e-12,
      check.attributes = FALSE
    ))
  )

  # 5. Verify existing Item_ID or reconstruct it.

  if ("Item_ID" %in% names(saved)) {

    stopifnot(
      all(as.character(saved$Item_ID) ==
          as.character(test$Item_ID))
    )

    cat("Existing Item_ID values verified.\n")

  } else {

    saved$Item_ID <- as.character(test$Item_ID)

    cat("Item_ID reconstructed and row alignment verified.\n")
  }

  audited_frames[[fold]] <- data.frame(
    Fold = fold,
    Text_ID = as.character(saved$Text_ID),
    Participant_ID = as.character(saved$Participant_ID),
    Item_ID = as.character(saved$Item_ID),
    Actual_Log_Gaze = as.numeric(saved[[actual_column]]),
    Full_Prediction = as.numeric(saved$Full_Prediction),
    Reduced_Prediction = as.numeric(saved$Reduced_Prediction)
  )

  cat("Fold", fold, "passed.\n")
}

# 6. Combine all five folds.

all_predictions <- do.call(rbind, audited_frames)

stopifnot(
  nrow(all_predictions) == 107197,
  !anyNA(all_predictions)
)

numeric_columns <- c(
  "Actual_Log_Gaze",
  "Full_Prediction",
  "Reduced_Prediction"
)

stopifnot(
  all(is.finite(as.matrix(all_predictions[numeric_columns])))
)

# 7. Check observation identifiers.

keys <- all_predictions[
  c("Text_ID", "Participant_ID", "Item_ID")
]

duplicate_count <- sum(duplicated(keys))

cat("\n=== IDENTIFIER AUDIT ===\n")
cat("Total observations:", nrow(all_predictions), "\n")
cat("Unique passages:", length(unique(all_predictions$Text_ID)), "\n")
cat("Unique participants:", length(unique(all_predictions$Participant_ID)), "\n")
cat("Unique participant-passage-AOI records:", nrow(unique(keys)), "\n")
cat("Duplicate observation identifiers:", duplicate_count, "\n")
cat("Missing Item_ID:", sum(is.na(all_predictions$Item_ID)), "\n")

stopifnot(
  duplicate_count == 0,
  !anyNA(all_predictions$Item_ID)
)

# 8. Save a separate combined file.

output_path <- file.path(
  OUT,
  "all_folds_predictions_with_item_id.csv"
)

write.csv(
  all_predictions,
  output_path,
  row.names = FALSE
)

cat("\nAUDIT PASSED.\n")
cat("Combined prediction file saved to:", output_path, "\n")
