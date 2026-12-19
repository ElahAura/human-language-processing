suppressPackageStartupMessages(library(glmmTMB))

args <- commandArgs(trailingOnly = TRUE)

if (length(args) != 3L) {
  stop("Usage: Rscript script.R <fold> <full|reduced> <chunk>")
}

fold <- as.integer(args[[1]])
model_label <- args[[2]]
chunk_id <- as.integer(args[[3]])

if (is.na(fold) || !fold %in% 1:5) {
  stop("Invalid fold number.")
}

if (!model_label %in% c("full", "reduced")) {
  stop("Model must be full or reduced.")
}

if (is.na(chunk_id) || chunk_id < 1L) {
  stop("Invalid chunk number.")
}

OUT <- "reports/results/cv_student_t"
chunk_size <- 1000L

cat("Fold:", fold, "| Model:", model_label,
    "| Chunk:", chunk_id, "\n")
flush.console()

# 1. Load or reconstruct the standardised test data.

prepared_path <- file.path(
  OUT,
  paste0("fold_", fold, "_standardized_test_data.rds")
)

if (file.exists(prepared_path)) {

  cat("Loading cached test data.\n")
  test <- readRDS(prepared_path)

  if (!is.data.frame(test) ||
      length(attr(test, "cv_fold")) != 1L ||
      as.integer(attr(test, "cv_fold")) != fold) {
    stop("Cached test data failed validation.")
  }

} else {

  cat("Preparing test data from original model frame.\n")
  flush.console()

  T_full <- readRDS(
    "reports/results/primary_gaze_T_full_student_t.rds"
  )

  model_data <- as.data.frame(model.frame(T_full))

  stopifnot(nrow(model_data) == 107197)

  assignment_path <- file.path(
    OUT, "passage_fold_assignments.csv"
  )

  if (!file.exists(assignment_path)) {
    stop("Original passage fold assignments are missing.")
  }

  assignments <- read.csv(
    assignment_path,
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

  fold_map <- setNames(
    assignments$Fold,
    assignments$Text_ID
  )

  fold_id <- unname(
    fold_map[as.character(model_data$Text_ID)]
  )

  stopifnot(!anyNA(fold_id))

  train <- droplevels(
    model_data[fold_id != fold, , drop = FALSE]
  )

  test <- model_data[
    fold_id == fold, ,
    drop = FALSE
  ]

  # Preserve the original factor levels.

  for (column in c("Participant_ID", "Text_ID", "Item_ID")) {
    test[[column]] <- factor(
      as.character(test[[column]]),
      levels = levels(model_data[[column]])
    )
  }

  # Reproduce training-only standardisation exactly.

  predictors <- c(
    "z_Word_Length",
    "z_SUBTLEX_Lg10CD",
    "z_human_orthographic_surprisal_bits",
    "z_human_pos_surprisal_bits",
    "z_LSA_Context_Score",
    "z_Interpolated_AOI_Surprisal_Bits"
  )

  unique_train_items <- !duplicated(train$Item_ID)

  for (column in predictors) {

    centre <- mean(train[[column]][unique_train_items])
    spread <- sd(train[[column]][unique_train_items])

    if (!is.finite(spread) || spread == 0) {
      stop("Invalid training scale for ", column)
    }

    test[[column]] <- (test[[column]] - centre) / spread
  }

  attr(test, "cv_fold") <- fold

  temporary_path <- paste0(prepared_path, ".tmp")

  saveRDS(test, temporary_path)

  if (!file.rename(temporary_path, prepared_path)) {
    stop("Could not save prepared test data.")
  }

  cat("Prepared test data saved:", nrow(test), "rows.\n")
}

# 2. Identify the requested chunk.

n_chunks <- ceiling(nrow(test) / chunk_size)

if (chunk_id > n_chunks) {
  stop("Chunk number exceeds the number of test-data chunks.")
}

start <- (chunk_id - 1L) * chunk_size + 1L
end <- min(chunk_id * chunk_size, nrow(test))
indices <- seq.int(start, end)

chunk_dir <- file.path(
  OUT,
  paste0(
    "fold_", fold, "_",
    model_label, "_prediction_chunks"
  )
)

dir.create(
  chunk_dir,
  recursive = TRUE,
  showWarnings = FALSE
)

chunk_path <- file.path(
  chunk_dir,
  sprintf("chunk_%02d.rds", chunk_id)
)

# 3. Reuse an existing valid chunk.

if (file.exists(chunk_path)) {

  cached <- readRDS(chunk_path)

  if (length(cached) != length(indices) ||
      any(!is.finite(cached))) {
    stop("Existing chunk failed validation: ", chunk_path)
  }

  cat("Chunk already exists and passed validation.\n")
  quit(save = "no", status = 0L)
}

# 4. Load the saved fold-specific model.

model_path <- file.path(
  OUT,
  paste0("fold_", fold, "_", model_label, ".rds")
)

if (!file.exists(model_path)) {
  stop("Saved fold model not found: ", model_path)
}

cat("Loading saved model:", model_path, "\n")
flush.console()

model <- readRDS(model_path)

# 5. Predict only this chunk.

prediction_data <- test[
  indices, ,
  drop = FALSE
]

# Zero random effects for held-out passages and items.
# Retain participant-specific random effects.

prediction_data$Text_ID[] <- NA
prediction_data$Item_ID[] <- NA

cat("Predicting rows", start, "to", end, "\n")
flush.console()

prediction <- as.numeric(predict(
  model,
  newdata = prediction_data,
  type = "response",
  re.form = NULL,
  allow.new.levels = TRUE
))

if (length(prediction) != length(indices) ||
    any(!is.finite(prediction))) {
  stop("Invalid predictions in chunk ", chunk_id)
}

# Save through a temporary file.

temporary_chunk <- paste0(chunk_path, ".tmp")

saveRDS(prediction, temporary_chunk)

if (!file.rename(temporary_chunk, chunk_path)) {
  stop("Could not save prediction chunk.")
}

cat(
  "SUCCESS: saved", model_label,
  "chunk", chunk_id,
  "with", length(prediction), "predictions.\n"
)

flush.console()
