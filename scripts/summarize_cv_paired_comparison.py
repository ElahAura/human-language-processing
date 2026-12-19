from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("reports/results/cv_student_t")
INPUT = OUT / "all_folds_predictions_with_item_id.csv"

B = 20_000
SEED = 20261218

# 1. Load and validate the combined predictions.

df = pd.read_csv(
    INPUT,
    dtype={
        "Text_ID": str,
        "Participant_ID": str,
        "Item_ID": str,
    },
)

required = [
    "Fold",
    "Text_ID",
    "Participant_ID",
    "Item_ID",
    "Actual_Log_Gaze",
    "Full_Prediction",
    "Reduced_Prediction",
]

assert all(c in df.columns for c in required)
assert len(df) == 107197
assert df["Text_ID"].nunique() == 55

assert not df[required].isna().any().any()

# 2. Calculate paired prediction errors.

actual = df["Actual_Log_Gaze"].to_numpy()
full = df["Full_Prediction"].to_numpy()
reduced = df["Reduced_Prediction"].to_numpy()

full_error = actual - full
reduced_error = actual - reduced

df["Full_Squared_Error"] = full_error**2
df["Reduced_Squared_Error"] = reduced_error**2
df["Full_Absolute_Error"] = np.abs(full_error)
df["Reduced_Absolute_Error"] = np.abs(reduced_error)

# 3. Calculate overall observation-weighted performance.

def calculate_metrics(data):
    n = len(data)

    return {
        "RMSE": np.sqrt(
            data["Full_Squared_Error"].sum() / n
        ),
        "MAE": (
            data["Full_Absolute_Error"].sum() / n
        ),
    }

full_rmse = np.sqrt(np.mean(full_error**2))
reduced_rmse = np.sqrt(np.mean(reduced_error**2))

full_mae = np.mean(np.abs(full_error))
reduced_mae = np.mean(np.abs(reduced_error))

print("=== OVERALL POOLED PERFORMANCE ===")
print(f"Observations: {len(df):,}")
print(f"Full RMSE:    {full_rmse:.8f}")
print(f"Reduced RMSE: {reduced_rmse:.8f}")
print(f"RMSE difference: {full_rmse - reduced_rmse:.8f}")
print()
print(f"Full MAE:     {full_mae:.8f}")
print(f"Reduced MAE:  {reduced_mae:.8f}")
print(f"MAE difference: {full_mae - reduced_mae:.8f}")

# 4. Calculate passage-level error summaries.

passage = (
    df.groupby("Text_ID")
    .agg(
        N=("Actual_Log_Gaze", "size"),
        Full_SSE=("Full_Squared_Error", "sum"),
        Reduced_SSE=("Reduced_Squared_Error", "sum"),
        Full_SAE=("Full_Absolute_Error", "sum"),
        Reduced_SAE=("Reduced_Absolute_Error", "sum"),
    )
    .reset_index()
)

passage["Full_RMSE"] = np.sqrt(
    passage["Full_SSE"] / passage["N"]
)

passage["Reduced_RMSE"] = np.sqrt(
    passage["Reduced_SSE"] / passage["N"]
)

passage["Full_MAE"] = passage["Full_SAE"] / passage["N"]
passage["Reduced_MAE"] = passage["Reduced_SAE"] / passage["N"]

passage["RMSE_Difference"] = (
    passage["Full_RMSE"] - passage["Reduced_RMSE"]
)

passage["MAE_Difference"] = (
    passage["Full_MAE"] - passage["Reduced_MAE"]
)

passage_path = OUT / "passage_level_error_comparison.csv"
passage.to_csv(passage_path, index=False)

print("\n=== PASSAGE-LEVEL RESULTS ===")
print(
    "Passages favouring full model (RMSE):",
    int((passage["RMSE_Difference"] < 0).sum()),
    "/ 55",
)
print(
    "Passages favouring full model (MAE):",
    int((passage["MAE_Difference"] < 0).sum()),
    "/ 55",
)

# 5. Paired cluster bootstrap by passage.

# Each passage contributes its complete set of observations.
# Resample passages, not individual observations.

columns = [
    "N",
    "Full_SSE",
    "Reduced_SSE",
    "Full_SAE",
    "Reduced_SAE",
]

values = passage[columns].to_numpy(dtype=float)

rng = np.random.default_rng(SEED)

indices = rng.integers(
    low=0,
    high=len(values),
    size=(B, len(values)),
)

samples = values[indices].sum(axis=1)

n = samples[:, 0]

boot_full_rmse = np.sqrt(samples[:, 1] / n)
boot_reduced_rmse = np.sqrt(samples[:, 2] / n)

boot_full_mae = samples[:, 3] / n
boot_reduced_mae = samples[:, 4] / n

delta_rmse = boot_full_rmse - boot_reduced_rmse
delta_mae = boot_full_mae - boot_reduced_mae

def report_bootstrap(name, values, estimate):

    lower, upper = np.quantile(
        values,
        [0.025, 0.975],
    )

    print(f"\n{name}")
    print(f"Observed difference: {estimate:.8f}")
    print(f"Bootstrap 95% interval: [{lower:.8f}, {upper:.8f}]")
    print(
        "Bootstrap draws favouring full model:",
        f"{np.mean(values < 0) * 100:.2f}%",
    )

    return lower, upper

rmse_ci = report_bootstrap(
    "=== PASSAGE-BOOTSTRAP RMSE DIFFERENCE ===",
    delta_rmse,
    full_rmse - reduced_rmse,
)

mae_ci = report_bootstrap(
    "=== PASSAGE-BOOTSTRAP MAE DIFFERENCE ===",
    delta_mae,
    full_mae - reduced_mae,
)

# 6. Save a compact summary.

summary = pd.DataFrame([
    {
        "Metric": "RMSE",
        "Full": full_rmse,
        "Reduced": reduced_rmse,
        "Difference_Full_Minus_Reduced": full_rmse - reduced_rmse,
        "Bootstrap_CI_Lower": rmse_ci[0],
        "Bootstrap_CI_Upper": rmse_ci[1],
    },
    {
        "Metric": "MAE",
        "Full": full_mae,
        "Reduced": reduced_mae,
        "Difference_Full_Minus_Reduced": full_mae - reduced_mae,
        "Bootstrap_CI_Lower": mae_ci[0],
        "Bootstrap_CI_Upper": mae_ci[1],
    },
])

summary_path = OUT / "paired_passage_bootstrap_summary.csv"
summary.to_csv(summary_path, index=False)

print("\nSaved:")
print(passage_path)
print(summary_path)
print("\nAnalysis completed.")
