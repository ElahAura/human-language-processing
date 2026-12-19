from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path("reports/results/cv_student_t")
INPUT = OUT / "all_folds_predictions_with_item_id.csv"

B = 20_000
SEED = 20261219

df = pd.read_csv(
    INPUT,
    dtype={
        "Text_ID": str,
        "Participant_ID": str,
        "Item_ID": str,
    },
)

assert len(df) == 107197
assert df["Fold"].nunique() == 5
assert df["Text_ID"].nunique() == 55

assert not df[
    ["Actual_Log_Gaze", "Full_Prediction",
     "Reduced_Prediction"]
].isna().any().any()

# Paired errors for both models.
actual = df["Actual_Log_Gaze"].to_numpy()
full = df["Full_Prediction"].to_numpy()
reduced = df["Reduced_Prediction"].to_numpy()

df["Full_SE"] = (actual - full) ** 2
df["Reduced_SE"] = (actual - reduced) ** 2
df["Full_AE"] = np.abs(actual - full)
df["Reduced_AE"] = np.abs(actual - reduced)

# Aggregate observations within each passage.
passages = (
    df.groupby(["Fold", "Text_ID"])
    .agg(
        N=("Actual_Log_Gaze", "size"),
        Full_SSE=("Full_SE", "sum"),
        Reduced_SSE=("Reduced_SE", "sum"),
        Full_SAE=("Full_AE", "sum"),
        Reduced_SAE=("Reduced_AE", "sum"),
    )
    .reset_index()
)

# Verify the original fold structure.
assert len(passages) == 55
assert passages.groupby("Fold").size().eq(11).all()

print("Passage counts by fold:")
print(passages.groupby("Fold").size())

columns = [
    "N",
    "Full_SSE",
    "Reduced_SSE",
    "Full_SAE",
    "Reduced_SAE",
]

# Observed pooled performance.
observed = passages[columns].sum()

full_rmse = np.sqrt(observed["Full_SSE"] / observed["N"])
reduced_rmse = np.sqrt(observed["Reduced_SSE"] / observed["N"])

full_mae = observed["Full_SAE"] / observed["N"]
reduced_mae = observed["Reduced_SAE"] / observed["N"]

observed_rmse_diff = full_rmse - reduced_rmse
observed_mae_diff = full_mae - reduced_mae

# Stratified paired passage bootstrap.
# Each fold contributes 11 resampled passages per replicate.
rng = np.random.default_rng(SEED)

fold_arrays = {
    fold: group[columns].to_numpy(dtype=float)
    for fold, group in passages.groupby("Fold")
}

boot_totals = np.zeros((B, len(columns)))

for fold in sorted(fold_arrays):

    values = fold_arrays[fold]
    n_passages = len(values)

    indices = rng.integers(
        0,
        n_passages,
        size=(B, n_passages),
    )

    boot_totals += values[indices].sum(axis=1)

boot_n = boot_totals[:, 0]

boot_full_rmse = np.sqrt(boot_totals[:, 1] / boot_n)
boot_reduced_rmse = np.sqrt(boot_totals[:, 2] / boot_n)

boot_full_mae = boot_totals[:, 3] / boot_n
boot_reduced_mae = boot_totals[:, 4] / boot_n

delta_rmse = boot_full_rmse - boot_reduced_rmse
delta_mae = boot_full_mae - boot_reduced_mae


def report(name, samples, observed_difference):

    lower, upper = np.quantile(
        samples,
        [0.025, 0.975],
    )

    print(f"\n=== {name} ===")
    print(f"Observed difference: {observed_difference:.8f}")
    print(f"Bootstrap 95% interval: [{lower:.8f}, {upper:.8f}]")
    print(
        "Bootstrap replicates favouring full model:",
        f"{np.mean(samples < 0) * 100:.2f}%"
    )

    return lower, upper


rmse_ci = report(
    "STRATIFIED RMSE DIFFERENCE",
    delta_rmse,
    observed_rmse_diff,
)

mae_ci = report(
    "STRATIFIED MAE DIFFERENCE",
    delta_mae,
    observed_mae_diff,
)

summary = pd.DataFrame([
    {
        "Metric": "RMSE",
        "Full": full_rmse,
        "Reduced": reduced_rmse,
        "Difference": observed_rmse_diff,
        "CI_Lower": rmse_ci[0],
        "CI_Upper": rmse_ci[1],
    },
    {
        "Metric": "MAE",
        "Full": full_mae,
        "Reduced": reduced_mae,
        "Difference": observed_mae_diff,
        "CI_Lower": mae_ci[0],
        "CI_Upper": mae_ci[1],
    },
])

output = OUT / "stratified_passage_bootstrap_summary.csv"
summary.to_csv(output, index=False)

print("\nSaved:", output)
print("\nStratified bootstrap completed.")
