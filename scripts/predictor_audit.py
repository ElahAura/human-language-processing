#!/usr/bin/env python3
"""
Audit PROVO predictor availability, distributions, token-level consistency,
correlations, and candidate model sample sizes.

This script is READ-ONLY with respect to database/provo.db.
It writes CSV and TXT reports to reports/results/.

Run from the repository root:
    python scripts/predictor_audit.py
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd


NUMERIC_PREDICTORS = [
    "OrthographicMatch",
    "OrthoMatchModel",
    "POSMatch",
    "POSMatchModel",
    "InflectionMatch",
    "InflectionMatchModel",
    "LSA_Context_Score",
    "LSA_Response_Match_Score",
    "Word_Length",
]

CATEGORICAL_PREDICTORS = [
    "Word_POS",
    "Word_Content_Or_Function",
]

PROBABILITY_COLUMNS = [
    "OrthographicMatch",
    "OrthoMatchModel",
    "POSMatch",
    "POSMatchModel",
    "InflectionMatch",
    "InflectionMatchModel",
]

MODEL_SETS = {
    "lexical_core": [
        "OrthoMatchModel",
        "Word_Length",
    ],
    "lexical_plus_pos_category": [
        "OrthoMatchModel",
        "Word_Length",
        "Word_POS",
    ],
    "grammatical_pos": [
        "POSMatchModel",
        "Word_Length",
        "Word_POS",
    ],
    "grammatical_inflection": [
        "InflectionMatchModel",
        "Word_Length",
        "Word_POS",
    ],
    "semantic_context": [
        "LSA_Context_Score",
        "Word_Length",
        "Word_POS",
    ],
    "semantic_response_similarity": [
        "LSA_Response_Match_Score",
        "Word_Length",
        "Word_POS",
    ],
    "combined_without_inflection": [
        "OrthoMatchModel",
        "POSMatchModel",
        "LSA_Context_Score",
        "LSA_Response_Match_Score",
        "Word_Length",
        "Word_POS",
    ],
    "combined_with_inflection": [
        "OrthoMatchModel",
        "POSMatchModel",
        "InflectionMatchModel",
        "LSA_Context_Score",
        "LSA_Response_Match_Score",
        "Word_Length",
        "Word_POS",
    ],
}


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, encoding="utf-8")


def percentile_summary(series: pd.Series) -> dict[str, float | int]:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return {
            "n": 0, "mean": np.nan, "sd": np.nan, "min": np.nan,
            "p01": np.nan, "p05": np.nan, "median": np.nan,
            "p95": np.nan, "p99": np.nan, "max": np.nan,
            "zero_count": 0, "one_count": 0,
        }

    q = values.quantile([0.01, 0.05, 0.50, 0.95, 0.99])
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)) if values.size > 1 else np.nan,
        "min": float(values.min()),
        "p01": float(q.loc[0.01]),
        "p05": float(q.loc[0.05]),
        "median": float(q.loc[0.50]),
        "p95": float(q.loc[0.95]),
        "p99": float(q.loc[0.99]),
        "max": float(values.max()),
        "zero_count": int((values == 0).sum()),
        "one_count": int((values == 1).sum()),
    }


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    db_path = root / "database" / "provo.db"
    results_dir = root / "reports" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    if not db_path.exists():
        print(f"ERROR: Database not found: {db_path}", file=sys.stderr)
        return 1

    required_columns = [
        "observation_id",
        "word_token_id",
        "Participant_ID",
        "Text_ID",
        "Word_Number",
        "Word",
        "Word_Cleaned",
        "Word_Length",
        "Word_POS",
        "Word_Content_Or_Function",
        "OrthographicMatch",
        "OrthoMatchModel",
        "POSMatch",
        "POSMatchModel",
        "InflectionMatch",
        "InflectionMatchModel",
        "LSA_Context_Score",
        "LSA_Response_Match_Score",
        "IA_SKIP",
        "IA_FIRST_FIX_PROGRESSIVE",
        "IA_FIRST_RUN_DWELL_TIME",
        "IA_DWELL_TIME",
        "IA_FIXATION_COUNT",
    ]

    query = """
        SELECT
            observation_id,
            word_token_id,
            Participant_ID,
            Text_ID,
            Word_Number,
            Word,
            Word_Cleaned,
            Word_Length,
            Word_POS,
            Word_Content_Or_Function,
            OrthographicMatch,
            OrthoMatchModel,
            POSMatch,
            POSMatchModel,
            InflectionMatch,
            InflectionMatchModel,
            LSA_Context_Score,
            LSA_Response_Match_Score,
            IA_SKIP,
            IA_FIRST_FIX_PROGRESSIVE,
            IA_FIRST_RUN_DWELL_TIME,
            IA_DWELL_TIME,
            IA_FIXATION_COUNT
        FROM eye_tracking_observations;
    """

    try:
        with sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True) as conn:
            schema = {
                row[1]
                for row in conn.execute(
                    "PRAGMA table_info(eye_tracking_observations)"
                ).fetchall()
            }
            missing_columns = sorted(set(required_columns) - schema)
            if missing_columns:
                raise RuntimeError(
                    "The database is missing required columns: "
                    + ", ".join(missing_columns)
                )
            data = pd.read_sql_query(query, conn)
    except (sqlite3.Error, RuntimeError, pd.errors.DatabaseError) as exc:
        print(f"ERROR: Could not read database: {exc}", file=sys.stderr)
        return 1

    # Normalize numeric values without changing the source database.
    numeric_columns = NUMERIC_PREDICTORS + [
        "IA_SKIP",
        "IA_FIRST_FIX_PROGRESSIVE",
        "IA_FIRST_RUN_DWELL_TIME",
        "IA_DWELL_TIME",
        "IA_FIXATION_COUNT",
        "Word_Number",
    ]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    # Define the three outcome-specific candidate sets.
    linked = data["word_token_id"].notna()
    gaze_mask = (
        linked
        & data["IA_SKIP"].eq(0)
        & data["IA_FIRST_FIX_PROGRESSIVE"].eq(1)
        & data["IA_FIRST_RUN_DWELL_TIME"].notna()
    )
    fixation_probability_mask = linked & data["IA_FIXATION_COUNT"].notna()
    positive_total_mask = (
        linked
        & data["IA_DWELL_TIME"].notna()
        & data["IA_DWELL_TIME"].gt(0)
    )

    # Build one row per token. Predictors should be token-level properties.
    token_group = data.loc[linked].groupby("word_token_id", sort=True)
    token_records: list[dict[str, object]] = []
    consistency_records: list[dict[str, object]] = []

    for token_id, group in token_group:
        record: dict[str, object] = {"word_token_id": token_id}
        for column in NUMERIC_PREDICTORS + CATEGORICAL_PREDICTORS:
            values = group[column].dropna().drop_duplicates()
            if column in NUMERIC_PREDICTORS:
                values = pd.to_numeric(values, errors="coerce").dropna()
            record[column] = values.iloc[0] if len(values) else np.nan
            consistency_records.append(
                {
                    "word_token_id": token_id,
                    "variable": column,
                    "distinct_nonmissing_values": int(len(values)),
                    "is_constant_within_token": bool(len(values) <= 1),
                    "observation_rows_for_token": int(len(group)),
                }
            )
        token_records.append(record)

    token_data = pd.DataFrame(token_records)
    consistency = pd.DataFrame(consistency_records)

    # Missingness: observation-level and unique-token-level.
    missing_rows: list[dict[str, object]] = []
    for column in NUMERIC_PREDICTORS + CATEGORICAL_PREDICTORS:
        obs_missing = int(data[column].isna().sum())
        token_missing = int(token_data[column].isna().sum())
        missing_rows.append(
            {
                "variable": column,
                "observation_rows": int(len(data)),
                "observation_missing": obs_missing,
                "observation_missing_percent": 100 * obs_missing / len(data),
                "unique_linked_tokens": int(len(token_data)),
                "token_missing": token_missing,
                "token_missing_percent": (
                    100 * token_missing / len(token_data) if len(token_data) else np.nan
                ),
                "tokens_with_multiple_values_across_observations": int(
                    (
                        consistency.loc[
                            consistency["variable"].eq(column),
                            "distinct_nonmissing_values",
                        ] > 1
                    ).sum()
                ),
            }
        )
    missingness = pd.DataFrame(missing_rows)

    # Descriptive distributions are calculated at the unique-token level.
    descriptive_rows: list[dict[str, object]] = []
    for column in NUMERIC_PREDICTORS:
        row = {"variable": column}
        row.update(percentile_summary(token_data[column]))
        descriptive_rows.append(row)
    descriptives = pd.DataFrame(descriptive_rows)

    # Probability-bound checks. LSA measures are described separately; do not
    # assume their values are probabilities for this validation.
    boundary_rows: list[dict[str, object]] = []
    for column in PROBABILITY_COLUMNS:
        values = pd.to_numeric(token_data[column], errors="coerce").dropna()
        boundary_rows.append(
            {
                "variable": column,
                "nonmissing_tokens": int(values.size),
                "below_zero": int((values < 0).sum()),
                "above_one": int((values > 1).sum()),
                "exact_zero": int((values == 0).sum()),
                "exact_one": int((values == 1).sum()),
            }
        )
    length_values = pd.to_numeric(
        token_data["Word_Length"], errors="coerce"
    ).dropna()
    boundary_rows.append(
        {
            "variable": "Word_Length",
            "nonmissing_tokens": int(length_values.size),
            "below_zero": int((length_values < 0).sum()),
            "above_one": np.nan,
            "exact_zero": int((length_values == 0).sum()),
            "exact_one": np.nan,
        }
    )
    boundary_checks = pd.DataFrame(boundary_rows)

    # Token-level pairwise correlations; one token contributes once.
    corr_columns = [
        column for column in NUMERIC_PREDICTORS
        if token_data[column].notna().sum() > 1
    ]
    token_numeric = token_data[corr_columns].apply(pd.to_numeric, errors="coerce")
    pearson = token_numeric.corr(method="pearson", min_periods=3)
    spearman = token_numeric.corr(method="spearman", min_periods=3)
    observed = token_numeric.notna().astype(int)
    pairwise_n = observed.T.dot(observed)

    # Categorical variable distributions at token level.
    categorical_frames: list[pd.DataFrame] = []
    for column in CATEGORICAL_PREDICTORS:
        counts = (
            token_data[column]
            .fillna("[MISSING]")
            .astype(str)
            .value_counts(dropna=False)
            .rename_axis("category")
            .reset_index(name="token_count")
        )
        counts.insert(0, "variable", column)
        categorical_frames.append(counts)
    categorical_counts = pd.concat(categorical_frames, ignore_index=True)

    # Model-specific complete-case counts for each outcome.
    outcome_masks = {
        "first_pass_gaze_duration": gaze_mask,
        "probability_of_any_fixation": fixation_probability_mask,
        "positive_total_dwell_duration": positive_total_mask,
    }
    sample_rows: list[dict[str, object]] = []
    for outcome_name, outcome_mask in outcome_masks.items():
        outcome_data = data.loc[outcome_mask]
        for model_name, predictors in MODEL_SETS.items():
            complete = outcome_data[predictors].notna().all(axis=1)
            sample_rows.append(
                {
                    "outcome": outcome_name,
                    "candidate_model": model_name,
                    "predictors": " + ".join(predictors),
                    "eligible_outcome_rows": int(len(outcome_data)),
                    "complete_case_rows": int(complete.sum()),
                    "excluded_for_missing_predictors": int((~complete).sum()),
                    "complete_case_percent": (
                        100 * float(complete.mean()) if len(outcome_data) else np.nan
                    ),
                    "unique_tokens_in_complete_cases": int(
                        outcome_data.loc[complete, "word_token_id"].nunique()
                    ),
                    "unique_participants_in_complete_cases": int(
                        outcome_data.loc[complete, "Participant_ID"].nunique()
                    ),
                }
            )
    model_samples = pd.DataFrame(sample_rows)

    # A compact inventory of potential frequency fields.
    all_columns = sorted(schema)
    frequency_like = [
        column for column in all_columns
        if any(term in column.lower() for term in ["freq", "zipf", "logfreq", "frequency"])
    ]

    # Save reproducible outputs.
    outputs = {
        "predictor_missingness.csv": missingness,
        "predictor_token_descriptives.csv": descriptives,
        "predictor_token_consistency.csv": consistency,
        "predictor_boundary_checks.csv": boundary_checks,
        "predictor_correlations_pearson.csv": pearson.reset_index(names="variable"),
        "predictor_correlations_spearman.csv": spearman.reset_index(names="variable"),
        "predictor_correlation_pairwise_n.csv": pairwise_n.reset_index(names="variable"),
        "predictor_categorical_counts.csv": categorical_counts,
        "candidate_model_sample_sizes.csv": model_samples,
    }
    for filename, frame in outputs.items():
        write_csv(frame, results_dir / filename)

    # Write readable summary.
    lines = [
        "PROVO PREDICTOR AUDIT",
        "=" * 42,
        f"Database: {db_path}",
        "Database opened read-only; no source records modified.",
        "",
        "1. DATASET SIZE",
        "-" * 42,
        f"Eye-tracking observation rows: {len(data)}",
        f"Rows with linked word_token_id: {int(linked.sum())}",
        f"Unique linked word tokens: {int(data.loc[linked, 'word_token_id'].nunique())}",
        f"First-pass gaze candidate rows: {int(gaze_mask.sum())}",
        f"Any-fixation candidate rows: {int(fixation_probability_mask.sum())}",
        f"Positive total-dwell candidate rows: {int(positive_total_mask.sum())}",
        "",
        "2. PREDICTOR MISSINGNESS",
        "-" * 42,
        missingness.to_string(index=False, float_format=lambda x: f"{x:.2f}"),
        "",
        "3. UNIQUE-TOKEN NUMERIC DESCRIPTIVES",
        "-" * 42,
        descriptives.to_string(index=False, float_format=lambda x: f"{x:.4f}"),
        "",
        "4. PROBABILITY AND WORD-LENGTH BOUNDARY CHECKS",
        "-" * 42,
        boundary_checks.to_string(index=False),
        "",
        "5. TOKENS WITH WITHIN-TOKEN PREDICTOR VARIATION",
        "-" * 42,
    ]
    varying = consistency.loc[
        consistency["distinct_nonmissing_values"] > 1
    ].groupby("variable")["word_token_id"].nunique()
    if varying.empty:
        lines.append("No within-token variation detected for audited predictors.")
    else:
        lines.extend(
            f"{variable}: {count} tokens have more than one nonmissing value"
            for variable, count in varying.items()
        )
    lines += [
        "",
        "6. CANDIDATE MODEL COMPLETE-CASE SAMPLE SIZES",
        "-" * 42,
        model_samples.to_string(index=False, float_format=lambda x: f"{x:.2f}"),
        "",
        "7. FREQUENCY VARIABLE INVENTORY",
        "-" * 42,
        (
            "Frequency-like columns found: " + ", ".join(frequency_like)
            if frequency_like else
            "No direct word-frequency, Zipf, or log-frequency column found "
            "in eye_tracking_observations."
        ),
        "",
        "8. CORRELATION OUTPUTS",
        "-" * 42,
        "Pearson and Spearman correlations were calculated at unique-token level.",
        "Pairwise sample sizes are saved separately.",
        "These are descriptive associations, not inferential tests.",
        "",
        "9. IMPORTANT INTERPRETATION NOTES",
        "-" * 42,
        "- Predictor distributions and predictor correlations use one record per "
        "word token, not one repeated row per participant.",
        "- Within-token consistency is checked because word-level predictor "
        "values should normally be constant across participant observations.",
        "- Observation-level complete-case counts are reported separately for "
        "each outcome and candidate predictor set.",
        "- POSMatchModel, InflectionMatchModel, LSA_Context_Score and "
        "LSA_Response_Match_Score represent different linguistic constructs; "
        "they should not be treated as interchangeable.",
        "- The candidate model sets are availability checks, not a final "
        "confirmed model specification.",
        "- No observations are removed and no predictors are transformed here.",
        "- Computational language-model surprisal and external word frequency "
        "are not yet present; they will be audited after integration.",
        "",
        "10. OUTPUT FILES",
        "-" * 42,
        *[f"- {filename}" for filename in outputs],
    ]

    report_path = results_dir / "predictor_audit_summary.txt"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))
    print(f"\nSaved predictor audit to: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
