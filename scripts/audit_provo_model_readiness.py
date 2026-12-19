
#!/usr/bin/env python3
"""
Audit model-ready sample sizes for the PROVO reading-behaviour project.

No statistical models are fitted.

Human-only and human-plus-LM comparisons use exactly the same observations.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "results"

FILES = {
    "GAZE_DURATION": (
        "gaze_duration_candidates_with_lm_surprisal_frequency.csv",
        "IA_FIRST_RUN_DWELL_TIME",
    ),
    "FIXATION_PROBABILITY": (
        "fixation_probability_candidates_with_lm_surprisal_frequency.csv",
        "any_fixation",
    ),
    "POSITIVE_TOTAL_DWELL": (
        "positive_total_dwell_candidates_with_lm_surprisal_frequency.csv",
        "IA_DWELL_TIME",
    ),
}

BASE_COLUMNS = [
    "observation_id",
    "Participant_ID",
    "Text_ID",
    "IA_ID",
    "Word_Length",
    "Word_Content_Or_Function",
    "SUBTLEX_Lg10CD",
    "Interpolated_AOI_Surprisal_Bits",
    "OOV_Token_Count",
    "Context_OOV_Token_Count",
    "Is_Multiword_AOI",
]

# Broad-coverage core measures and narrower extensions.
PREDICTOR_FAMILIES = {
    "lexical_orthographic": [
        "human_orthographic_surprisal_bits",
    ],
    "syntactic_pos": [
        "human_pos_surprisal_bits",
    ],
    "semantic_context": [
        "LSA_Context_Score",
    ],
    "semantic_response_match": [
        "LSA_Response_Match_Score",
    ],
    "semantic_both_measures": [
        "LSA_Context_Score",
        "LSA_Response_Match_Score",
    ],
    "morphological_inflection": [
        "human_inflection_surprisal_bits",
    ],
    "joint_core_human_measures": [
        "human_orthographic_surprisal_bits",
        "human_pos_surprisal_bits",
        "LSA_Context_Score",
    ],
    "joint_core_plus_response_match": [
        "human_orthographic_surprisal_bits",
        "human_pos_surprisal_bits",
        "LSA_Context_Score",
        "LSA_Response_Match_Score",
    ],
    "joint_core_plus_inflection": [
        "human_orthographic_surprisal_bits",
        "human_pos_surprisal_bits",
        "LSA_Context_Score",
        "human_inflection_surprisal_bits",
    ],
    "joint_all_measures_restricted": [
        "human_orthographic_surprisal_bits",
        "human_pos_surprisal_bits",
        "LSA_Context_Score",
        "LSA_Response_Match_Score",
        "human_inflection_surprisal_bits",
    ],
}


def parse_bool_strict(series: pd.Series, name: str) -> pd.Series:
    """
    Parse boolean values stored as strings or numbers.

    Missing values are preserved as unknown, not interpreted as False.
    """

    normalized = series.astype("string").str.strip().str.lower()

    true_values = {"true", "1", "1.0", "yes", "y"}
    false_values = {"false", "0", "0.0", "no", "n"}

    is_true = normalized.isin(true_values)
    is_false = normalized.isin(false_values)
    is_missing = series.isna()

    recognized = is_true | is_false | is_missing

    if not recognized.all():
        examples = (
            series.loc[~recognized]
            .astype("string")
            .value_counts(dropna=False)
            .head(10)
            .to_dict()
        )

        raise ValueError(
            f"{name} contains unrecognised values: {examples}"
        )

    result = pd.Series(
        pd.NA,
        index=series.index,
        dtype="boolean",
    )

    result.loc[is_true] = True
    result.loc[is_false] = False

    return result


def numeric_series(df: pd.DataFrame, column: str) -> pd.Series:
    """Convert to numeric; treat invalid and infinite values as missing."""

    values = pd.to_numeric(df[column], errors="coerce")
    return values.where(~values.isin([float("inf"), float("-inf")]))


def get_content_word_mask(series: pd.Series) -> pd.Series:
    """Identify content words; missing labels are not treated as content."""

    normalized = series.astype("string").str.strip().str.lower()

    return normalized.str.contains(
        r"\bcontent\b|content_word",
        regex=True,
        na=False,
    )


def main() -> None:

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    audit_rows = []

    summary = {
        "purpose": (
            "Model sample-size audit only; no statistical models fitted. "
            "Human-only and human-plus-LM models use identical observations."
        ),
        "datasets": {},
    }

    for outcome_name, (filename, outcome_col) in FILES.items():

        path = DATA_DIR / filename

        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

        df = pd.read_csv(path, low_memory=False)

        # Verify all required fields.
        required = BASE_COLUMNS + [outcome_col]

        for predictors in PREDICTOR_FAMILIES.values():
            required.extend(predictors)

        missing = sorted(set(c for c in required if c not in df.columns))

        if missing:
            raise KeyError(
                f"{outcome_name}: missing required columns: {missing}"
            )

        # Observation ID integrity.
        duplicate_ids = int(df["observation_id"].duplicated().sum())

        if duplicate_ids:
            raise ValueError(
                f"{outcome_name}: found {duplicate_ids} duplicate "
                "observation_id values."
            )

        # Validate AOI classification.
        multiword = parse_bool_strict(
            df["Is_Multiword_AOI"],
            "Is_Multiword_AOI",
        )

        single_token_aoi = ~multiword

        # Content-word classification.
        word_class = (
            df["Word_Content_Or_Function"]
            .astype("string")
            .str.strip()
            .str.lower()
        )

        content_word = get_content_word_mask(
            df["Word_Content_Or_Function"]
        )

        if not content_word.any():
            observed = word_class.value_counts(
                dropna=False
            ).head(20).to_dict()

            raise ValueError(
                "No content-word labels recognised. "
                f"Observed labels: {observed}"
            )

        # Numeric columns.
        outcome = numeric_series(df, outcome_col)
        word_length = numeric_series(df, "Word_Length")
        frequency = numeric_series(df, "SUBTLEX_Lg10CD")

        lm_surprisal = numeric_series(
            df,
            "Interpolated_AOI_Surprisal_Bits",
        )

        target_oov = numeric_series(df, "OOV_Token_Count")
        context_oov = numeric_series(df, "Context_OOV_Token_Count")

        # Required identifiers.
        identifiers_ok = (
            df["Participant_ID"].notna()
            & df["Text_ID"].notna()
            & df["IA_ID"].notna()
        )

        outcome_ok = outcome.notna()

        controls_ok = (
            word_length.notna()
            & frequency.notna()
        )

        # A clean LM estimate requires:
        # 1. a valid surprisal value,
        # 2. no OOV target,
        # 3. no OOV context.
        clean_lm = (
            lm_surprisal.notna()
            & target_oov.eq(0)
            & context_oov.eq(0)
        )

        # Control sample before requiring LM availability.
        control_sample = (
            identifiers_ok
            & outcome_ok
            & controls_ok
            & single_token_aoi
        )

        # Common universe for fair nested comparisons.
        common_lm_sample = control_sample & clean_lm

        # Dataset-level audit.
        word_class_counts = {
            str(label) if pd.notna(label) else "<MISSING>": int(count)
            for label, count in word_class.value_counts(
                dropna=False
            ).items()
        }

        summary["datasets"][outcome_name] = {
            "file": filename,
            "input_rows": int(len(df)),
            "duplicate_observation_ids": duplicate_ids,
            "rows_with_valid_outcome": int(outcome_ok.sum()),
            "rows_with_required_identifiers": int(identifiers_ok.sum()),
            "rows_with_word_length_and_frequency": int(controls_ok.sum()),
            "single_token_AOI_rows": int(single_token_aoi.sum()),
            "rows_with_clean_LM_surprisal": int(clean_lm.sum()),
            "control_sample_before_LM_requirement": int(
                control_sample.sum()
            ),
            "common_sample_with_clean_LM": int(
                common_lm_sample.sum()
            ),
            "rows_with_target_or_context_OOV": int(
                (target_oov.gt(0) | context_oov.gt(0)).sum()
            ),
            "rows_with_missing_OOV_metadata": int(
                (target_oov.isna() | context_oov.isna()).sum()
            ),
            "rows_in_multiword_AOIs": int(multiword.sum()),
            "content_word_rows": int(content_word.sum()),
            "word_class_labels": word_class_counts,
        }

        # ---------------------------------------------------------
        # Controls-only baseline.
        # Uses the same clean-LM universe as the paired comparisons.
        # ---------------------------------------------------------

        baseline_n = int(common_lm_sample.sum())

        audit_rows.append({
            "outcome": outcome_name,
            "outcome_variable": outcome_col,
            "predictor_family": "controls_only_baseline",
            "human_predictors": "",
            "n_for_human_only_model": baseline_n,
            "n_for_human_plus_LM_model": baseline_n,
            "same_observations_for_nested_comparison": True,
            "share_of_input_rows": (
                baseline_n / len(df) if len(df) else None
            ),
            "share_of_clean_LM_control_sample": (
                1.0 if baseline_n else None
            ),
            "content_word_restriction": False,
        })

        # ---------------------------------------------------------
        # Human-only versus human-plus-LM model pairs.
        # ---------------------------------------------------------

        for family, predictors in PREDICTOR_FAMILIES.items():

            predictor_values = pd.DataFrame({
                column: numeric_series(df, column)
                for column in predictors
            }, index=df.index)

            predictors_ok = predictor_values.notna().all(axis=1)

            # Apply this restriction automatically to every model
            # that uses the semantic response-match measure.
            uses_response_match = (
                "LSA_Response_Match_Score" in predictors
            )

            if uses_response_match:
                predictors_ok = predictors_ok & content_word

            pair_mask = common_lm_sample & predictors_ok

            n = int(pair_mask.sum())

            audit_rows.append({
                "outcome": outcome_name,
                "outcome_variable": outcome_col,
                "predictor_family": family,
                "human_predictors": "; ".join(predictors),
                "n_for_human_only_model": n,
                "n_for_human_plus_LM_model": n,
                "same_observations_for_nested_comparison": True,
                "share_of_input_rows": (
                    n / len(df) if len(df) else None
                ),
                "share_of_clean_LM_control_sample": (
                    n / int(common_lm_sample.sum())
                    if int(common_lm_sample.sum())
                    else None
                ),
                "content_word_restriction": uses_response_match,
            })

    # Save reports.
    audit = pd.DataFrame(audit_rows)

    csv_path = REPORT_DIR / "provo_model_sample_size_audit.csv"
    json_path = REPORT_DIR / "provo_model_sample_size_metadata.json"

    audit.to_csv(csv_path, index=False)

    json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Print summary.
    print("\n=== MODEL-READINESS CHECK ===")

    for outcome_name, info in summary["datasets"].items():

        print(f"\n{outcome_name}")

        for key in [
            "input_rows",
            "duplicate_observation_ids",
            "rows_with_valid_outcome",
            "control_sample_before_LM_requirement",
            "common_sample_with_clean_LM",
            "rows_with_target_or_context_OOV",
            "rows_with_missing_OOV_metadata",
            "rows_in_multiword_AOIs",
            "content_word_rows",
        ]:
            print(f"{key}: {info[key]}")

    print("\n=== MATCHED MODEL SAMPLE SIZES ===")

    display_columns = [
        "outcome",
        "predictor_family",
        "n_for_human_only_model",
        "n_for_human_plus_LM_model",
        "content_word_restriction",
    ]

    print(
        audit[display_columns].to_string(index=False)
    )

    print("\n=== OUTPUT FILES ===")
    print(csv_path)
    print(json_path)

    print("\nAudit complete. No statistical models have been fitted.")


if __name__ == "__main__":
    main()
