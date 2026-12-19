#!/usr/bin/env python3
"""Build outcome-specific PROVO analysis datasets from the SQLite database.

The database is opened read-only. Source tables are never modified.

Run from the repository root:
    python scripts/build_analysis_datasets.py

Outputs are written to data/processed/ and reports/results/.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "observation_id", "word_token_id", "Participant_ID", "Text_ID",
    "RECORDING_SESSION_LABEL", "Word_Unique_ID", "Word_Number",
    "Sentence_Number", "Word_In_Sentence_Number", "Word", "Word_Cleaned",
    "Word_Length", "POS_CLAWS", "Word_POS", "Word_Content_Or_Function",
    "OrthographicMatch", "OrthoMatchModel", "POSMatch", "POSMatchModel",
    "InflectionMatch", "InflectionMatchModel", "LSA_Context_Score",
    "LSA_Response_Match_Score", "IA_SKIP", "IA_FIRST_FIX_PROGRESSIVE",
    "IA_FIRST_RUN_DWELL_TIME", "IA_DWELL_TIME", "IA_FIXATION_COUNT",
    "IA_RUN_COUNT", "IA_REGRESSION_IN", "IA_REGRESSION_OUT",
    "IA_REGRESSION_PATH_DURATION",
}

NUMERIC_COLUMNS = [
    "Word_Number", "Sentence_Number", "Word_In_Sentence_Number", "Word_Length",
    "OrthographicMatch", "OrthoMatchModel", "POSMatch", "POSMatchModel",
    "InflectionMatch", "InflectionMatchModel", "LSA_Context_Score",
    "LSA_Response_Match_Score", "IA_SKIP", "IA_FIRST_FIX_PROGRESSIVE",
    "IA_FIRST_RUN_DWELL_TIME", "IA_DWELL_TIME", "IA_FIXATION_COUNT",
    "IA_RUN_COUNT", "IA_REGRESSION_IN", "IA_REGRESSION_OUT",
    "IA_REGRESSION_PATH_DURATION",
]

MODEL_SPECS = {
    "lexical_core": {
        "predictors": ["OrthoMatchModel", "Word_Length"],
        "population": "all_linked_tokens",
    },
    "lexical_plus_grammatical_category": {
        "predictors": ["OrthoMatchModel", "POSMatchModel", "Word_Length", "Word_POS"],
        "population": "all_linked_tokens",
    },
    "lexical_plus_semantic_context": {
        "predictors": ["OrthoMatchModel", "LSA_Context_Score", "Word_Length", "Word_POS"],
        "population": "all_linked_tokens",
    },
    "content_word_semantic_response": {
        "predictors": ["OrthoMatchModel", "LSA_Response_Match_Score", "Word_Length", "Word_POS"],
        "population": "content_words_only",
    },
    "noun_verb_inflection": {
        "predictors": ["OrthoMatchModel", "POSMatchModel", "InflectionMatchModel", "Word_Length", "Word_POS"],
        "population": "nouns_and_verbs_only",
    },
}


def require_columns(connection: sqlite3.Connection) -> None:
    present = {
        row[1]
        for row in connection.execute("PRAGMA table_info(eye_tracking_observations)")
    }
    missing = sorted(REQUIRED_COLUMNS - present)
    if missing:
        raise RuntimeError(
            "The database schema differs from the expected schema. Missing columns: "
            + ", ".join(missing)
        )


def load_observations(connection: sqlite3.Connection) -> pd.DataFrame:
    query = """
        SELECT
            e.observation_id,
            e.word_token_id,
            e.Participant_ID,
            e.RECORDING_SESSION_LABEL,
            e.Text_ID,
            e.Word_Unique_ID,
            e.Word_Number,
            e.Sentence_Number,
            e.Word_In_Sentence_Number,
            e.Word,
            e.Word_Cleaned,
            e.Word_Length,
            e.POS_CLAWS,
            e.Word_POS,
            e.Word_Content_Or_Function,
            e.OrthographicMatch,
            e.OrthoMatchModel,
            e.POSMatch,
            e.POSMatchModel,
            e.InflectionMatch,
            e.InflectionMatchModel,
            e.LSA_Context_Score,
            e.LSA_Response_Match_Score,
            e.IA_SKIP,
            e.IA_FIRST_FIX_PROGRESSIVE,
            e.IA_FIRST_RUN_DWELL_TIME,
            e.IA_DWELL_TIME,
            e.IA_FIXATION_COUNT,
            e.IA_RUN_COUNT,
            e.IA_REGRESSION_IN,
            e.IA_REGRESSION_OUT,
            e.IA_REGRESSION_PATH_DURATION,
            w.source_word_unique_id,
            w.word_number_eye,
            w.word_eye,
            w.word_cleaned_eye,
            w.word_number_norms,
            w.word_norms,
            w.present_in_eye_tracking,
            w.present_in_norms,
            w.source_label_agreement,
            w.source_presence
        FROM eye_tracking_observations AS e
        LEFT JOIN word_tokens AS w
            ON e.word_token_id = w.word_token_id
        WHERE e.word_token_id IS NOT NULL
        ORDER BY e.observation_id;
    """
    frame = pd.read_sql_query(query, connection)
    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def add_derived_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()

    # Binary outcome for Part 1 of the two-part total-dwell analysis.
    # The source audit established an exact correspondence in linked rows:
    # IA_DWELL_TIME == 0 iff IA_FIXATION_COUNT == 0.
    frame["any_fixation"] = pd.Series(pd.NA, index=frame.index, dtype="Int64")
    fixation_known = frame["IA_FIXATION_COUNT"].notna()
    frame.loc[fixation_known, "any_fixation"] = (
        frame.loc[fixation_known, "IA_FIXATION_COUNT"] > 0
    ).astype("int64")

    # Gaze-duration eligibility reflects first-pass progressive reading.
    frame["gaze_duration_eligible"] = (
        frame["IA_SKIP"].eq(0)
        & frame["IA_FIRST_FIX_PROGRESSIVE"].eq(1)
        & frame["IA_FIRST_RUN_DWELL_TIME"].notna()
    )

    # Positive total dwell is analysed separately from non-fixation zeros.
    frame["positive_total_dwell_eligible"] = frame["IA_DWELL_TIME"].gt(0)

    # Transform model-adjusted human probability measures into surprisal bits.
    # Invalid/out-of-range probabilities are left missing and flagged below.
    probability_map = {
        "OrthoMatchModel": "human_orthographic_surprisal_bits",
        "POSMatchModel": "human_pos_surprisal_bits",
        "InflectionMatchModel": "human_inflection_surprisal_bits",
    }
    for source, target in probability_map.items():
        values = pd.to_numeric(frame[source], errors="coerce")
        valid = values.gt(0) & values.le(1)
        transformed = pd.Series(np.nan, index=frame.index, dtype="float64")
        transformed.loc[valid] = -np.log2(values.loc[valid])
        frame[target] = transformed
        frame[f"{target}_invalid_probability"] = values.notna() & ~valid

    # Semantic LSA scores remain similarity measures; they are not converted
    # to surprisal or interpreted as probabilities.
    return frame


def make_token_predictor_table(frame: pd.DataFrame) -> pd.DataFrame:
    predictor_columns = [
        "word_token_id", "Text_ID", "Word_Unique_ID", "source_word_unique_id",
        "Word_Number", "Word", "Word_Cleaned", "Word_Length", "POS_CLAWS",
        "Word_POS", "Word_Content_Or_Function", "OrthoMatchModel",
        "POSMatchModel", "InflectionMatchModel", "LSA_Context_Score",
        "LSA_Response_Match_Score", "human_orthographic_surprisal_bits",
        "human_pos_surprisal_bits", "human_inflection_surprisal_bits",
        "word_number_eye", "word_eye", "word_cleaned_eye", "word_number_norms",
        "word_norms", "source_label_agreement", "source_presence",
    ]
    tokens = frame[predictor_columns].drop_duplicates(subset=["word_token_id"]).copy()

    # Check that all token-level predictors are constant across participant rows.
    check_columns = [
        "Word_Length", "Word_POS", "Word_Content_Or_Function", "OrthoMatchModel",
        "POSMatchModel", "InflectionMatchModel", "LSA_Context_Score",
        "LSA_Response_Match_Score",
    ]
    varying_records: list[dict[str, object]] = []
    for token_id, group in frame.groupby("word_token_id", sort=False):
        for column in check_columns:
            count = group[column].dropna().nunique()
            if count > 1:
                varying_records.append({
                    "word_token_id": token_id,
                    "variable": column,
                    "distinct_nonmissing_values": int(count),
                })
    if varying_records:
        raise RuntimeError(
            "Some nominally token-level predictors vary across participant rows. "
            "Inspect the source before building analysis datasets. Details: "
            + repr(varying_records[:10])
        )

    return tokens.sort_values(["Text_ID", "Word_Number", "word_token_id"])


def build_sample_flow(frame: pd.DataFrame, all_observation_rows: int) -> pd.DataFrame:
    rows = [
        {"stage": "all_eye_tracking_observations", "n": all_observation_rows,
         "rule": "All rows in eye_tracking_observations"},
        {"stage": "linked_word_token_observations", "n": len(frame),
         "rule": "word_token_id IS NOT NULL"},
        {"stage": "gaze_duration_candidates", "n": int(frame["gaze_duration_eligible"].sum()),
         "rule": "IA_SKIP=0, IA_FIRST_FIX_PROGRESSIVE=1, first-run duration present"},
        {"stage": "fixation_probability_candidates", "n": int(frame["any_fixation"].notna().sum()),
         "rule": "Linked observations with known IA_FIXATION_COUNT"},
        {"stage": "positive_total_dwell_candidates", "n": int(frame["positive_total_dwell_eligible"].sum()),
         "rule": "Linked observations with IA_DWELL_TIME > 0"},
    ]
    return pd.DataFrame(rows)


def build_model_sample_counts(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for outcome_name, frame in datasets.items():
        for model_name, spec in MODEL_SPECS.items():
            candidate = frame
            population = spec["population"]
            if population == "content_words_only":
                candidate = candidate.loc[
                    candidate["Word_Content_Or_Function"].eq("Content")
                ]
            elif population == "nouns_and_verbs_only":
                candidate = candidate.loc[
                    candidate["Word_POS"].isin(["Noun", "Verb"])
                ]

            predictors = list(spec["predictors"])
            complete = candidate[predictors].notna().all(axis=1)
            rows.append({
                "outcome_dataset": outcome_name,
                "model_candidate": model_name,
                "population_rule": population,
                "predictors": " + ".join(predictors),
                "eligible_rows_before_predictor_filter": int(len(candidate)),
                "complete_case_rows": int(complete.sum()),
                "excluded_missing_predictors": int((~complete).sum()),
                "complete_case_percent": (
                    100.0 * float(complete.mean()) if len(candidate) else np.nan
                ),
                "unique_tokens_complete_case": int(
                    candidate.loc[complete, "word_token_id"].nunique()
                ),
                "unique_participants_complete_case": int(
                    candidate.loc[complete, "Participant_ID"].nunique()
                ),
            })
    return pd.DataFrame(rows)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    db_path = root / "database" / "provo.db"
    processed_dir = root / "data" / "processed"
    results_dir = root / "reports" / "results"
    processed_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    if not db_path.exists():
        print(f"ERROR: Database not found: {db_path}", file=sys.stderr)
        return 1

    try:
        with sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True) as connection:
            require_columns(connection)
            all_observation_rows = connection.execute(
                "SELECT COUNT(*) FROM eye_tracking_observations"
            ).fetchone()[0]
            observations = load_observations(connection)
    except (sqlite3.Error, RuntimeError, pd.errors.DatabaseError) as exc:
        print(f"ERROR: Could not build analysis inputs: {exc}", file=sys.stderr)
        return 1

    if observations["observation_id"].duplicated().any():
        print("ERROR: Duplicate observation_id values found after join.", file=sys.stderr)
        return 1

    observations = add_derived_columns(observations)
    tokens = make_token_predictor_table(observations)

    gaze = observations.loc[observations["gaze_duration_eligible"]].copy()
    fixation_probability = observations.loc[observations["any_fixation"].notna()].copy()
    positive_total = observations.loc[observations["positive_total_dwell_eligible"]].copy()

    datasets = {
        "gaze_duration": gaze,
        "fixation_probability": fixation_probability,
        "positive_total_dwell": positive_total,
    }

    # Preserve all outcome-eligible rows here. Predictor-specific complete-case
    # filters are reported separately and applied transparently at modelling time.
    gaze.to_csv(processed_dir / "gaze_duration_candidates.csv", index=False)
    fixation_probability.to_csv(
        processed_dir / "fixation_probability_candidates.csv", index=False
    )
    positive_total.to_csv(
        processed_dir / "positive_total_dwell_candidates.csv", index=False
    )
    tokens.to_csv(processed_dir / "word_token_predictors.csv", index=False)

    sample_flow = build_sample_flow(observations, int(all_observation_rows))
    model_counts = build_model_sample_counts(datasets)
    sample_flow.to_csv(results_dir / "analysis_sample_flow.csv", index=False)
    model_counts.to_csv(results_dir / "analysis_model_sample_sizes.csv", index=False)

    invalid_probability_rows = []
    for source, target in [
        ("OrthoMatchModel", "human_orthographic_surprisal_bits"),
        ("POSMatchModel", "human_pos_surprisal_bits"),
        ("InflectionMatchModel", "human_inflection_surprisal_bits"),
    ]:
        invalid_n = int(observations[f"{target}_invalid_probability"].sum())
        invalid_probability_rows.append({
            "source_probability": source,
            "invalid_nonmissing_probabilities": invalid_n,
        })
    pd.DataFrame(invalid_probability_rows).to_csv(
        results_dir / "human_probability_transform_checks.csv", index=False
    )

    report_lines = [
        "PROVO ANALYSIS DATASET BUILD REPORT",
        "=" * 46,
        f"Database: {db_path}",
        "Database read-only; no source tables modified.",
        "",
        "1. OUTPUT DATASETS",
        "-" * 46,
        f"Gaze-duration candidates: {len(gaze):,}",
        f"Fixation-probability candidates: {len(fixation_probability):,}",
        f"Positive total-dwell candidates: {len(positive_total):,}",
        f"Unique linked word-token predictor records: {len(tokens):,}",
        "",
        "2. OUTCOME DEFINITIONS",
        "-" * 46,
        "Gaze duration: IA_SKIP=0, IA_FIRST_FIX_PROGRESSIVE=1, and "
        "IA_FIRST_RUN_DWELL_TIME is non-missing.",
        "Fixation probability: any_fixation=1 if IA_FIXATION_COUNT>0, "
        "and 0 if IA_FIXATION_COUNT=0.",
        "Positive total dwell: IA_DWELL_TIME>0; zero-dwell observations are "
        "excluded from this conditional-duration dataset but retained in the "
        "fixation-probability dataset.",
        "",
        "3. HUMAN-DERIVED SURPRISAL TRANSFORMATIONS",
        "-" * 46,
        "Human orthographic surprisal = -log2(OrthoMatchModel).",
        "Human POS surprisal = -log2(POSMatchModel).",
        "Human inflection surprisal = -log2(InflectionMatchModel).",
        "Only nonmissing probabilities in (0, 1] are transformed.",
        "Invalid values remain missing and are reported separately.",
        "LSA scores are retained as similarity measures and are not converted "
        "to surprisal.",
        "",
        "4. MODEL-SPECIFIC COMPLETE-CASE COUNTS",
        "-" * 46,
        model_counts.to_string(index=False, float_format=lambda x: f"{x:.2f}"),
        "",
        "5. VALIDATION",
        "-" * 46,
        f"Duplicate observation IDs after join: "
        f"{int(observations['observation_id'].duplicated().sum())}",
        f"Tokens with within-token predictor consistency: {len(tokens):,}",
        "Source-label disagreements are retained and explicitly flagged.",
        "No predictor-specific complete-case rows are deleted from the exported "
        "candidate datasets.",
        "",
        "6. OUTPUTS",
        "-" * 46,
        "data/processed/gaze_duration_candidates.csv",
        "data/processed/fixation_probability_candidates.csv",
        "data/processed/positive_total_dwell_candidates.csv",
        "data/processed/word_token_predictors.csv",
        "reports/results/analysis_sample_flow.csv",
        "reports/results/analysis_model_sample_sizes.csv",
        "reports/results/human_probability_transform_checks.csv",
    ]
    report_path = results_dir / "analysis_dataset_build_report.txt"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print("\n".join(report_lines))
    print(f"\nSaved report to: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
