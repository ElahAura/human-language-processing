"""Initial structural audit of the PROVO corpus files.

Run from the repository root with:
    python scripts/audit_data.py

The script reads the original CSV files without modifying them and writes
reproducible audit outputs to reports/results/.
"""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "provo"
OUTPUT_DIR = ROOT / "reports" / "results"

EYE_FILE = RAW_DIR / "Provo_Corpus-Eyetracking_Data.csv"
NORMS_FILE = RAW_DIR / "Provo_Corpus-Predictability_Norms.csv"


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found:\n  {path}\n"
            "Check that the CSV is inside data/raw/provo/."
        )


def load_source_files() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the two source files using their verified encodings."""
    require_file(EYE_FILE)
    require_file(NORMS_FILE)

    # The eye-tracking export is UTF-8 with a possible byte-order mark.
    eye = pd.read_csv(EYE_FILE, encoding="utf-8-sig", low_memory=False)

    # The norms export contains Windows-1252 characters in its full contents.
    norms = pd.read_csv(NORMS_FILE, encoding="cp1252", low_memory=False)

    return eye, norms


def make_data_dictionary(name: str, frame: pd.DataFrame) -> pd.DataFrame:
    """Summarise column names, data types, missingness and unique values."""
    rows = []
    for column in frame.columns:
        rows.append(
            {
                "dataset": name,
                "column": column,
                "dtype": str(frame[column].dtype),
                "missing_count": int(frame[column].isna().sum()),
                "missing_percent": round(float(frame[column].isna().mean() * 100), 3),
                "unique_nonmissing": int(frame[column].nunique(dropna=True)),
            }
        )
    return pd.DataFrame(rows)


def token_key_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Return distinct source token records with conservative text normalisation."""
    columns = ["Text_ID", "Word_Unique_ID", "Word"]
    tokens = frame[columns].dropna(subset=["Word_Unique_ID"]).drop_duplicates().copy()
    tokens["Word_normalised"] = tokens["Word"].astype("string").str.strip().str.casefold()
    return tokens


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    eye, norms = load_source_files()

    expected_eye = {
        "Participant_ID", "Text_ID", "Word_Unique_ID", "Word_Number", "Word",
        "Word_Length", "OrthoMatchModel", "IA_FIRST_RUN_DWELL_TIME",
        "IA_DWELL_TIME", "IA_SKIP",
    }
    expected_norms = {
        "Text_ID", "Word_Unique_ID", "Word_Number", "Word", "Response",
        "Response_Count", "Total_Response_Count", "Response_Proportion",
    }

    missing_eye_columns = sorted(expected_eye - set(eye.columns))
    missing_norm_columns = sorted(expected_norms - set(norms.columns))
    if missing_eye_columns or missing_norm_columns:
        raise ValueError(
            "The source files do not have the expected structure.\n"
            f"Missing eye-tracking columns: {missing_eye_columns}\n"
            f"Missing norms columns: {missing_norm_columns}"
        )

    # Save the column-level dictionary.
    dictionary = pd.concat(
        [make_data_dictionary("eye_tracking", eye), make_data_dictionary("predictability_norms", norms)],
        ignore_index=True,
    )
    dictionary.to_csv(OUTPUT_DIR / "data_dictionary.csv", index=False, encoding="utf-8-sig")

    # Check source identifiers against the words attached to them.
    eye_tokens = token_key_table(eye)
    norms_tokens = token_key_table(norms)

    eye_id_word_counts = (
        eye_tokens.groupby("Word_Unique_ID")["Word_normalised"].nunique().rename("distinct_words")
    )
    eye_id_conflicts = eye_id_word_counts[eye_id_word_counts > 1].reset_index()
    if not eye_id_conflicts.empty:
        conflict_details = eye_tokens.merge(eye_id_conflicts, on="Word_Unique_ID", how="inner")
        conflict_details.to_csv(
            OUTPUT_DIR / "eye_source_id_word_conflicts.csv", index=False, encoding="utf-8-sig"
        )

    # Match tokens using the source passage ID + source word ID.
    # Word labels are checked separately because one file may include punctuation
    # that the other file omits.
    pair_columns = ["Text_ID", "Word_Unique_ID"]
    eye_pairs = eye_tokens[pair_columns].drop_duplicates()
    norms_pairs = norms_tokens[pair_columns].drop_duplicates()
    eye_pair_set = set(map(tuple, eye_pairs.itertuples(index=False, name=None)))
    norms_pair_set = set(map(tuple, norms_pairs.itertuples(index=False, name=None)))

    norms_pair_only = norms_pairs[
        ~norms_pairs.apply(lambda row: (row["Text_ID"], row["Word_Unique_ID"]) in eye_pair_set, axis=1)
    ]
    eye_pair_only = eye_pairs[
        ~eye_pairs.apply(lambda row: (row["Text_ID"], row["Word_Unique_ID"]) in norms_pair_set, axis=1)
    ]
    norms_pair_only.to_csv(OUTPUT_DIR / "norm_token_keys_not_in_eye.csv", index=False, encoding="utf-8-sig")
    eye_pair_only.to_csv(OUTPUT_DIR / "eye_token_keys_not_in_norms.csv", index=False, encoding="utf-8-sig")

    # Keep lexical labels for quality control, but do not use raw spelling as the
    # only join key: punctuation differs between the two exports for many tokens.
    label_comparison = eye_tokens.merge(
        norms_tokens,
        on=pair_columns,
        how="inner",
        suffixes=("_eye", "_norms"),
    )
    label_differences = label_comparison[
        label_comparison["Word_normalised_eye"] != label_comparison["Word_normalised_norms"]
    ]
    label_differences.to_csv(
        OUTPUT_DIR / "word_label_differences_for_review.csv", index=False, encoding="utf-8-sig"
    )

    # Repeated target-response pairs are flagged for inspection, not deleted.
    response_key = ["Text_ID", "Word_Unique_ID", "Response"]
    repeated_responses = norms[norms.duplicated(response_key, keep=False)].sort_values(response_key)
    repeated_responses.to_csv(
        OUTPUT_DIR / "repeated_target_response_rows.csv", index=False, encoding="utf-8-sig"
    )

    # Check the totals recorded in the source file. Do not silently recompute them.
    norm_totals = (
        norms.groupby(["Text_ID", "Word_Unique_ID", "Word"], dropna=False)
        .agg(
            response_rows=("Response", "size"),
            summed_response_count=("Response_Count", "sum"),
            recorded_denominator=("Total_Response_Count", "max"),
            summed_recorded_proportion=("Response_Proportion", "sum"),
        )
        .reset_index()
    )
    norm_totals["count_exceeds_denominator"] = (
        norm_totals["summed_response_count"] > norm_totals["recorded_denominator"]
    )
    norm_totals["proportion_sum_exceeds_one"] = norm_totals["summed_recorded_proportion"] > 1.00001
    norm_totals.to_csv(OUTPUT_DIR / "norm_response_total_checks.csv", index=False, encoding="utf-8-sig")

    skipped = eye["IA_SKIP"].eq(1)
    gaze_missing = eye["IA_FIRST_RUN_DWELL_TIME"].isna()

    lines = [
        "PROVO DATA AUDIT — STRUCTURAL SUMMARY",
        "=======================================",
        "",
        f"Eye-tracking file: {EYE_FILE.name}",
        f"  Rows: {len(eye):,}",
        f"  Columns: {len(eye.columns)}",
        f"  Participants: {eye['Participant_ID'].nunique(dropna=True):,}",
        f"  Passages (Text_ID): {eye['Text_ID'].nunique(dropna=True):,}",
        f"  Rows with missing Word_Unique_ID: {eye['Word_Unique_ID'].isna().sum():,}",
        f"  Exact duplicate rows: {eye.duplicated().sum():,}",
        f"  IA_SKIP == 1: {int(skipped.sum()):,}",
        f"  Missing IA_FIRST_RUN_DWELL_TIME: {int(gaze_missing.sum()):,}",
        f"  IA_SKIP == 1 but gaze duration is present: {int((skipped & ~gaze_missing).sum()):,}",
        f"  IA_SKIP == 0 but gaze duration is missing: {int((~skipped & gaze_missing).sum()):,}",
        "",
        f"Predictability norms file: {NORMS_FILE.name}",
        f"  Rows: {len(norms):,}",
        f"  Columns: {len(norms.columns)}",
        f"  Target IDs: {norms['Word_Unique_ID'].nunique(dropna=True):,}",
        f"  Passages (Text_ID): {norms['Text_ID'].nunique(dropna=True):,}",
        f"  Missing Response values: {norms['Response'].isna().sum():,}",
        f"  Exact duplicate rows: {norms.duplicated().sum():,}",
        f"  Rows in repeated target-response groups: {len(repeated_responses):,}",
        f"  Target groups where summed counts exceed recorded denominator: {int(norm_totals['count_exceeds_denominator'].sum()):,}",
        f"  Target groups where recorded proportions sum above 1: {int(norm_totals['proportion_sum_exceeds_one'].sum()):,}",
        "",
        "Cross-file token-key comparison (Text_ID + Word_Unique_ID):",
        f"  Distinct eye-tracking token records: {len(eye_tokens):,}",
        f"  Distinct norms token records: {len(norms_tokens):,}",
        f"  Norms (Text_ID, Word_Unique_ID) keys not matched in eye-tracking file: {len(norms_pair_only):,}",
        f"  Eye-tracking (Text_ID, Word_Unique_ID) keys not matched in norms file: {len(eye_pair_only):,}",
        f"  Shared token keys with differing word labels: {len(label_differences):,}",
        "    (Many may reflect punctuation/normalisation; review before changing any labels.)",
        "",
        "IMPORTANT: These are audit flags, not automatic evidence that a row is invalid.",
        "Do not delete or merge records until each issue has been investigated.",
        "",
        "Output files:",
        "  data_dictionary.csv",
        "  eye_source_id_word_conflicts.csv (if any conflicts exist)",
        "  norm_token_keys_not_in_eye.csv",
        "  eye_token_keys_not_in_norms.csv",
        "  word_label_differences_for_review.csv",
        "  repeated_target_response_rows.csv",
        "  norm_response_total_checks.csv",
    ]

    report_path = OUTPUT_DIR / "audit_summary.txt"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved audit outputs to: {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"AUDIT FAILED: {exc}", file=sys.stderr)
        raise
