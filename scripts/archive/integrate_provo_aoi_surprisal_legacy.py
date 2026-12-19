#!/usr/bin/env python3
"""Integrate AOI-level interpolated surprisal with participant-level PROVO data.

This script preserves all existing source and candidate files. It writes new
integrated candidate files and a separate supplemental file for the 55
reconstructed opening-word AOIs. Original Word_Unique_ID values are never
fabricated or changed.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd


ROOT = Path.cwd()
DB_PATH = ROOT / "database" / "provo.db"
DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "results"

AOI_SURPRISAL_PATH = DATA_DIR / "provo_aoi_surprisal_interpolated.csv"
CANDIDATE_FILES = {
    "gaze_duration": DATA_DIR / "gaze_duration_candidates.csv",
    "fixation_probability": DATA_DIR / "fixation_probability_candidates.csv",
    "positive_total_dwell": DATA_DIR / "positive_total_dwell_candidates.csv",
}

OUTPUT_FILES = {
    name: DATA_DIR / f"{name}_candidates_with_lm_surprisal.csv"
    for name in CANDIDATE_FILES
}
FIRST_WORD_OUTPUT = DATA_DIR / "recovered_first_word_observations.csv"
AUDIT_CSV = REPORT_DIR / "provo_surprisal_integration_audit.csv"
AUDIT_JSON = REPORT_DIR / "provo_surprisal_integration_metadata.json"


def require_columns(df: pd.DataFrame, required: set[str], label: str) -> None:
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def sqlite_readonly(path: Path) -> sqlite3.Connection:
    if not path.exists():
        raise FileNotFoundError(f"Database not found: {path}")
    con = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if not AOI_SURPRISAL_PATH.exists():
        raise FileNotFoundError(f"AOI surprisal file not found: {AOI_SURPRISAL_PATH}")

    aoi = pd.read_csv(AOI_SURPRISAL_PATH)
    require_columns(
        aoi,
        {
            "Text_ID", "IA_ID", "LM_Tokens", "Number_of_LM_Tokens",
            "Is_Multiword_AOI", "OOV_Token_Count", "Context_OOV_Token_Count",
            "Interpolated_AOI_Surprisal_Bits", "Reconstruction_Method",
        },
        "AOI surprisal file",
    )

    aoi["Text_ID"] = pd.to_numeric(aoi["Text_ID"], errors="raise").astype(int)
    aoi["IA_ID"] = pd.to_numeric(aoi["IA_ID"], errors="raise").astype(int)

    if aoi.duplicated(["Text_ID", "IA_ID"]).any():
        duplicates = aoi.loc[aoi.duplicated(["Text_ID", "IA_ID"], keep=False), ["Text_ID", "IA_ID"]]
        raise ValueError(
            "AOI surprisal file is not unique by Text_ID + IA_ID:\n"
            + duplicates.head(20).to_string(index=False)
        )

    # Keep a compact, explicitly AOI-level feature set. Do not join the
    # token-level table: multiple LM tokens can belong to one experimental AOI.
    aoi_features = aoi[
        [
            "Text_ID", "IA_ID", "LM_Tokens", "LM_Token_Positions",
            "Number_of_LM_Tokens", "Is_Multiword_AOI",
            "OOV_Token_Count", "Context_OOV_Token_Count",
            "Interpolated_AOI_Surprisal_Bits", "Reconstruction_Method",
        ]
    ].copy()
    aoi_features["Is_Multiword_AOI"] = pd.to_numeric(
        aoi_features["Is_Multiword_AOI"], errors="coerce"
    ).fillna(0).astype(int)
    aoi_features["OOV_Token_Count"] = pd.to_numeric(
        aoi_features["OOV_Token_Count"], errors="coerce"
    )
    aoi_features["Context_OOV_Token_Count"] = pd.to_numeric(
        aoi_features["Context_OOV_Token_Count"], errors="coerce"
    )
    aoi_features["Interpolated_AOI_Surprisal_Bits"] = pd.to_numeric(
        aoi_features["Interpolated_AOI_Surprisal_Bits"], errors="coerce"
    )

    if aoi_features["Interpolated_AOI_Surprisal_Bits"].isna().any():
        raise ValueError("Some AOIs have missing interpolated surprisal values.")

    # Retrieve the authoritative observation-to-AOI mapping from the raw DB.
    con = sqlite_readonly(DB_PATH)
    observation_map = pd.read_sql_query(
        "SELECT observation_id, Text_ID, IA_ID FROM eye_tracking_observations",
        con,
    )

    if observation_map["observation_id"].duplicated().any():
        raise ValueError("observation_id is not unique in eye_tracking_observations.")

    observation_map["Text_ID"] = pd.to_numeric(
        observation_map["Text_ID"], errors="raise"
    ).astype(int)
    observation_map["IA_ID"] = pd.to_numeric(
        observation_map["IA_ID"], errors="coerce"
    )

    audit_rows: list[dict] = []
    integrated_dfs: dict[str, pd.DataFrame] = {}

    for name, path in CANDIDATE_FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"Candidate file not found: {path}")

        candidates = pd.read_csv(path)
        require_columns(
            candidates,
            {"observation_id", "Text_ID", "Participant_ID"},
            f"{name} candidate file",
        )

        if candidates["observation_id"].duplicated().any():
            raise ValueError(f"{name} candidates contain duplicate observation_id values.")

        candidates["Text_ID"] = pd.to_numeric(
            candidates["Text_ID"], errors="raise"
        ).astype(int)

        merged = candidates.merge(
            observation_map[["observation_id", "Text_ID", "IA_ID"]],
            on="observation_id",
            how="left",
            suffixes=("", "_db"),
            validate="one_to_one",
            indicator="_observation_join",
        )

        if (merged["_observation_join"] != "both").any():
            raise ValueError(
                f"Some {name} rows could not be linked to raw observations."
            )
        merged.drop(columns="_observation_join", inplace=True)

        # Confirm candidate Text_ID agrees with the raw database.
        if "Text_ID_db" in merged.columns:
            bad_text = merged["Text_ID"] != merged["Text_ID_db"]
            if bad_text.any():
                raise ValueError(f"Text_ID disagreement in {name} observation mapping.")
            merged.drop(columns="Text_ID_db", inplace=True)

        if merged["IA_ID"].isna().any():
            raise ValueError(f"Some {name} candidate rows have missing IA_ID.")
        merged["IA_ID"] = merged["IA_ID"].astype(int)

        before = len(merged)
        merged = merged.merge(
            aoi_features,
            on=["Text_ID", "IA_ID"],
            how="left",
            validate="many_to_one",
            indicator="_aoi_join",
        )

        unmatched = int((merged["_aoi_join"] != "both").sum())
        if unmatched:
            example = merged.loc[
                merged["_aoi_join"] != "both", ["Text_ID", "IA_ID"]
            ].drop_duplicates().head(15)
            raise ValueError(
                f"{unmatched} {name} rows did not find AOI surprisal. Examples:\n"
                + example.to_string(index=False)
            )

        merged.drop(columns="_aoi_join", inplace=True)
        if len(merged) != before:
            raise AssertionError(f"Row count changed during {name} AOI join.")

        merged["LM_Target_OOV"] = merged["OOV_Token_Count"].gt(0).astype(int)
        merged["LM_Context_Contains_OOV"] = (
            merged["Context_OOV_Token_Count"].gt(0).astype(int)
        )
        merged["LM_Clean_Target_And_Context"] = (
            (merged["LM_Target_OOV"] == 0)
            & (merged["LM_Context_Contains_OOV"] == 0)
        ).astype(int)
        merged["Primary_Single_Token_AOI_Eligible"] = (
            (merged["Is_Multiword_AOI"] == 0)
            & (merged["LM_Clean_Target_And_Context"] == 1)
        ).astype(int)

        out_path = OUTPUT_FILES[name]
        merged.to_csv(out_path, index=False)
        integrated_dfs[name] = merged

        audit_rows.append(
            {
                "dataset": name,
                "input_rows": len(candidates),
                "output_rows": len(merged),
                "rows_with_AOI_surprisal": int(
                    merged["Interpolated_AOI_Surprisal_Bits"].notna().sum()
                ),
                "multiword_AOI_rows": int(merged["Is_Multiword_AOI"].sum()),
                "OOV_target_rows": int(merged["LM_Target_OOV"].sum()),
                "OOV_context_rows": int(merged["LM_Context_Contains_OOV"].sum()),
                "clean_target_and_context_rows": int(
                    merged["LM_Clean_Target_And_Context"].sum()
                ),
                "primary_single_token_AOI_rows": int(
                    merged["Primary_Single_Token_AOI_Eligible"].sum()
                ),
                "unmatched_rows": unmatched,
                "output_path": str(out_path),
            }
        )

    # Recover opening-word observations as a separate supplemental dataset.
    # The source Word_Unique_ID remains NULL; identity is supported by IA_LABEL
    # plus exact passage-sequence alignment, not by an invented source ID.
    first_words = pd.read_sql_query(
        """
        SELECT
            observation_id, Participant_ID, RECORDING_SESSION_LABEL,
            Text_ID, IA_ID, IA_LABEL, TRIAL_INDEX, Word_Unique_ID,
            Word_Number, Word, Word_Cleaned,
            IA_SKIP, IA_FIRST_FIX_PROGRESSIVE, IA_FIRST_RUN_DWELL_TIME,
            IA_DWELL_TIME, IA_FIXATION_COUNT, IA_RUN_COUNT,
            IA_REGRESSION_IN, IA_REGRESSION_OUT
        FROM eye_tracking_observations
        WHERE Word_Unique_ID IS NULL AND IA_ID = 1
        ORDER BY Text_ID, Participant_ID
        """,
        con,
    )

    if first_words.empty:
        raise ValueError("No recoverable opening-word AOI observations were found.")

    first_words["Text_ID"] = pd.to_numeric(
        first_words["Text_ID"], errors="raise"
    ).astype(int)
    first_words["IA_ID"] = pd.to_numeric(
        first_words["IA_ID"], errors="raise"
    ).astype(int)

    first_words = first_words.merge(
        aoi_features,
        on=["Text_ID", "IA_ID"],
        how="left",
        validate="many_to_one",
        indicator="_aoi_join",
    )

    if (first_words["_aoi_join"] != "both").any():
        raise ValueError("Some recovered opening-word observations lack AOI surprisal.")
    first_words.drop(columns="_aoi_join", inplace=True)

    first_words["First_Word_Token"] = first_words["LM_Tokens"].astype(str)
    first_words["Word_Length_From_LM_Token"] = first_words[
        "First_Word_Token"
    ].str.len()
    first_words["Recovered_Word_Identity_Method"] = (
        "IA_LABEL matched to canonical passage token sequence"
    )
    first_words["Source_Word_Unique_ID_Remains_Missing"] = 1

    first_words["gaze_duration_eligible_reconstructed"] = (
        (first_words["IA_SKIP"] == 0)
        & (first_words["IA_FIRST_FIX_PROGRESSIVE"] == 1)
        & first_words["IA_FIRST_RUN_DWELL_TIME"].notna()
    ).astype(int)
    fixation_count = pd.to_numeric(
        first_words["IA_FIXATION_COUNT"], errors="coerce"
    )
    first_words["any_fixation"] = pd.Series(
        pd.NA, index=first_words.index, dtype="Int64"
    )
    observed_fixation_count = fixation_count.notna()
    first_words.loc[observed_fixation_count, "any_fixation"] = (
        fixation_count.loc[observed_fixation_count].gt(0).astype(int)
    )

    total_dwell = pd.to_numeric(
        first_words["IA_DWELL_TIME"], errors="coerce"
    )
    first_words["positive_total_dwell_eligible"] = pd.Series(
        pd.NA, index=first_words.index, dtype="Int64"
    )
    observed_total_dwell = total_dwell.notna()
    first_words.loc[observed_total_dwell, "positive_total_dwell_eligible"] = (
        total_dwell.loc[observed_total_dwell].gt(0).astype(int)
    )
    first_words["LM_Target_OOV"] = pd.to_numeric(
        first_words["OOV_Token_Count"], errors="coerce"
    ).gt(0).astype(int)
    first_words["LM_Context_Contains_OOV"] = pd.to_numeric(
        first_words["Context_OOV_Token_Count"], errors="coerce"
    ).gt(0).astype(int)

    first_words.to_csv(FIRST_WORD_OUTPUT, index=False)

    # Validate that these really are 55 passage-initial AOIs with 84 records.
    first_word_group = first_words.groupby("Text_ID").agg(
        observations=("observation_id", "size"),
        participants=("Participant_ID", "nunique"),
        labels=("IA_LABEL", "nunique"),
    ).reset_index()

    first_word_validation = {
        "first_word_observation_rows": int(len(first_words)),
        "first_word_passages": int(first_words["Text_ID"].nunique()),
        "all_55_passages_present": bool(first_words["Text_ID"].nunique() == 55),
        "all_passages_have_84_observations": bool(
            (first_word_group["observations"] == 84).all()
        ),
        "all_passages_have_84_participants": bool(
            (first_word_group["participants"] == 84).all()
        ),
        "recovered_first_word_gaze_eligible_rows": int(
            first_words["gaze_duration_eligible_reconstructed"].sum()
        ),
        "recovered_first_word_fixated_rows": int(first_words["any_fixation"].sum()),
        "recovered_first_word_positive_total_dwell_rows": int(
            first_words["positive_total_dwell_eligible"].sum()
        ),
        "source_word_unique_id_fabricated": False,
        "note": (
            "Supplemental first-word observations are not silently appended "
            "to existing candidate files. First words lack the ordinary "
            "word-level human norm predictors in word_token_predictors.csv; "
            "include them only in analyses whose predictor requirements they meet."
        ),
        "first_word_group_counts": first_word_group.to_dict(orient="records"),
    }

    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(AUDIT_CSV, index=False)

    metadata = {
        "aoi_surprisal_rows": int(len(aoi_features)),
        "aoi_keys_unique": True,
        "candidate_datasets": audit_rows,
        "first_word_recovery": first_word_validation,
        "outputs": {
            **{name: str(path) for name, path in OUTPUT_FILES.items()},
            "first_word_observations": str(FIRST_WORD_OUTPUT),
            "audit_csv": str(AUDIT_CSV),
            "audit_json": str(AUDIT_JSON),
        },
        "methodological_notes": [
            "AOI-level surprisal is joined by Text_ID and IA_ID, not by individual LM token.",
            "Multiword AOI surprisal is retained as a region-level measure and flagged.",
            "OOV target and context contamination are separately flagged.",
            "Original candidate files and the source SQLite database are not modified.",
            "Opening-word observations are recovered in a separate file; no original IDs are fabricated.",
            "First-word observations are not automatically inserted into nested model datasets because their human norm predictors may be unavailable.",
        ],
    }

    AUDIT_JSON.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    con.close()

    print("\n=== AOI SURPRISAL INTEGRATION ===")
    print("AOI-level surprisal records:", len(aoi_features))
    print("Unique AOI keys:", aoi_features[["Text_ID", "IA_ID"]].drop_duplicates().shape[0])

    for row in audit_rows:
        print(f"\n{row['dataset']}")
        print("  Input rows:", row["input_rows"])
        print("  Output rows:", row["output_rows"])
        print("  Matched AOI surprisal rows:", row["rows_with_AOI_surprisal"])
        print("  Multiword AOI rows:", row["multiword_AOI_rows"])
        print("  OOV target rows:", row["OOV_target_rows"])
        print("  OOV context rows:", row["OOV_context_rows"])
        print("  Clean target + context rows:", row["clean_target_and_context_rows"])
        print("  Primary single-token AOI rows:", row["primary_single_token_AOI_rows"])
        print("  Unmatched rows:", row["unmatched_rows"])

    print("\n=== RECOVERED FIRST WORDS ===")
    print("Observation rows:", first_word_validation["first_word_observation_rows"])
    print("Passages:", first_word_validation["first_word_passages"])
    print("Gaze-duration eligible rows:", first_word_validation["recovered_first_word_gaze_eligible_rows"])
    print("Any-fixation rows (among observed counts):", first_word_validation["recovered_first_word_fixated_rows"])
    print("Positive total-dwell rows (among observed durations):", first_word_validation["recovered_first_word_positive_total_dwell_rows"])
    print("Source IDs fabricated:", first_word_validation["source_word_unique_id_fabricated"])

    print("\n=== OUTPUT FILES ===")
    for path in [*OUTPUT_FILES.values(), FIRST_WORD_OUTPUT, AUDIT_CSV, AUDIT_JSON]:
        print(path)
    print("\nIntegration complete. Original source and candidate files were not modified.")


if __name__ == "__main__":
    main()
