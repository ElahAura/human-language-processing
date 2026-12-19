#!/usr/bin/env python3
"""Diagnose candidate observation keys that lack AOI-level surprisal.

Read-only: does not modify the SQLite database or any existing candidate file.
Creates a report listing the exact Text_ID + IA_ID keys responsible for failed
joins and checks whether those keys exist in the alignment/token-level files.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from project_paths import PROJECT_ROOT

ROOT = PROJECT_ROOT
DB_PATH = ROOT / "database" / "provo.db"
DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "results"

AOI_PATH = DATA_DIR / "provo_aoi_surprisal_interpolated.csv"
ALIGNMENT_PATH = DATA_DIR / "provo_lm_aoi_alignment.csv"
TOKEN_SURPRISAL_PATH = DATA_DIR / "provo_lm_token_surprisal_interpolated.csv"

CANDIDATE_FILES = {
    "gaze_duration": DATA_DIR / "gaze_duration_candidates.csv",
    "fixation_probability": DATA_DIR / "fixation_probability_candidates.csv",
    "positive_total_dwell": DATA_DIR / "positive_total_dwell_candidates.csv",
}

OUTPUT_PATH = REPORT_DIR / "provo_missing_aoi_surprisal_keys.csv"


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")


def numeric_key_columns(df: pd.DataFrame, label: str) -> pd.DataFrame:
    df = df.copy()
    for col in ("Text_ID", "IA_ID"):
        if col not in df.columns:
            raise ValueError(f"{label} is missing required column {col!r}")
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    return df


def read_key_set(path: Path, label: str) -> set[tuple[int, int]]:
    if not path.exists():
        print(f"{label}: file not found ({path.name})")
        return set()
    frame = pd.read_csv(path, usecols=lambda c: c in {"Text_ID", "IA_ID"})
    frame = numeric_key_columns(frame, label).dropna(subset=["Text_ID", "IA_ID"])
    return set(zip(frame["Text_ID"].astype(int), frame["IA_ID"].astype(int)))


def main() -> None:
    require_file(DB_PATH)
    require_file(AOI_PATH)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    aoi = pd.read_csv(AOI_PATH)
    aoi = numeric_key_columns(aoi, "AOI surprisal file")
    aoi = aoi.dropna(subset=["Text_ID", "IA_ID"])
    aoi_keys = set(zip(aoi["Text_ID"].astype(int), aoi["IA_ID"].astype(int)))

    alignment_keys = read_key_set(ALIGNMENT_PATH, "AOI alignment file")
    token_keys = read_key_set(TOKEN_SURPRISAL_PATH, "Token surprisal file")

    con = sqlite3.connect(f"{DB_PATH.resolve().as_uri()}?mode=ro", uri=True)
    observation_map = pd.read_sql_query(
        """
        SELECT
            observation_id, word_token_id, Participant_ID,
            Text_ID, IA_ID, IA_LABEL, Word_Unique_ID,
            Word_Number, Word, Word_Cleaned
        FROM eye_tracking_observations
        """,
        con,
    )
    con.close()

    observation_map["Text_ID"] = pd.to_numeric(
        observation_map["Text_ID"], errors="coerce"
    ).astype("Int64")
    observation_map["IA_ID"] = pd.to_numeric(
        observation_map["IA_ID"], errors="coerce"
    ).astype("Int64")

    if observation_map["observation_id"].duplicated().any():
        raise ValueError("observation_id is not unique in the SQLite source table")

    report_rows: list[dict] = []
    summaries: list[dict] = []
    all_missing_pairs: set[tuple[int, int]] = set()

    for dataset_name, path in CANDIDATE_FILES.items():
        require_file(path)
        candidates = pd.read_csv(
            path,
            usecols=lambda c: c in {"observation_id", "Text_ID"},
        )
        candidates["Text_ID"] = pd.to_numeric(
            candidates["Text_ID"], errors="coerce"
        ).astype("Int64")

        joined = candidates.merge(
            observation_map,
            on="observation_id",
            how="left",
            suffixes=("_candidate", "_db"),
            validate="one_to_one",
            indicator=True,
        )
        if (joined["_merge"] != "both").any():
            raise ValueError(f"{dataset_name}: some candidate rows lack a raw observation")

        if "Text_ID_db" in joined.columns:
            bad_text = joined["Text_ID_candidate"] != joined["Text_ID_db"]
            if bad_text.fillna(True).any():
                raise ValueError(f"{dataset_name}: candidate Text_ID disagrees with source DB")

        joined["Text_ID"] = joined["Text_ID_db"]
        valid = joined.dropna(subset=["Text_ID", "IA_ID"]).copy()
        valid["Text_ID"] = valid["Text_ID"].astype(int)
        valid["IA_ID"] = valid["IA_ID"].astype(int)

        candidate_keys = set(zip(valid["Text_ID"], valid["IA_ID"]))
        missing_keys = candidate_keys - aoi_keys
        all_missing_pairs.update(missing_keys)
        missing_rows = valid[
            valid.apply(lambda r: (r["Text_ID"], r["IA_ID"]) in missing_keys, axis=1)
        ]

        summaries.append({
            "dataset": dataset_name,
            "candidate_rows": int(len(candidates)),
            "unique_candidate_AOI_keys": int(len(candidate_keys)),
            "AOI_keys_missing_from_surprisal": int(len(missing_keys)),
            "candidate_rows_missing_surprisal": int(len(missing_rows)),
        })

        for text_id, ia_id in sorted(missing_keys):
            rows = valid[(valid["Text_ID"] == text_id) & (valid["IA_ID"] == ia_id)]
            raw = observation_map[
                (observation_map["Text_ID"] == text_id)
                & (observation_map["IA_ID"] == ia_id)
            ]
            labels = sorted({str(x) for x in raw["IA_LABEL"].dropna().unique()})
            words = sorted({str(x) for x in raw["Word"].dropna().unique()})
            clean_words = sorted({str(x) for x in raw["Word_Cleaned"].dropna().unique()})
            uids = sorted({str(x) for x in raw["Word_Unique_ID"].dropna().unique()})
            word_numbers = sorted({float(x) for x in pd.to_numeric(raw["Word_Number"], errors="coerce").dropna().unique()})

            report_rows.append({
                "dataset": dataset_name,
                "Text_ID": text_id,
                "IA_ID": ia_id,
                "candidate_rows": int(len(rows)),
                "candidate_participants": int(rows["Participant_ID"].nunique()),
                "raw_observation_rows": int(len(raw)),
                "raw_participants": int(raw["Participant_ID"].nunique()),
                "raw_IA_LABEL_values": " || ".join(labels),
                "raw_Word_values": " || ".join(words),
                "raw_Word_Cleaned_values": " || ".join(clean_words),
                "raw_Word_Unique_ID_values": " || ".join(uids),
                "raw_Word_Number_values": " || ".join(map(str, word_numbers)),
                "key_in_AOI_alignment_file": (text_id, ia_id) in alignment_keys,
                "key_in_token_surprisal_file": (text_id, ia_id) in token_keys,
                "key_in_AOI_surprisal_file": (text_id, ia_id) in aoi_keys,
            })

    # Deduplicate report rows across candidate outcome datasets while preserving
    # per-dataset counts in a separate report row.
    report_df = pd.DataFrame(report_rows)
    if not report_df.empty:
        report_df = report_df.drop_duplicates(
            subset=["dataset", "Text_ID", "IA_ID"]
        )
        report_df.to_csv(OUTPUT_PATH, index=False)
    else:
        pd.DataFrame(columns=[
            "dataset", "Text_ID", "IA_ID", "candidate_rows",
            "raw_observation_rows", "raw_IA_LABEL_values",
            "key_in_AOI_alignment_file", "key_in_token_surprisal_file",
            "key_in_AOI_surprisal_file",
        ]).to_csv(OUTPUT_PATH, index=False)

    print("\n=== CANDIDATE-TO-AOI KEY DIAGNOSTIC ===")
    print("AOI surprisal keys:", len(aoi_keys))
    print("Keys in alignment file:", len(alignment_keys))
    print("Keys in token surprisal file:", len(token_keys))

    print("\n=== DATASET SUMMARY ===")
    for row in summaries:
        print(row)

    print("\n=== MISSING KEYS ===")
    if report_df.empty:
        print("No missing AOI keys found.")
    else:
        for row in report_df.to_dict(orient="records"):
            print(row)

    print("\nReport written to:", OUTPUT_PATH)
    print("No source or candidate data were modified.")


if __name__ == "__main__":
    main()
