"""Build a relational SQLite database from the two PROVO source CSV files.

Run from the repository root:
    python scripts/build_database.py

The script preserves every source row. It does not deduplicate, delete, or
silently correct source records. It creates a new database at database/provo.db.
If that database already exists, use --replace to rebuild it intentionally.
"""

from __future__ import annotations

import argparse
import hashlib
import sqlite3
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "provo"
DB_PATH = ROOT / "database" / "provo.db"
EYE_PATH = RAW_DIR / "Provo_Corpus-Eyetracking_Data.csv"
NORMS_PATH = RAW_DIR / "Provo_Corpus-Predictability_Norms.csv"


def quote_identifier(value: str) -> str:
    """Safely quote a SQLite identifier, including source names with punctuation."""
    return '"' + value.replace('"', '""') + '"'


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_inputs() -> None:
    missing = [path for path in (EYE_PATH, NORMS_PATH) if not path.is_file()]
    if missing:
        formatted = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(
            "Could not find the required PROVO source file(s):\n"
            f"{formatted}\nCheck that both CSV files are in data/raw/provo/."
        )


def load_sources() -> tuple[pd.DataFrame, pd.DataFrame]:
    # These encodings were verified against the uploaded source files.
    eye = pd.read_csv(EYE_PATH, encoding="utf-8-sig", low_memory=False)
    norms = pd.read_csv(NORMS_PATH, encoding="cp1252", low_memory=False)

    required_eye = {"Participant_ID", "RECORDING_SESSION_LABEL", "Text_ID", "Word_Unique_ID"}
    required_norms = {"Text_ID", "Word_Unique_ID", "Word", "Response"}
    absent_eye = sorted(required_eye - set(eye.columns))
    absent_norms = sorted(required_norms - set(norms.columns))
    if absent_eye or absent_norms:
        raise ValueError(
            "Unexpected source-file structure.\n"
            f"Missing eye-tracking columns: {absent_eye}\n"
            f"Missing norms columns: {absent_norms}"
        )
    return eye, norms


def source_sql_type(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series.dtype) or pd.api.types.is_integer_dtype(series.dtype):
        return "INTEGER"
    if pd.api.types.is_float_dtype(series.dtype):
        return "REAL"
    return "TEXT"


def create_source_table(
    connection: sqlite3.Connection,
    table_name: str,
    id_column: str,
    helper_columns: list[tuple[str, str]],
    source: pd.DataFrame,
    foreign_keys: list[str],
) -> None:
    """Create a table retaining all source columns plus internal linkage fields."""
    definitions = [f'{quote_identifier(id_column)} INTEGER PRIMARY KEY']
    for name, sql_type in helper_columns:
        definitions.append(f'{quote_identifier(name)} {sql_type}')
    for column in source.columns:
        definitions.append(f'{quote_identifier(column)} {source_sql_type(source[column])}')
    definitions.extend(foreign_keys)
    sql = f'CREATE TABLE {quote_identifier(table_name)} ({", ".join(definitions)})'
    connection.execute(sql)


def make_token_dimension(eye: pd.DataFrame, norms: pd.DataFrame) -> pd.DataFrame:
    """Create one internal token record per (Text_ID, Word_Unique_ID) source key."""
    keys = ["Text_ID", "Word_Unique_ID"]

    eye_cols = keys + [c for c in ["Word_Number", "Word", "Word_Cleaned"] if c in eye.columns]
    norms_cols = keys + [c for c in ["Word_Number", "Word"] if c in norms.columns]

    eye_tokens = eye.dropna(subset=["Word_Unique_ID"])[eye_cols].drop_duplicates(keys).copy()
    norms_tokens = norms[norms_cols].drop_duplicates(keys).copy()

    # This assertion prevents a source key from silently representing multiple
    # token records within either file.
    if eye_tokens.duplicated(keys).any() or norms_tokens.duplicated(keys).any():
        raise ValueError("A source token key maps to multiple records; review before importing.")

    eye_rename = {
        "Word_Number": "word_number_eye",
        "Word": "word_eye",
        "Word_Cleaned": "word_cleaned_eye",
    }
    norms_rename = {"Word_Number": "word_number_norms", "Word": "word_norms"}
    eye_tokens = eye_tokens.rename(columns=eye_rename)
    norms_tokens = norms_tokens.rename(columns=norms_rename)

    tokens = eye_tokens.merge(norms_tokens, on=keys, how="outer", indicator=True, validate="one_to_one")
    tokens = tokens.sort_values(keys, kind="stable").reset_index(drop=True)
    tokens.insert(0, "word_token_id", range(1, len(tokens) + 1))
    tokens = tokens.rename(columns={"Text_ID": "text_id", "Word_Unique_ID": "source_word_unique_id"})

    tokens["present_in_eye_tracking"] = tokens["_merge"].isin(["both", "left_only"]).astype(int)
    tokens["present_in_norms"] = tokens["_merge"].isin(["both", "right_only"]).astype(int)

    def clean_label(value: object) -> str | None:
        if pd.isna(value):
            return None
        return str(value).strip().casefold()

    eye_labels = tokens.get("word_cleaned_eye", pd.Series(index=tokens.index, dtype="object"))
    norms_labels = tokens.get("word_norms", pd.Series(index=tokens.index, dtype="object"))
    tokens["source_label_agreement"] = [
        None if clean_label(a) is None or clean_label(b) is None else int(clean_label(a) == clean_label(b))
        for a, b in zip(eye_labels, norms_labels)
    ]
    tokens["source_presence"] = tokens["_merge"].map(
        {"both": "both_sources", "left_only": "eye_tracking_only", "right_only": "norms_only"}
    )
    return tokens.drop(columns=["_merge"])


def make_data_dictionary(name: str, frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in frame.columns:
        rows.append(
            {
                "source_table": name,
                "column_name": column,
                "pandas_dtype": str(frame[column].dtype),
                "missing_count": int(frame[column].isna().sum()),
                "missing_percent": round(float(frame[column].isna().mean() * 100), 3),
                "unique_nonmissing": int(frame[column].nunique(dropna=True)),
            }
        )
    return pd.DataFrame(rows)


def insert_frame(
    connection: sqlite3.Connection,
    table_name: str,
    frame: pd.DataFrame,
    chunksize: int = 5000,
) -> None:
    frame.to_sql(table_name, connection, if_exists="append", index=False, chunksize=chunksize)


def build_database(replace: bool = False) -> None:
    require_inputs()
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        if not replace:
            raise FileExistsError(
                f"Database already exists: {DB_PATH}\n"
                "To rebuild it intentionally, run: python scripts/build_database.py --replace"
            )
        DB_PATH.unlink()

    print("Reading source files...")
    eye, norms = load_sources()
    tokens = make_token_dimension(eye, norms)

    # A stable mapping from each source composite key to our internal token ID.
    token_lookup = {
        (int(row.text_id), str(row.source_word_unique_id)): int(row.word_token_id)
        for row in tokens[["text_id", "source_word_unique_id", "word_token_id"]].itertuples(index=False)
    }

    def token_ids_for(frame: pd.DataFrame) -> list[int | None]:
        result: list[int | None] = []
        for text_id, source_id in zip(frame["Text_ID"], frame["Word_Unique_ID"]):
            if pd.isna(source_id):
                result.append(None)
            else:
                result.append(token_lookup.get((int(text_id), str(source_id))))
        return result

    eye_with_ids = eye.copy()
    eye_with_ids.insert(0, "observation_id", range(1, len(eye_with_ids) + 1))
    eye_with_ids.insert(1, "word_token_id", token_ids_for(eye_with_ids))

    norms_with_ids = norms.copy()
    norms_with_ids.insert(0, "response_row_id", range(1, len(norms_with_ids) + 1))
    norms_with_ids.insert(1, "word_token_id", token_ids_for(norms_with_ids))

    if norms_with_ids["word_token_id"].isna().any():
        raise ValueError("Some predictability rows could not be linked to the token dimension.")

    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("PRAGMA foreign_keys = ON")

        # Dimension tables.
        connection.execute(
            "CREATE TABLE participants ("
            "participant_id TEXT PRIMARY KEY, "
            "recording_session_label TEXT NOT NULL UNIQUE)"
        )
        participant_map = (
            eye[["Participant_ID", "RECORDING_SESSION_LABEL"]]
            .drop_duplicates()
            .sort_values("Participant_ID")
        )
        if participant_map["Participant_ID"].duplicated().any():
            raise ValueError("Participant_ID does not map one-to-one to recording session label.")
        if participant_map["RECORDING_SESSION_LABEL"].duplicated().any():
            raise ValueError("Recording session label does not map one-to-one to Participant_ID.")
        insert_frame(
            connection,
            "participants",
            participant_map.rename(
                columns={"Participant_ID": "participant_id", "RECORDING_SESSION_LABEL": "recording_session_label"}
            ),
        )

        connection.execute("CREATE TABLE passages (text_id INTEGER PRIMARY KEY)")
        passage_ids = sorted(set(eye["Text_ID"].astype(int)) | set(norms["Text_ID"].astype(int)))
        insert_frame(connection, "passages", pd.DataFrame({"text_id": passage_ids}))

        # Keep distinct source text variants rather than silently selecting one.
        text_variants = norms[["Text_ID", "Text"]].drop_duplicates().copy()
        text_variants = text_variants.sort_values(["Text_ID", "Text"], kind="stable").reset_index(drop=True)
        text_variants.insert(0, "passage_text_variant_id", range(1, len(text_variants) + 1))
        text_variants = text_variants.rename(columns={"Text_ID": "text_id", "Text": "passage_text"})
        connection.execute(
            "CREATE TABLE passage_text_variants ("
            "passage_text_variant_id INTEGER PRIMARY KEY, "
            "text_id INTEGER NOT NULL REFERENCES passages(text_id), "
            "passage_text TEXT NOT NULL)"
        )
        insert_frame(connection, "passage_text_variants", text_variants)

        connection.execute(
            "CREATE TABLE word_tokens ("
            "word_token_id INTEGER PRIMARY KEY, "
            "text_id INTEGER NOT NULL REFERENCES passages(text_id), "
            "source_word_unique_id TEXT NOT NULL, "
            "word_number_eye REAL, "
            "word_eye TEXT, "
            "word_cleaned_eye TEXT, "
            "word_number_norms INTEGER, "
            "word_norms TEXT, "
            "present_in_eye_tracking INTEGER NOT NULL CHECK(present_in_eye_tracking IN (0,1)), "
            "present_in_norms INTEGER NOT NULL CHECK(present_in_norms IN (0,1)), "
            "source_label_agreement INTEGER CHECK(source_label_agreement IN (0,1) OR source_label_agreement IS NULL), "
            "source_presence TEXT NOT NULL, "
            "UNIQUE(text_id, source_word_unique_id))"
        )
        insert_frame(connection, "word_tokens", tokens)

        # Observation tables retain the original source columns and every source row.
        eye_fk = [
            'FOREIGN KEY ("Participant_ID") REFERENCES participants(participant_id)',
            'FOREIGN KEY ("Text_ID") REFERENCES passages(text_id)',
            'FOREIGN KEY (word_token_id) REFERENCES word_tokens(word_token_id)',
        ]
        norms_fk = [
            'FOREIGN KEY ("Text_ID") REFERENCES passages(text_id)',
            'FOREIGN KEY (word_token_id) REFERENCES word_tokens(word_token_id)',
        ]
        create_source_table(
            connection,
            "eye_tracking_observations",
            "observation_id",
            [("word_token_id", "INTEGER")],
            eye,
            eye_fk,
        )
        create_source_table(
            connection,
            "predictability_responses",
            "response_row_id",
            [("word_token_id", "INTEGER")],
            norms,
            norms_fk,
        )
        insert_frame(connection, "eye_tracking_observations", eye_with_ids)
        insert_frame(connection, "predictability_responses", norms_with_ids)

        # Indexes speed up common joins and filters.
        connection.executescript(
            "CREATE INDEX idx_eye_participant ON eye_tracking_observations(Participant_ID);"
            "CREATE INDEX idx_eye_text_word ON eye_tracking_observations(Text_ID, Word_Number);"
            "CREATE INDEX idx_eye_token ON eye_tracking_observations(word_token_id);"
            "CREATE INDEX idx_norm_token ON predictability_responses(word_token_id);"
            "CREATE INDEX idx_norm_response ON predictability_responses(Response);"
            "CREATE INDEX idx_token_text ON word_tokens(text_id);"
        )

        # Store source-file fingerprints and a reproducible column-level dictionary.
        connection.execute(
            "CREATE TABLE source_file_metadata ("
            "source_file TEXT PRIMARY KEY, encoding TEXT NOT NULL, row_count INTEGER NOT NULL, "
            "column_count INTEGER NOT NULL, sha256 TEXT NOT NULL)"
        )
        metadata = [
            (EYE_PATH.name, "utf-8-sig", len(eye), len(eye.columns), sha256_file(EYE_PATH)),
            (NORMS_PATH.name, "cp1252", len(norms), len(norms.columns), sha256_file(NORMS_PATH)),
        ]
        connection.executemany(
            "INSERT INTO source_file_metadata VALUES (?, ?, ?, ?, ?)", metadata
        )
        dictionary = pd.concat(
            [make_data_dictionary("eye_tracking_observations", eye),
             make_data_dictionary("predictability_responses", norms)],
            ignore_index=True,
        )
        dictionary.to_sql("data_dictionary", connection, if_exists="replace", index=False)

        # Compact quality flags make important source issues discoverable in SQL.
        connection.execute(
            "CREATE TABLE data_quality_flags ("
            "flag_name TEXT PRIMARY KEY, affected_rows INTEGER NOT NULL, details TEXT NOT NULL)"
        )
        flags = [
            ("eye_missing_word_unique_id", int(eye["Word_Unique_ID"].isna().sum()), "Source observation has no Word_Unique_ID; retained with NULL word_token_id."),
            ("eye_exact_duplicate_rows", int(eye.duplicated().sum()), "Exact duplicate source rows; retained unchanged."),
            ("norms_missing_response", int(norms["Response"].isna().sum()), "Response is missing in source; row retained."),
            ("norms_exact_duplicate_rows", int(norms.duplicated().sum()), "Exact duplicate source rows; retained unchanged."),
            ("tokens_only_eye_source", int((tokens["source_presence"] == "eye_tracking_only").sum()), "Token key appears only in eye-tracking source."),
            ("tokens_only_norms_source", int((tokens["source_presence"] == "norms_only").sum()), "Token key appears only in norms source."),
            ("token_source_label_disagreements", int(tokens["source_label_agreement"].eq(0).sum()), "Word_Cleaned from eye source differs from Word in norms; preserved for review."),
            ("passage_text_ids_with_multiple_variants", int((text_variants.groupby("text_id").size() > 1).sum()), "More than one exact passage-text variant exists for a Text_ID; all variants retained."),
        ]
        connection.executemany("INSERT INTO data_quality_flags VALUES (?, ?, ?)", flags)

        connection.commit()

        fk_issues = connection.execute("PRAGMA foreign_key_check").fetchall()
        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
        if fk_issues:
            raise RuntimeError(f"Foreign-key check failed: {fk_issues[:10]}")
        if integrity != "ok":
            raise RuntimeError(f"SQLite integrity check failed: {integrity}")

        counts = {
            table: connection.execute(f"SELECT COUNT(*) FROM {quote_identifier(table)}").fetchone()[0]
            for table in [
                "participants", "passages", "passage_text_variants", "word_tokens",
                "eye_tracking_observations", "predictability_responses", "data_dictionary",
            ]
        }

    print("\nPROVO SQLITE DATABASE CREATED SUCCESSFULLY")
    print("=========================================")
    print(f"Database: {DB_PATH}")
    for table, count in counts.items():
        print(f"{table}: {count:,} rows")
    print("Foreign-key check: passed")
    print("SQLite integrity check: passed")
    print("Source rows were preserved; no records were deduplicated or deleted.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replace", action="store_true",
        help="Replace an existing database/provo.db after rebuilding from source CSVs.",
    )
    args = parser.parse_args()
    build_database(replace=args.replace)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"DATABASE BUILD FAILED: {exc}", file=sys.stderr)
        raise
