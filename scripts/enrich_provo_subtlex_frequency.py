import csv
import hashlib
import json
import math
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd

from project_paths import PROJECT_ROOT

ROOT = PROJECT_ROOT

SOURCE = ROOT / "data/raw/external/subtlex_us/SUBTLEXus74286wordstextversion.txt"
TOKENS = ROOT / "data/processed/provo_lm_token_surprisal_interpolated.csv"

OUTPUT = ROOT / "data/processed/provo_lm_token_frequency_subtlex.csv"
UNMATCHED = ROOT / "reports/results/provo_subtlex_unmatched_token_types.csv"
SUMMARY = ROOT / "reports/results/provo_subtlex_frequency_coverage.json"
COLLISIONS = ROOT / "reports/results/provo_subtlex_casefold_collisions.csv"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():

    for path in [SOURCE, TOKENS]:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    report_dir = ROOT / "reports/results"
    report_dir.mkdir(parents=True, exist_ok=True)

    print("=== 1. LOADING SUBTLEX-US ===")

    freq = pd.read_csv(
        SOURCE,
        sep="\t",
        encoding="utf-8-sig",
        dtype={"Word": str},
        low_memory=False
    )

    expected = [
        "Word", "FREQcount", "CDcount", "FREQlow",
        "Cdlow", "SUBTLWF", "Lg10WF", "SUBTLCD", "Lg10CD"
    ]

    missing = set(expected) - set(freq.columns)
    if missing:
        raise ValueError(f"Missing SUBTLEX columns: {missing}")

    freq["Word"] = freq["Word"].astype("string").str.strip()
    freq["_lookup_key"] = freq["Word"].str.casefold()

    numeric_columns = [
        "FREQcount", "CDcount", "FREQlow", "Cdlow",
        "SUBTLWF", "Lg10WF", "SUBTLCD", "Lg10CD"
    ]

    for col in numeric_columns:
        freq[col] = pd.to_numeric(freq[col], errors="coerce")

    if freq[numeric_columns].isna().any().any():
        raise ValueError("Missing or invalid numeric values in SUBTLEX.")

    # Never silently combine two source entries that differ only by case.
    duplicate_keys = freq[
        freq["_lookup_key"].duplicated(keep=False)
    ].sort_values("_lookup_key")

    if not duplicate_keys.empty:
        duplicate_keys.to_csv(COLLISIONS, index=False)
        raise ValueError(
            "Case-insensitive duplicate entries found in SUBTLEX. "
            f"Inspect {COLLISIONS} before proceeding."
        )

    if (freq["FREQlow"] > freq["FREQcount"]).any():
        raise ValueError("FREQlow exceeds FREQcount.")

    if (freq["Cdlow"] > freq["CDcount"]).any():
        raise ValueError("Cdlow exceeds CDcount.")

    print("Source entries:", len(freq))
    print("Source columns:", list(freq.columns))
    print("Case-insensitive duplicate entries:", len(duplicate_keys))

    print("\n=== 2. LOADING PROVO TOKENS ===")

    tokens = pd.read_csv(TOKENS, low_memory=False)

    required = {"Text_ID", "LM_Token_Position", "LM_Token"}
    missing = required - set(tokens.columns)

    if missing:
        raise ValueError(f"Missing PROVO columns: {missing}")

    if tokens["LM_Token"].isna().any():
        raise ValueError("PROVO contains missing LM_Token values.")

    tokens["_lookup_key"] = (
        tokens["LM_Token"].astype(str).str.strip().str.casefold()
    )

    # Keep both the official SUBTLEX values and lowercase-specific counts.
    frequency_columns = [
        "Word", "FREQcount", "CDcount", "FREQlow", "Cdlow",
        "SUBTLWF", "Lg10WF", "SUBTLCD", "Lg10CD"
    ]

    lookup = freq[["_lookup_key"] + frequency_columns].copy()

    lookup = lookup.rename(columns={
        "Word": "SUBTLEX_Word",
        "FREQcount": "SUBTLEX_FREQcount",
        "CDcount": "SUBTLEX_CDcount",
        "FREQlow": "SUBTLEX_FREQlow",
        "Cdlow": "SUBTLEX_Cdlow",
        "SUBTLWF": "SUBTLEX_SUBTLWF",
        "Lg10WF": "SUBTLEX_Lg10WF",
        "SUBTLCD": "SUBTLEX_SUBTLCD",
        "Lg10CD": "SUBTLEX_Lg10CD"
    })

    print("PROVO token rows:", len(tokens))
    print("Unique PROVO token types:", tokens["LM_Token"].nunique())

    print("\n=== 3. MATCHING WORD FORMS ===")

    enriched = tokens.merge(
        lookup,
        on="_lookup_key",
        how="left",
        validate="many_to_one",
        indicator=True
    )

    enriched["SUBTLEX_Matched"] = enriched["_merge"].eq("both")
    enriched["SUBTLEX_Match_Status"] = enriched[
        "SUBTLEX_Matched"
    ].map({
        True: "matched",
        False: "not_found_in_SUBTLEX"
    })

    # Derived lowercase-frequency measures.
    enriched["SUBTLEX_Lg10FREQlow"] = enriched[
        "SUBTLEX_FREQlow"
    ].map(
        lambda x: math.log10(x + 1) if pd.notna(x) else float("nan")
    )

    enriched["SUBTLEX_Lowercase_Frequency_Share"] = (
        enriched["SUBTLEX_FREQlow"] /
        enriched["SUBTLEX_FREQcount"]
    )

    enriched["SUBTLEX_Lowercase_Document_Share"] = (
        enriched["SUBTLEX_Cdlow"] /
        enriched["SUBTLEX_CDcount"]
    )

    enriched.drop(columns=["_merge", "_lookup_key"], inplace=True)

    # Count occurrences per unique lexical type.
    type_report = (
        enriched.groupby("LM_Token", dropna=False)
        .agg(
            PROVO_Occurrences=("LM_Token", "size"),
            SUBTLEX_Matched=("SUBTLEX_Matched", "max"),
            SUBTLEX_Match_Status=("SUBTLEX_Match_Status", "first"),
            SUBTLEX_Word=("SUBTLEX_Word", "first"),
            SUBTLEX_FREQcount=("SUBTLEX_FREQcount", "first"),
            SUBTLEX_FREQlow=("SUBTLEX_FREQlow", "first"),
            SUBTLEX_SUBTLWF=("SUBTLEX_SUBTLWF", "first"),
            SUBTLEX_Lg10WF=("SUBTLEX_Lg10WF", "first"),
            SUBTLEX_SUBTLCD=("SUBTLEX_SUBTLCD", "first"),
            SUBTLEX_Lg10CD=("SUBTLEX_Lg10CD", "first"),
            SUBTLEX_Lg10FREQlow=("SUBTLEX_Lg10FREQlow", "first"),
            Is_OOV=("Is_OOV", "max") if "Is_OOV" in enriched.columns
            else ("LM_Token", lambda x: None)
        )
        .reset_index()
    )

    unmatched = type_report.loc[
        ~type_report["SUBTLEX_Matched"]
    ].copy()

    # Missing frequency remains missing. It is never replaced with zero.
    enriched.to_csv(OUTPUT, index=False, encoding="utf-8")
    unmatched.to_csv(UNMATCHED, index=False, encoding="utf-8")

    total_rows = len(enriched)
    matched_rows = int(enriched["SUBTLEX_Matched"].sum())
    total_types = enriched["LM_Token"].nunique()
    matched_types = int(type_report["SUBTLEX_Matched"].sum())

    summary = {
        "source": "SUBTLEX-US",
        "reference": (
            "Brysbaert, M., & New, B. (2009). Moving beyond Kucera "
            "and Francis: A critical evaluation of current word "
            "frequency norms and the introduction of a new and "
            "improved word frequency measure for American English. "
            "Behavior Research Methods, 41(4), 977–990."
        ),
        "official_source": (
            "https://www.ugent.be/pp/experimentele-psychologie/en/"
            "research/documents/subtlexus/overview.htm"
        ),
        "source_file": str(SOURCE.relative_to(ROOT)),
        "source_file_sha256": sha256_file(SOURCE),
        "matching_method": "Case-insensitive exact surface-form matching",
        "primary_frequency_candidate": "SUBTLEX_Lg10WF",
        "additional_measures_retained": [
            "SUBTLEX_SUBTLWF",
            "SUBTLEX_FREQcount",
            "SUBTLEX_FREQlow",
            "SUBTLEX_Lg10FREQlow",
            "SUBTLEX_SUBTLCD",
            "SUBTLEX_Lg10CD",
            "SUBTLEX_Lowercase_Frequency_Share"
        ],
        "source_entry_count": len(freq),
        "provo_token_rows": total_rows,
        "matched_token_rows": matched_rows,
        "token_row_coverage_percent": round(
            100 * matched_rows / total_rows, 3
        ),
        "unique_provo_types": total_types,
        "matched_provo_types": matched_types,
        "type_coverage_percent": round(
            100 * matched_types / total_types, 3
        ),
        "unmatched_type_count": len(unmatched),
        "missing_frequencies_replaced_with_zero": False,
        "created_utc": datetime.now(timezone.utc).isoformat()
    }

    SUMMARY.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n=== 4. FREQUENCY COVERAGE ===")
    print("Matched token rows:", matched_rows, "/", total_rows)
    print("Token-row coverage:", summary["token_row_coverage_percent"], "%")
    print("Matched word types:", matched_types, "/", total_types)
    print("Unique-type coverage:", summary["type_coverage_percent"], "%")
    print("Unmatched types:", len(unmatched))

    print("\n=== UNMATCHED WORD TYPES ===")
    if unmatched.empty:
        print("None")
    else:
        print(
            unmatched[
                ["LM_Token", "PROVO_Occurrences", "SUBTLEX_Match_Status"]
            ].head(30).to_string(index=False)
        )

    print("\n=== OUTPUT FILES ===")
    print(OUTPUT)
    print(UNMATCHED)
    print(SUMMARY)
    print("\nSUBTLEX frequency integration complete.")


if __name__ == "__main__":
    main()
