#!/usr/bin/env python3
"""Integrate exact-match SUBTLEX-US frequency measures into PROVO observations.

Primary frequency candidate: SUBTLEX_Lg10CD.
Alternative: SUBTLEX_Lg10WF.

Only single-token AOIs receive a frequency value. Multiword AOIs, numeric /
symbolic AOIs, and unmatched SUBTLEX forms remain missing. All participant
observation rows are preserved. No source database or input dataset is changed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports" / "results"

FREQUENCY_FILE = DATA / "provo_lm_token_frequency_subtlex.csv"

INPUTS = {
    "gaze_duration": DATA / "gaze_duration_candidates_with_lm_surprisal.csv",
    "fixation_probability": DATA / "fixation_probability_candidates_with_lm_surprisal.csv",
    "positive_total_dwell": DATA / "positive_total_dwell_candidates_with_lm_surprisal.csv",
}

OUTPUTS = {
    name: DATA / f"{name}_candidates_with_lm_surprisal_frequency.csv"
    for name in INPUTS
}

AUDIT = REPORTS / "provo_frequency_integration_audit.csv"
METADATA = REPORTS / "provo_frequency_integration_metadata.json"

FREQ_COLS = [
    "SUBTLEX_Word",
    "SUBTLEX_FREQcount",
    "SUBTLEX_CDcount",
    "SUBTLEX_FREQlow",
    "SUBTLEX_Cdlow",
    "SUBTLEX_SUBTLWF",
    "SUBTLEX_Lg10WF",
    "SUBTLEX_SUBTLCD",
    "SUBTLEX_Lg10CD",
    "SUBTLEX_Lg10FREQlow",
    "SUBTLEX_Lowercase_Frequency_Share",
    "SUBTLEX_Lowercase_Document_Share",
    "SUBTLEX_Matched",
    "SUBTLEX_Match_Status",
]


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")


def bool_series(series: pd.Series) -> pd.Series:
    """Parse boolean columns read from CSV without treating 'False' as True."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return (
        series.astype("string").str.strip().str.lower()
        .isin({"true", "1", "yes", "y"})
    )


def add_join_keys(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    required = {"Text_ID", "IA_ID"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{label} lacks join columns: {sorted(missing)}")

    out = frame.copy()
    out["_text_key"] = pd.to_numeric(out["Text_ID"], errors="coerce")
    out["_ia_key"] = pd.to_numeric(out["IA_ID"], errors="coerce")

    invalid = out[["_text_key", "_ia_key"]].isna().any(axis=1)
    if invalid.any():
        raise ValueError(
            f"{label} has {int(invalid.sum())} invalid Text_ID/IA_ID keys."
        )

    out["_text_key"] = out["_text_key"].astype("int64")
    out["_ia_key"] = out["_ia_key"].astype("int64")
    return out


def build_aoi_frequency(token_df: pd.DataFrame) -> pd.DataFrame:
    token_df = add_join_keys(token_df, "Token-frequency input")

    required = {
        "LM_Token", "LM_Token_Position", "SUBTLEX_Matched",
        "SUBTLEX_Match_Status", "SUBTLEX_Lg10CD", "SUBTLEX_Lg10WF",
    }
    missing = required - set(token_df.columns)
    if missing:
        raise ValueError(
            f"Token-frequency input lacks columns: {sorted(missing)}"
        )

    token_df["_matched"] = bool_series(token_df["SUBTLEX_Matched"])

    rows: list[dict[str, Any]] = []

    for (text_id, ia_id), group in token_df.groupby(
        ["_text_key", "_ia_key"], sort=True
    ):
        group = group.sort_values("LM_Token_Position")
        n_tokens = len(group)
        is_single = n_tokens == 1

        # Frequency is not assigned to a multiword AOI.
        if is_single:
            token = group.iloc[0]
            matched = bool(token["_matched"])
            values = {
                col: token[col] if col in group.columns else pd.NA
                for col in FREQ_COLS
            }
            status = str(token["SUBTLEX_Match_Status"])
            token_text = str(token["LM_Token"])
        else:
            matched = False
            values = {col: pd.NA for col in FREQ_COLS}
            status = "multiword_aoi_not_assigned"
            token_text = " ".join(group["LM_Token"].astype(str))

        oov_count = (
            int(bool_series(group["Is_OOV"]).sum())
            if "Is_OOV" in group.columns else pd.NA
        )

        context_columns = [
            c for c in [
                "Previous_Token_Is_OOV",
                "Previous_Two_Tokens_Contain_OOV",
                "Bigram_Context_Contains_OOV",
                "Trigram_Context_Contains_OOV",
            ] if c in group.columns
        ]
        if context_columns:
            context_oov_count = int(
                group[context_columns].apply(bool_series).any(axis=1).sum()
            )
        else:
            context_oov_count = pd.NA

        rows.append({
            "_text_key": int(text_id),
            "_ia_key": int(ia_id),
            "Frequency_LM_Tokens": token_text,
            "Frequency_Number_of_LM_Tokens": n_tokens,
            "Frequency_Is_Single_Token_AOI": is_single,
            "Frequency_OOV_Token_Count": oov_count,
            "Frequency_Context_OOV_Token_Count": context_oov_count,
            **values,
            "Frequency_AOI_Match_Status": (
                status if is_single else "multiword_aoi_not_assigned"
            ),
        })

    result = pd.DataFrame(rows)
    if result.duplicated(["_text_key", "_ia_key"]).any():
        raise AssertionError("Duplicate AOI keys in frequency lookup.")
    return result


def enrich_one(
    name: str,
    input_path: Path,
    output_path: Path,
    aoi_frequency: pd.DataFrame,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    source = pd.read_csv(input_path, low_memory=False)

    if "observation_id" not in source.columns:
        raise ValueError(f"{input_path.name} lacks observation_id.")
    if source["observation_id"].duplicated().any():
        raise ValueError(f"{input_path.name} has duplicate observation_id.")

    source = add_join_keys(source, input_path.name)
    original_ids = source["observation_id"].reset_index(drop=True).copy()
    original_rows = len(source)

    join_columns = [
        c for c in aoi_frequency.columns
        if c not in {"_text_key", "_ia_key"}
    ]
    # Make the script safe to rerun if frequency columns already exist.
    source = source.drop(
        columns=[c for c in join_columns if c in source.columns],
        errors="ignore",
    )

    merged = source.merge(
        aoi_frequency,
        on=["_text_key", "_ia_key"],
        how="left",
        validate="many_to_one",
        indicator="_freq_join",
        sort=False,
    )

    if len(merged) != original_rows:
        raise AssertionError(
            f"{name}: row count changed ({original_rows} -> {len(merged)})."
        )
    if not merged["observation_id"].reset_index(drop=True).equals(original_ids):
        raise AssertionError(f"{name}: observation identity/order changed.")

    no_token_record = merged["_freq_join"].eq("left_only")
    merged.loc[
        no_token_record, "Frequency_AOI_Match_Status"
    ] = "no_lm_token_record_numeric_or_nonlexical"

    # Primary analysis eligibility: exact SUBTLEX match + single-token AOI.
    single_token = merged["Frequency_Is_Single_Token_AOI"].map(
        lambda value: value is True or str(value).lower() == "true"
    )
    subtlex_matched = bool_series(
        merged["SUBTLEX_Matched"].fillna(False)
    )
    has_primary_measure = pd.to_numeric(
        merged["SUBTLEX_Lg10CD"], errors="coerce"
    ).notna()

    merged["SUBTLEX_Frequency_Eligible"] = (
        single_token & subtlex_matched & has_primary_measure
    )

    merged["SUBTLEX_Frequency_Analysis_Status"] = (
        merged["Frequency_AOI_Match_Status"].fillna(
            "no_lm_token_record_numeric_or_nonlexical"
        )
    )

    # Do not let helper columns leak into the deliverable.
    merged = merged.drop(
        columns=["_text_key", "_ia_key", "_freq_join"]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_path, index=False, encoding="utf-8")

    status_counts = (
        merged["SUBTLEX_Frequency_Analysis_Status"]
        .value_counts(dropna=False)
        .to_dict()
    )

    multiword_rows = int(
        merged["Frequency_AOI_Match_Status"]
        .eq("multiword_aoi_not_assigned").sum()
    )
    eligible_rows = int(merged["SUBTLEX_Frequency_Eligible"].sum())

    result = {
        "dataset": name,
        "input_file": str(input_path.relative_to(ROOT)),
        "output_file": str(output_path.relative_to(ROOT)),
        "input_rows": original_rows,
        "output_rows": len(merged),
        "rows_with_primary_frequency": eligible_rows,
        "rows_without_primary_frequency": original_rows - eligible_rows,
        "participant_rows_in_multiword_aois": multiword_rows,
        "rows_without_lm_token_record": int(no_token_record.sum()),
        "primary_frequency_measure": "SUBTLEX_Lg10CD",
        "alternative_frequency_measure": "SUBTLEX_Lg10WF",
        "rows_with_frequency_and_surprisal": (
            int((
                merged["SUBTLEX_Frequency_Eligible"]
                & pd.to_numeric(
                    merged["Interpolated_AOI_Surprisal_Bits"],
                    errors="coerce"
                ).notna()
            ).sum())
            if "Interpolated_AOI_Surprisal_Bits" in merged.columns
            else None
        ),
        "status_counts": {str(k): int(v) for k, v in status_counts.items()},
    }

    audit = [
        {
            "dataset": name,
            "status": str(status),
            "participant_observation_rows": int(count),
        }
        for status, count in status_counts.items()
    ]
    return result, audit


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    require_file(FREQUENCY_FILE)
    for path in INPUTS.values():
        require_file(path)

    print("=== LOADING TOKEN-LEVEL SUBTLEX MATCHES ===")
    token_df = pd.read_csv(FREQUENCY_FILE, low_memory=False)
    print("Token-level rows:", len(token_df))
    print("Unique LM token types:", token_df["LM_Token"].nunique())

    aoi_frequency = build_aoi_frequency(token_df)
    single_keys = int(aoi_frequency["Frequency_Is_Single_Token_AOI"].sum())
    multi_keys = len(aoi_frequency) - single_keys

    print("Unique AOI frequency keys:", len(aoi_frequency))
    print("Single-token AOI keys:", single_keys)
    print("Multi-token AOI keys:", multi_keys)

    results = []
    audit_rows = []

    for name, input_path in INPUTS.items():
        result, audit = enrich_one(
            name, input_path, OUTPUTS[name], aoi_frequency
        )
        results.append(result)
        audit_rows.extend(audit)

        print(f"\n=== {name.upper()} ===")
        for key in [
            "input_rows",
            "output_rows",
            "rows_with_primary_frequency",
            "rows_without_primary_frequency",
            "participant_rows_in_multiword_aois",
            "rows_without_lm_token_record",
            "rows_with_frequency_and_surprisal",
        ]:
            print(f"{key}: {result[key]}")
        print("Frequency statuses:", result["status_counts"])

    pd.DataFrame(audit_rows).to_csv(AUDIT, index=False, encoding="utf-8")

    metadata = {
        "primary_frequency_candidate": "SUBTLEX_Lg10CD",
        "alternative_frequency_candidate": "SUBTLEX_Lg10WF",
        "exact_surface_form_matching": True,
        "multiword_aoi_frequency_assigned": False,
        "unmatched_frequency_replaced_with_zero": False,
        "all_input_observation_rows_preserved": True,
        "unique_aoi_keys": int(len(aoi_frequency)),
        "single_token_aoi_keys": single_keys,
        "multi_token_aoi_keys": multi_keys,
        "dataset_results": results,
        "audit_file": str(AUDIT.relative_to(ROOT)),
        "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    METADATA.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n=== OUTPUT FILES ===")
    for path in OUTPUTS.values():
        print(path)
    print(AUDIT)
    print(METADATA)
    print("\nSUBTLEX participant-level integration complete.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise
