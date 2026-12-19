#!/usr/bin/env python3
"""
Cross-tabulate PROVO inflectional and semantic predictor coverage by
grammatical category and content/function status.

Read-only with respect to database/provo.db.

Run from repository root:
    python scripts/audit_predictor_coverage_by_pos.py
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pandas as pd


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    db_path = root / "database" / "provo.db"
    results_dir = root / "reports" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / "predictor_coverage_by_pos.txt"

    if not db_path.exists():
        print(f"ERROR: Database not found: {db_path}", file=sys.stderr)
        return 1

    query = """
        SELECT
            word_token_id,
            MAX(Word_POS) AS Word_POS,
            MAX(Word_Content_Or_Function) AS Word_Content_Or_Function,
            MAX(Word_Length) AS Word_Length,
            MAX(InflectionMatchModel) AS InflectionMatchModel,
            MAX(LSA_Response_Match_Score) AS LSA_Response_Match_Score,
            MAX(LSA_Context_Score) AS LSA_Context_Score
        FROM eye_tracking_observations
        WHERE word_token_id IS NOT NULL
        GROUP BY word_token_id
        ORDER BY word_token_id;
    """

    try:
        with sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True) as conn:
            tokens = pd.read_sql_query(query, conn)
    except (sqlite3.Error, pd.errors.DatabaseError) as exc:
        print(f"Database error: {exc}", file=sys.stderr)
        return 1

    if tokens.empty:
        print("ERROR: No linked word tokens found.", file=sys.stderr)
        return 1

    tokens["Inflection_available"] = tokens["InflectionMatchModel"].notna()
    tokens["LSA_response_zero"] = tokens["LSA_Response_Match_Score"].eq(0)
    tokens["LSA_response_available"] = tokens["LSA_Response_Match_Score"].notna()

    def summarise(group_columns: list[str]) -> pd.DataFrame:
        grouped = tokens.groupby(group_columns, dropna=False).agg(
            token_count=("word_token_id", "nunique"),
            inflection_available=("Inflection_available", "sum"),
            lsa_response_available=("LSA_response_available", "sum"),
            lsa_response_zero=("LSA_response_zero", "sum"),
            mean_lsa_response=("LSA_Response_Match_Score", "mean"),
            median_lsa_response=("LSA_Response_Match_Score", "median"),
            mean_lsa_context=("LSA_Context_Score", "mean"),
            mean_word_length=("Word_Length", "mean"),
            median_word_length=("Word_Length", "median"),
        ).reset_index()

        grouped["inflection_missing"] = (
            grouped["token_count"] - grouped["inflection_available"]
        )
        grouped["inflection_coverage_percent"] = (
            100 * grouped["inflection_available"] / grouped["token_count"]
        )
        grouped["lsa_response_zero_percent"] = (
            100 * grouped["lsa_response_zero"] / grouped["token_count"]
        )
        return grouped

    by_content = summarise(["Word_Content_Or_Function"])
    by_pos = summarise(["Word_Content_Or_Function", "Word_POS"])

    missing_inflection = tokens.loc[
        tokens["InflectionMatchModel"].isna(),
        [
            "word_token_id",
            "Word_Content_Or_Function",
            "Word_POS",
            "Word_Length",
            "LSA_Response_Match_Score",
            "LSA_Context_Score",
        ],
    ].copy()

    by_content_path = results_dir / "predictor_coverage_by_content_function.csv"
    by_pos_path = results_dir / "predictor_coverage_by_pos.csv"
    missing_path = results_dir / "tokens_missing_inflection_predictor.csv"

    by_content.to_csv(by_content_path, index=False)
    by_pos.to_csv(by_pos_path, index=False)
    missing_inflection.to_csv(missing_path, index=False)

    lines = [
        "PROVO PREDICTOR COVERAGE BY GRAMMATICAL CATEGORY",
        "=" * 58,
        f"Unique linked word tokens: {len(tokens)}",
        "",
        "1. COVERAGE BY CONTENT/FUNCTION STATUS",
        "-" * 58,
        by_content.to_string(index=False, float_format=lambda x: f"{x:.3f}"),
        "",
        "2. COVERAGE BY PART OF SPEECH",
        "-" * 58,
        by_pos.to_string(index=False, float_format=lambda x: f"{x:.3f}"),
        "",
        "3. MISSING INFLECTION PREDICTOR",
        "-" * 58,
        f"Tokens with missing InflectionMatchModel: {len(missing_inflection)}",
        f"Tokens with present InflectionMatchModel: "
        f"{int(tokens['Inflection_available'].sum())}",
        "",
        "4. INTERPRETATION NOTES",
        "-" * 58,
        "- The PROVO paper defines InflectionMatch for nouns and verbs only: "
        "noun number and verb tense.",
        "- Check whether missing values are concentrated in categories for "
        "which inflection is not defined. Do not treat structural missingness "
        "as if values were randomly lost.",
        "- LSA_Response_Match_Score is a semantic relatedness measure, not a "
        "probability. Do not convert its zero values to surprisal.",
        "- LSA_Response_Match_Score is the mean LSA similarity between the "
        "target word and the human cloze responses.",
        "- These tables describe data coverage; they do not establish effects.",
        "",
        "5. OUTPUT FILES",
        "-" * 58,
        f"- {by_content_path.name}",
        f"- {by_pos_path.name}",
        f"- {missing_path.name}",
    ]

    report = "\n".join(lines) + "\n"
    summary_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved report to: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
