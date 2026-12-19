#!/usr/bin/env python3
"""
Inspect structural missingness in PROVO's inflection and POS predictors.

Read-only with respect to database/provo.db.
Writes:
  reports/results/structural_missingness_summary.txt
  reports/results/tokens_missing_pos.csv
  reports/results/nouns_verbs_missing_inflection.csv

Run from the repository root:
    python scripts/inspect_structural_missingness.py
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pandas as pd


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    db_path = root / "database" / "provo.db"
    results = root / "reports" / "results"
    results.mkdir(parents=True, exist_ok=True)

    if not db_path.exists():
        print(f"ERROR: Database not found: {db_path}", file=sys.stderr)
        return 1

    query = """
        SELECT
            w.word_token_id,
            w.text_id,
            w.source_word_unique_id,
            w.word_number_eye,
            w.word_eye,
            w.word_cleaned_eye,
            w.word_number_norms,
            w.word_norms,
            w.source_presence,
            MAX(e.Word_POS) AS Word_POS,
            MAX(e.Word_Content_Or_Function) AS Word_Content_Or_Function,
            MAX(e.InflectionMatchModel) AS InflectionMatchModel,
            MAX(e.OrthoMatchModel) AS OrthoMatchModel,
            MAX(e.POSMatchModel) AS POSMatchModel,
            MAX(e.LSA_Context_Score) AS LSA_Context_Score,
            MAX(e.LSA_Response_Match_Score) AS LSA_Response_Match_Score,
            COUNT(e.observation_id) AS eye_observation_rows
        FROM word_tokens AS w
        LEFT JOIN eye_tracking_observations AS e
            ON e.word_token_id = w.word_token_id
        GROUP BY
            w.word_token_id,
            w.text_id,
            w.source_word_unique_id,
            w.word_number_eye,
            w.word_eye,
            w.word_cleaned_eye,
            w.word_number_norms,
            w.word_norms,
            w.source_presence
        ORDER BY w.text_id, w.word_number_eye, w.word_token_id;
    """

    try:
        with sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True) as conn:
            tokens = pd.read_sql_query(query, conn)
    except (sqlite3.Error, pd.errors.DatabaseError) as exc:
        print(f"Database error: {exc}", file=sys.stderr)
        return 1

    # A token is eligible for the corpus's inflection measure if it is tagged
    # as a noun or verb. The paper defines noun number and verb tense matches.
    noun_verb = tokens["Word_POS"].isin(["Noun", "Verb"])
    missing_inflection = tokens.loc[
        noun_verb & tokens["InflectionMatchModel"].isna()
    ].copy()

    missing_pos = tokens.loc[
        tokens["Word_POS"].isna()
    ].copy()

    category_summary = (
        tokens.groupby(
            ["Word_Content_Or_Function", "Word_POS"], dropna=False
        )
        .agg(
            unique_tokens=("word_token_id", "nunique"),
            inflection_present=("InflectionMatchModel", "count"),
            eye_observation_rows=("eye_observation_rows", "sum"),
            mean_lsa_context=("LSA_Context_Score", "mean"),
            median_lsa_context=("LSA_Context_Score", "median"),
            mean_lsa_response=("LSA_Response_Match_Score", "mean"),
            median_lsa_response=("LSA_Response_Match_Score", "median"),
            lsa_response_zero_tokens=(
                "LSA_Response_Match_Score",
                lambda s: int((s == 0).sum()),
            ),
        )
        .reset_index()
    )

    tokens.to_csv(results / "all_token_predictor_inventory.csv", index=False)
    missing_pos.to_csv(results / "tokens_missing_pos.csv", index=False)
    missing_inflection.to_csv(
        results / "nouns_verbs_missing_inflection.csv", index=False
    )
    category_summary.to_csv(
        results / "predictor_category_summary_rechecked.csv", index=False
    )

    n_nouns = int(tokens["Word_POS"].eq("Noun").sum())
    n_verbs = int(tokens["Word_POS"].eq("Verb").sum())
    noun_inflection = int(
        (
            tokens["Word_POS"].eq("Noun")
            & tokens["InflectionMatchModel"].notna()
        ).sum()
    )
    verb_inflection = int(
        (
            tokens["Word_POS"].eq("Verb")
            & tokens["InflectionMatchModel"].notna()
        ).sum()
    )

    lines = [
        "PROVO STRUCTURAL MISSINGNESS INSPECTION",
        "=" * 48,
        f"Unique word-token records: {len(tokens)}",
        "",
        "1. INFLECTION MEASURE COVERAGE IN ITS DEFINED WORD CLASSES",
        "-" * 60,
        f"Noun tokens: {n_nouns}",
        f"Noun tokens with InflectionMatchModel: {noun_inflection}",
        f"Noun tokens missing InflectionMatchModel: {n_nouns - noun_inflection}",
        f"Verb tokens: {n_verbs}",
        f"Verb tokens with InflectionMatchModel: {verb_inflection}",
        f"Verb tokens missing InflectionMatchModel: {n_verbs - verb_inflection}",
        f"Total nouns and verbs: {n_nouns + n_verbs}",
        f"Total nouns and verbs with inflection measure: "
        f"{noun_inflection + verb_inflection}",
        "",
        "2. NOUN/VERB TOKENS MISSING THE INFLECTION MEASURE",
        "-" * 60,
        (
            missing_inflection[
                [
                    "word_token_id", "text_id", "source_word_unique_id",
                    "word_number_eye", "word_eye", "Word_POS",
                    "Word_Content_Or_Function", "source_presence",
                    "eye_observation_rows",
                ]
            ].to_string(index=False)
            if not missing_inflection.empty else "None."
        ),
        "",
        "3. TOKENS WITH NO PART-OF-SPEECH LABEL",
        "-" * 60,
        f"Count: {len(missing_pos)}",
        (
            missing_pos[
                [
                    "word_token_id", "text_id", "source_word_unique_id",
                    "word_number_eye", "word_eye", "word_cleaned_eye",
                    "word_number_norms", "word_norms", "source_presence",
                    "eye_observation_rows",
                ]
            ].to_string(index=False)
            if not missing_pos.empty else "None."
        ),
        "",
        "4. RECHECKED CATEGORY SUMMARY",
        "-" * 60,
        category_summary.to_string(
            index=False, float_format=lambda x: f"{x:.4f}"
        ),
        "",
        "5. INTERPRETATION",
        "-" * 60,
        "- The PROVO paper defines InflectionMatch for nouns (number) and "
        "verbs (tense), not for every content word.",
        "- Missing InflectionMatchModel values for adjectives, adverbs and "
        "function words are therefore outside the measure's defined scope.",
        "- Missing values for nouns or verbs require individual investigation.",
        "- POS-unlabelled tokens must not be silently assigned a grammatical "
        "category from guesswork.",
        "- No rows are removed or altered by this script.",
        "",
        "6. OUTPUTS",
        "-" * 60,
        "- all_token_predictor_inventory.csv",
        "- tokens_missing_pos.csv",
        "- nouns_verbs_missing_inflection.csv",
        "- predictor_category_summary_rechecked.csv",
    ]

    summary_path = results / "structural_missingness_summary.txt"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved report to: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
