#!/usr/bin/env python3
"""Run the first research-oriented SQL checks on database/provo.db.

Run from the repository root:
    python scripts/explore_database.py

This script only reads the database. It does not modify any records.
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    db_path = root / "database" / "provo.db"
    report_dir = root / "reports" / "results"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "initial_sql_exploration.txt"

    if not db_path.exists():
        print(f"ERROR: Database not found: {db_path}", file=sys.stderr)
        return 1

    queries = [
        (
            "Q1. Total eye-tracking observations",
            """SELECT COUNT(*) AS total_observations
               FROM eye_tracking_observations""",
        ),
        (
            "Q2. Observations contributed by each participant",
            """SELECT Participant_ID,
                      COUNT(*) AS observation_count
               FROM eye_tracking_observations
               GROUP BY Participant_ID
               ORDER BY observation_count DESC, Participant_ID""",
        ),
        (
            "Q3. Observations by passage (largest first)",
            """SELECT Text_ID,
                      COUNT(*) AS observation_count
               FROM eye_tracking_observations
               GROUP BY Text_ID
               ORDER BY observation_count DESC, Text_ID""",
        ),
        (
            "Q4. Skipping and missing first-run duration",
            """SELECT
                    COUNT(*) AS total_rows,
                    SUM(CASE WHEN IA_SKIP = 1 THEN 1 ELSE 0 END) AS skipped_rows,
                    SUM(CASE WHEN IA_SKIP = 0 THEN 1 ELSE 0 END) AS non_skipped_rows,
                    SUM(CASE WHEN IA_FIRST_RUN_DWELL_TIME IS NULL THEN 1 ELSE 0 END)
                        AS missing_first_run_duration,
                    SUM(CASE WHEN IA_SKIP = 0
                              AND IA_FIRST_RUN_DWELL_TIME IS NOT NULL
                             THEN 1 ELSE 0 END) AS non_skipped_with_duration
               FROM eye_tracking_observations""",
        ),
        (
            "Q5. Predictability-response rows with and without a word-token link",
            """SELECT
                    COUNT(*) AS total_response_rows,
                    SUM(CASE WHEN word_token_id IS NOT NULL THEN 1 ELSE 0 END)
                        AS linked_response_rows,
                    SUM(CASE WHEN word_token_id IS NULL THEN 1 ELSE 0 END)
                        AS unlinked_response_rows
               FROM predictability_responses""",
        ),
        (
            "Q6. Number of predictability response categories per linked word token",
            """SELECT word_token_id,
                      COUNT(*) AS response_category_rows,
                      SUM(Response_Count) AS summed_response_count
               FROM predictability_responses
               WHERE word_token_id IS NOT NULL
               GROUP BY word_token_id
               ORDER BY response_category_rows DESC, word_token_id
               LIMIT 15""",
        ),
    ]

    output: list[str] = [
        "INITIAL PROVO SQL EXPLORATION",
        "=" * 34,
        f"Database: {db_path}",
        "Read-only queries; no records modified.",
        "",
    ]

    try:
        uri = db_path.as_uri() + "?mode=ro"
        with sqlite3.connect(uri, uri=True) as con:
            con.row_factory = sqlite3.Row
            for title, sql in queries:
                output.append(title)
                output.append("-" * len(title))
                rows = con.execute(sql).fetchall()
                if not rows:
                    output.append("(no rows)")
                else:
                    names = rows[0].keys()
                    output.append(" | ".join(names))
                    for row in rows:
                        output.append(" | ".join(str(row[name]) for name in names))
                output.append("")
    except sqlite3.Error as exc:
        print(f"SQLite error: {exc}", file=sys.stderr)
        return 1

    report = "\n".join(output)
    report_path.write_text(report + "\n", encoding="utf-8")
    print(report)
    print(f"\nSaved report to: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
