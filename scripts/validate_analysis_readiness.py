#!/usr/bin/env python3
"""Read-only validation of the PROVO database before analysis.

Run from the repository root:
    python scripts/validate_analysis_readiness.py

Writes reports/results/analysis_readiness.txt and does not modify the database.
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    db_path = root / "database" / "provo.db"
    out_dir = root / "reports" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "analysis_readiness.txt"

    if not db_path.is_file():
        print(f"ERROR: Database not found: {db_path}", file=sys.stderr)
        return 1

    queries: list[tuple[str, str]] = [
        (
            "1. PARTICIPANT ROW-COUNT BALANCE",
            """SELECT COUNT(*) AS participants,
                      MIN(n) AS min_rows_per_participant,
                      MAX(n) AS max_rows_per_participant,
                      COUNT(DISTINCT n) AS distinct_row_counts
               FROM (
                   SELECT Participant_ID, COUNT(*) AS n
                   FROM eye_tracking_observations
                   GROUP BY Participant_ID
               );""",
        ),
        (
            "2. PASSAGE COVERAGE",
            """SELECT Text_ID,
                      COUNT(DISTINCT Participant_ID) AS participants,
                      COUNT(*) AS observations,
                      ROUND(1.0 * COUNT(*) / COUNT(DISTINCT Participant_ID), 2)
                          AS observations_per_participant
               FROM eye_tracking_observations
               GROUP BY Text_ID
               ORDER BY Text_ID;""",
        ),
        (
            "3. PRIMARY GAZE-DURATION SAMPLE COUNTS",
            """SELECT
                    COUNT(*) AS all_eye_tracking_rows,
                    SUM(CASE WHEN IA_SKIP = 0 THEN 1 ELSE 0 END)
                        AS non_skipped_rows,
                    SUM(CASE WHEN IA_SKIP = 0
                              AND IA_FIRST_RUN_DWELL_TIME IS NOT NULL
                             THEN 1 ELSE 0 END)
                        AS non_skipped_with_gaze_duration,
                    SUM(CASE WHEN IA_SKIP = 0
                              AND IA_FIRST_RUN_DWELL_TIME IS NOT NULL
                              AND word_token_id IS NOT NULL
                             THEN 1 ELSE 0 END)
                        AS primary_candidates_with_word_token,
                    SUM(CASE WHEN IA_SKIP = 0
                              AND IA_FIRST_RUN_DWELL_TIME IS NOT NULL
                              AND word_token_id IS NULL
                             THEN 1 ELSE 0 END)
                        AS primary_candidates_without_word_token
               FROM eye_tracking_observations;""",
        ),
        (
            "4. SKIP FLAG VERSUS FIRST-RUN DURATION",
            """SELECT IA_SKIP,
                      CASE WHEN IA_FIRST_RUN_DWELL_TIME IS NULL
                           THEN 'missing' ELSE 'present' END AS duration_status,
                      COUNT(*) AS rows
               FROM eye_tracking_observations
               GROUP BY IA_SKIP, duration_status
               ORDER BY IA_SKIP, duration_status;""",
        ),
        (
            "5. WORD-TOKEN SOURCE PRESENCE",
            """SELECT source_presence,
                      COUNT(*) AS word_tokens
               FROM word_tokens
               GROUP BY source_presence
               ORDER BY source_presence;""",
        ),
        (
            "6. AGREEMENT BETWEEN WORD LABELS IN BOTH SOURCES",
            """SELECT source_label_agreement,
                      COUNT(*) AS word_tokens
               FROM word_tokens
               WHERE source_presence = 'both_sources'
               GROUP BY source_label_agreement
               ORDER BY source_label_agreement;""",
        ),
        (
            "7. PREDICTABILITY ROWS BY TOKEN SOURCE PRESENCE",
            """SELECT wt.source_presence,
                      COUNT(*) AS response_rows
               FROM predictability_responses AS pr
               JOIN word_tokens AS wt
                 ON wt.word_token_id = pr.word_token_id
               GROUP BY wt.source_presence
               ORDER BY wt.source_presence;""",
        ),
        (
            "8. RESPONSE ROWS VERSUS DISTINCT RESPONSE STRINGS",
            """SELECT word_token_id,
                      COUNT(*) AS response_rows,
                      COUNT(DISTINCT Response) AS distinct_response_strings,
                      SUM(Response_Count) AS summed_response_count,
                      MAX(Total_Response_Count) AS recorded_denominator,
                      ROUND(SUM(Response_Proportion), 4) AS summed_proportion
               FROM predictability_responses
               WHERE word_token_id IS NOT NULL
               GROUP BY word_token_id
               ORDER BY response_rows DESC, word_token_id
               LIMIT 20;""",
        ),
        (
            "9. REPEATED TARGET-RESPONSE GROUPS",
            """SELECT COUNT(*) AS repeated_groups,
                      SUM(group_rows) AS rows_in_repeated_groups,
                      SUM(group_rows - 1) AS rows_beyond_one_per_group
               FROM (
                   SELECT Text_ID, Word_Unique_ID, Response,
                          COUNT(*) AS group_rows
                   FROM predictability_responses
                   GROUP BY Text_ID, Word_Unique_ID, Response
                   HAVING COUNT(*) > 1
               );""",
        ),
        (
            "10. TOKENS WITHOUT A MATCH IN BOTH SOURCES",
            """SELECT word_token_id, text_id, source_word_unique_id,
                      word_number_eye, word_eye,
                      word_number_norms, word_norms,
                      source_presence, source_label_agreement
               FROM word_tokens
               WHERE source_presence <> 'both_sources'
                  OR source_label_agreement = 0
               ORDER BY source_presence, text_id, source_word_unique_id
               LIMIT 100;""",
        ),
    ]

    output = [
        "PROVO ANALYSIS-READINESS VALIDATION",
        "=" * 42,
        f"Database: {db_path}",
        "Read-only queries. No database records were modified.",
        "",
    ]

    try:
        uri = db_path.as_uri() + "?mode=ro"
        with sqlite3.connect(uri, uri=True) as con:
            con.row_factory = sqlite3.Row
            for title, sql in queries:
                output.extend([title, "-" * len(title)])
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

    report = "\n".join(output) + "\n"
    out_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved report to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
