#!/usr/bin/env python3
"""
Verify whether zero total dwell time corresponds to zero fixations.

Run from the repository root:
    python scripts/verify_total_dwell_zero_semantics.py

Read-only. Writes reports/results/total_dwell_zero_validation.txt
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    db_path = root / "database" / "provo.db"
    results_dir = root / "reports" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    output_path = results_dir / "total_dwell_zero_validation.txt"

    if not db_path.exists():
        print(f"ERROR: Database not found: {db_path}", file=sys.stderr)
        return 1

    lines = [
        "TOTAL DWELL ZERO-SEMANTICS VALIDATION",
        "=" * 44,
        f"Database: {db_path}",
        "Read-only; no database records modified.",
        "",
    ]

    try:
        with sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True) as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()

            lines.extend([
                "1. TOTAL DWELL TIME × TOTAL FIXATION COUNT",
                "-" * 60,
            ])
            rows = cur.execute(
                """
                SELECT
                    CASE
                        WHEN IA_DWELL_TIME IS NULL THEN 'missing'
                        WHEN IA_DWELL_TIME = 0 THEN 'zero'
                        WHEN IA_DWELL_TIME > 0 THEN 'positive'
                        ELSE 'negative'
                    END AS dwell_status,
                    CASE
                        WHEN IA_FIXATION_COUNT IS NULL THEN 'missing'
                        WHEN IA_FIXATION_COUNT = 0 THEN 'zero'
                        WHEN IA_FIXATION_COUNT > 0 THEN 'positive'
                        ELSE 'negative'
                    END AS fixation_count_status,
                    COUNT(*) AS n
                FROM eye_tracking_observations
                WHERE word_token_id IS NOT NULL
                GROUP BY dwell_status, fixation_count_status
                ORDER BY dwell_status, fixation_count_status;
                """
            ).fetchall()
            lines.append("dwell_status | fixation_count_status | rows")
            for row in rows:
                lines.append(
                    f"{row['dwell_status']} | "
                    f"{row['fixation_count_status']} | {row['n']}"
                )
            lines.append("")

            lines.extend([
                "2. SKIPPED-FIRST-PASS WORDS WITH POSITIVE TOTAL DWELL",
                "-" * 60,
            ])
            rows = cur.execute(
                """
                SELECT
                    IA_REGRESSION_IN,
                    IA_RUN_COUNT,
                    COUNT(*) AS n,
                    SUM(IA_FIXATION_COUNT) AS summed_fixations,
                    AVG(IA_DWELL_TIME) AS mean_total_dwell_ms
                FROM eye_tracking_observations
                WHERE word_token_id IS NOT NULL
                  AND IA_SKIP = 1
                  AND IA_DWELL_TIME > 0
                GROUP BY IA_REGRESSION_IN, IA_RUN_COUNT
                ORDER BY IA_REGRESSION_IN, IA_RUN_COUNT;
                """
            ).fetchall()
            lines.append(
                "regression_in | run_count | rows | summed_fixations | "
                "mean_total_dwell_ms"
            )
            for row in rows:
                lines.append(
                    f"{row['IA_REGRESSION_IN']} | {row['IA_RUN_COUNT']} | "
                    f"{row['n']} | {row['summed_fixations']} | "
                    f"{row['mean_total_dwell_ms']:.2f}"
                )
            lines.append("")

            lines.extend([
                "3. CONSISTENCY CHECKS",
                "-" * 60,
            ])
            checks = cur.execute(
                """
                SELECT
                    SUM(CASE
                        WHEN IA_DWELL_TIME = 0 AND IA_FIXATION_COUNT = 0
                        THEN 1 ELSE 0 END) AS zero_dwell_zero_fixations,

                    SUM(CASE
                        WHEN IA_DWELL_TIME = 0 AND IA_FIXATION_COUNT > 0
                        THEN 1 ELSE 0 END) AS zero_dwell_positive_fixations,

                    SUM(CASE
                        WHEN IA_DWELL_TIME > 0 AND IA_FIXATION_COUNT = 0
                        THEN 1 ELSE 0 END) AS positive_dwell_zero_fixations,

                    SUM(CASE
                        WHEN IA_DWELL_TIME > 0 AND IA_FIXATION_COUNT > 0
                        THEN 1 ELSE 0 END) AS positive_dwell_positive_fixations,

                    SUM(CASE
                        WHEN IA_DWELL_TIME IS NULL
                        THEN 1 ELSE 0 END) AS missing_dwell,

                    SUM(CASE
                        WHEN IA_FIXATION_COUNT IS NULL
                        THEN 1 ELSE 0 END) AS missing_fixation_count
                FROM eye_tracking_observations
                WHERE word_token_id IS NOT NULL;
                """
            ).fetchone()
            for key in checks.keys():
                lines.append(f"{key}: {checks[key]}")

            lines.extend([
                "",
                "INTERPRETATION",
                "-" * 60,
                "- IA_DWELL_TIME is documented as the sum of fixation durations "
                "on an interest area.",
                "- If zero dwell time aligns exactly with zero fixation count, "
                "zero represents no recorded fixation on that interest area.",
                "- A word skipped during first-pass reading can nevertheless "
                "have positive total dwell time if it is fixated later.",
                "- This supports considering a two-part analysis of total "
                "reading: (1) whether the word receives any fixation, and "
                "(2) total dwell duration conditional on being fixated.",
                "- Do not finalise that model until the consistency checks and "
                "the corpus documentation have been reviewed.",
            ])

    except sqlite3.Error as exc:
        print(f"SQLite error: {exc}", file=sys.stderr)
        return 1

    report = "\n".join(lines) + "\n"
    output_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved report to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
