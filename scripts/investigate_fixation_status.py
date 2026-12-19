#!/usr/bin/env python3
"""
Investigate PROVO fixation-status fields and outcome-specific analysis samples.

Run from anywhere inside the repository:
    python scripts/investigate_fixation_status.py

This script opens database/provo.db in read-only mode and writes:
    reports/results/fixation_status_investigation.txt
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    db_path = root / "database" / "provo.db"
    output_dir = root / "reports" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "fixation_status_investigation.txt"

    if not db_path.exists():
        print(f"ERROR: Database not found: {db_path}", file=sys.stderr)
        return 1

    report: list[str] = [
        "PROVO FIXATION-STATUS INVESTIGATION",
        "=" * 42,
        f"Database: {db_path}",
        "Read-only investigation; no records modified.",
        "",
    ]

    try:
        with sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True) as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()

            required = {
                row["name"]
                for row in cur.execute(
                    "PRAGMA table_info(eye_tracking_observations)"
                ).fetchall()
            }
            needed = {
                "IA_SKIP",
                "IA_FIRST_FIX_PROGRESSIVE",
                "IA_FIRST_RUN_DWELL_TIME",
                "IA_DWELL_TIME",
                "word_token_id",
            }
            missing = needed - required
            if missing:
                raise RuntimeError(
                    "Required columns are missing from "
                    f"eye_tracking_observations: {sorted(missing)}"
                )

            report.append("1. CROSS-TAB: SKIP FLAG × FIRST-FIXATION PROGRESSION × GAZE DURATION")
            report.append("-" * 78)
            rows = cur.execute(
                """
                SELECT
                    IA_SKIP,
                    IA_FIRST_FIX_PROGRESSIVE,
                    CASE
                        WHEN IA_FIRST_RUN_DWELL_TIME IS NULL THEN 'missing'
                        ELSE 'present'
                    END AS gaze_duration_status,
                    COUNT(*) AS n
                FROM eye_tracking_observations
                GROUP BY
                    IA_SKIP,
                    IA_FIRST_FIX_PROGRESSIVE,
                    gaze_duration_status
                ORDER BY
                    IA_SKIP,
                    IA_FIRST_FIX_PROGRESSIVE,
                    gaze_duration_status;
                """
            ).fetchall()
            report.append(
                "IA_SKIP | IA_FIRST_FIX_PROGRESSIVE | "
                "gaze_duration_status | rows"
            )
            for row in rows:
                report.append(
                    f"{row['IA_SKIP']} | {row['IA_FIRST_FIX_PROGRESSIVE']} | "
                    f"{row['gaze_duration_status']} | {row['n']}"
                )
            report.append("")

            report.append("2. OUTCOME-SPECIFIC SAMPLE COUNTS")
            report.append("-" * 42)
            summary = cur.execute(
                """
                SELECT
                    COUNT(*) AS all_rows,

                    SUM(CASE WHEN IA_SKIP = 0 THEN 1 ELSE 0 END)
                        AS non_skipped_rows,

                    SUM(CASE
                        WHEN IA_SKIP = 0
                         AND IA_FIRST_RUN_DWELL_TIME IS NOT NULL
                        THEN 1 ELSE 0 END)
                        AS non_skipped_with_gaze_duration,

                    SUM(CASE
                        WHEN IA_SKIP = 0
                         AND IA_FIRST_FIX_PROGRESSIVE = 1
                        THEN 1 ELSE 0 END)
                        AS non_skipped_progressive_first_fix,

                    SUM(CASE
                        WHEN IA_SKIP = 0
                         AND IA_FIRST_FIX_PROGRESSIVE = 0
                        THEN 1 ELSE 0 END)
                        AS non_skipped_nonprogressive_first_fix,

                    SUM(CASE
                        WHEN IA_SKIP = 0
                         AND IA_FIRST_FIX_PROGRESSIVE IS NULL
                        THEN 1 ELSE 0 END)
                        AS non_skipped_progressive_status_missing,

                    SUM(CASE
                        WHEN IA_SKIP = 0
                         AND IA_FIRST_FIX_PROGRESSIVE = 1
                         AND IA_FIRST_RUN_DWELL_TIME IS NOT NULL
                         AND word_token_id IS NOT NULL
                        THEN 1 ELSE 0 END)
                        AS strict_gaze_candidates_with_token_id,

                    SUM(CASE
                        WHEN IA_SKIP = 0
                         AND IA_FIRST_FIX_PROGRESSIVE = 1
                         AND IA_FIRST_RUN_DWELL_TIME IS NOT NULL
                         AND word_token_id IS NULL
                        THEN 1 ELSE 0 END)
                        AS strict_gaze_candidates_without_token_id,

                    SUM(CASE
                        WHEN IA_DWELL_TIME IS NOT NULL
                         AND word_token_id IS NOT NULL
                        THEN 1 ELSE 0 END)
                        AS total_time_candidates_with_token_id,

                    SUM(CASE
                        WHEN IA_SKIP = 1
                         AND IA_DWELL_TIME IS NOT NULL
                         AND word_token_id IS NOT NULL
                        THEN 1 ELSE 0 END)
                        AS skipped_first_pass_but_later_total_time_present
                FROM eye_tracking_observations;
                """
            ).fetchone()

            for key in summary.keys():
                report.append(f"{key}: {summary[key]}")
            report.append("")

            report.append("3. FIRST-RUN DURATION AMONG FIRST-PASS SKIPS")
            report.append("-" * 48)
            rows = cur.execute(
                """
                SELECT
                    IA_FIRST_FIX_PROGRESSIVE,
                    COUNT(*) AS rows,
                    SUM(CASE WHEN IA_FIRST_RUN_DWELL_TIME IS NOT NULL
                             THEN 1 ELSE 0 END) AS with_first_run_duration,
                    SUM(CASE WHEN IA_DWELL_TIME IS NOT NULL
                             THEN 1 ELSE 0 END) AS with_total_dwell_time
                FROM eye_tracking_observations
                WHERE IA_SKIP = 1
                GROUP BY IA_FIRST_FIX_PROGRESSIVE
                ORDER BY IA_FIRST_FIX_PROGRESSIVE;
                """
            ).fetchall()
            report.append(
                "IA_FIRST_FIX_PROGRESSIVE | rows | "
                "with_first_run_duration | with_total_dwell_time"
            )
            for row in rows:
                report.append(
                    f"{row['IA_FIRST_FIX_PROGRESSIVE']} | {row['rows']} | "
                    f"{row['with_first_run_duration']} | "
                    f"{row['with_total_dwell_time']}"
                )
            report.append("")

            report.append("4. LABEL-AGREEMENT STATUS IN STRICT GAZE CANDIDATES")
            report.append("-" * 56)
            rows = cur.execute(
                """
                SELECT
                    COALESCE(w.source_label_agreement, -1) AS label_agreement,
                    COUNT(*) AS observations
                FROM eye_tracking_observations AS e
                LEFT JOIN word_tokens AS w
                    ON e.word_token_id = w.word_token_id
                WHERE e.IA_SKIP = 0
                  AND e.IA_FIRST_FIX_PROGRESSIVE = 1
                  AND e.IA_FIRST_RUN_DWELL_TIME IS NOT NULL
                  AND e.word_token_id IS NOT NULL
                GROUP BY COALESCE(w.source_label_agreement, -1)
                ORDER BY label_agreement;
                """
            ).fetchall()
            report.append("label_agreement (-1 means unavailable) | observations")
            for row in rows:
                report.append(
                    f"{row['label_agreement']} | {row['observations']}"
                )
            report.append("")

            report.append("5. INTERPRETATION NOTES")
            report.append("-" * 42)
            report.extend(
                [
                    "- IA_SKIP = 1 means the interest area received no fixation "
                    "during first-pass reading.",
                    "- IA_FIRST_FIX_PROGRESSIVE helps determine whether the "
                    "first fixation entering an interest area was progressive.",
                    "- IA_FIRST_RUN_DWELL_TIME is the dwell time of the first "
                    "run on that interest area; for a first-pass gaze analysis, "
                    "confirm that the first fixation was progressive.",
                    "- IA_DWELL_TIME is total dwell time, so a word skipped "
                    "during first-pass reading can still have later reading time.",
                    "- These counts identify candidate samples; final exclusions "
                    "must be specified and documented in the research protocol.",
                ]
            )

    except (sqlite3.Error, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    text = "\n".join(report) + "\n"
    output_path.write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved report to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
