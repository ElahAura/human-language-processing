#!/usr/bin/env python3
"""
Second-stage PROVO outcome and alignment audit.

Read-only: this script does not modify database/provo.db.

Run from the repository root:
    python scripts/audit_outcomes_and_alignment.py
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from typing import Iterable

import numpy as np


def fmt(value: object) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def quantile_summary(values: Iterable[float]) -> str:
    data = np.asarray(list(values), dtype=float)
    if data.size == 0:
        return "No non-missing values."
    q = np.percentile(data, [0, 25, 50, 75, 90, 95, 99, 100])
    labels = ["min", "p25", "median", "p75", "p90", "p95", "p99", "max"]
    return " | ".join(f"{name}={value:.2f}" for name, value in zip(labels, q))


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    db_path = root / "database" / "provo.db"
    results_dir = root / "reports" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    output_path = results_dir / "outcome_and_alignment_audit.txt"

    if not db_path.exists():
        print(f"ERROR: Database not found: {db_path}", file=sys.stderr)
        return 1

    report: list[str] = [
        "PROVO OUTCOME AND ALIGNMENT AUDIT",
        "=" * 42,
        f"Database: {db_path}",
        "Read-only; no database records modified.",
        "",
    ]

    try:
        with sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True) as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()

            # 1. Total-time availability and zero/positive values by first-pass skip status.
            report += [
                "1. TOTAL DWELL TIME BY FIRST-PASS SKIP STATUS",
                "-" * 55,
                "IA_SKIP | word-token-linked rows | missing | zero | positive | negative",
            ]
            rows = cur.execute(
                """
                SELECT
                    IA_SKIP,
                    COUNT(*) AS linked_rows,
                    SUM(CASE WHEN IA_DWELL_TIME IS NULL THEN 1 ELSE 0 END) AS missing_n,
                    SUM(CASE WHEN IA_DWELL_TIME = 0 THEN 1 ELSE 0 END) AS zero_n,
                    SUM(CASE WHEN IA_DWELL_TIME > 0 THEN 1 ELSE 0 END) AS positive_n,
                    SUM(CASE WHEN IA_DWELL_TIME < 0 THEN 1 ELSE 0 END) AS negative_n
                FROM eye_tracking_observations
                WHERE word_token_id IS NOT NULL
                GROUP BY IA_SKIP
                ORDER BY IA_SKIP;
                """
            ).fetchall()
            for r in rows:
                report.append(
                    f"{r['IA_SKIP']} | {r['linked_rows']} | {r['missing_n']} | "
                    f"{r['zero_n']} | {r['positive_n']} | {r['negative_n']}"
                )
            report.append("")

            # 2. Summaries for the two distinct outcomes.
            report += [
                "2. OUTCOME DISTRIBUTIONS",
                "-" * 55,
                "Gaze duration: non-skipped observations with a linked word token.",
            ]
            gaze = cur.execute(
                """
                SELECT IA_FIRST_RUN_DWELL_TIME
                FROM eye_tracking_observations
                WHERE IA_SKIP = 0
                  AND IA_FIRST_FIX_PROGRESSIVE = 1
                  AND IA_FIRST_RUN_DWELL_TIME IS NOT NULL
                  AND word_token_id IS NOT NULL
                ORDER BY IA_FIRST_RUN_DWELL_TIME;
                """
            ).fetchall()
            report.append(f"n={len(gaze)}")
            report.append(
                quantile_summary(r[0] for r in gaze if r[0] is not None)
            )
            report.append("")

            report.append(
                "Total dwell time: all observations with a linked word token "
                "and non-missing total dwell time."
            )
            total = cur.execute(
                """
                SELECT IA_DWELL_TIME
                FROM eye_tracking_observations
                WHERE IA_DWELL_TIME IS NOT NULL
                  AND word_token_id IS NOT NULL
                ORDER BY IA_DWELL_TIME;
                """
            ).fetchall()
            report.append(f"n={len(total)}")
            report.append(
                quantile_summary(r[0] for r in total if r[0] is not None)
            )
            positive_total = [r[0] for r in total if r[0] is not None and r[0] > 0]
            report.append(f"positive-only n={len(positive_total)}")
            report.append(quantile_summary(positive_total))
            report.append("")

            # 3. Count candidate samples per participant for both outcomes.
            report += [
                "3. PARTICIPANT-LEVEL SAMPLE BALANCE",
                "-" * 55,
                "Outcome | minimum rows | maximum rows | distinct row counts",
            ]
            rows = cur.execute(
                """
                WITH participant_counts AS (
                    SELECT
                        Participant_ID,
                        SUM(CASE
                            WHEN IA_SKIP = 0
                             AND IA_FIRST_FIX_PROGRESSIVE = 1
                             AND IA_FIRST_RUN_DWELL_TIME IS NOT NULL
                             AND word_token_id IS NOT NULL
                            THEN 1 ELSE 0 END) AS gaze_n,
                        SUM(CASE
                            WHEN IA_DWELL_TIME IS NOT NULL
                             AND word_token_id IS NOT NULL
                            THEN 1 ELSE 0 END) AS total_n
                    FROM eye_tracking_observations
                    GROUP BY Participant_ID
                )
                SELECT 'gaze' AS outcome,
                       MIN(gaze_n) AS min_n,
                       MAX(gaze_n) AS max_n,
                       COUNT(DISTINCT gaze_n) AS distinct_counts
                FROM participant_counts
                UNION ALL
                SELECT 'total_dwell',
                       MIN(total_n),
                       MAX(total_n),
                       COUNT(DISTINCT total_n)
                FROM participant_counts;
                """
            ).fetchall()
            for r in rows:
                report.append(
                    f"{r['outcome']} | {r['min_n']} | {r['max_n']} | "
                    f"{r['distinct_counts']}"
                )
            report.append("")

            # 4. Word-token label alignment in the primary gaze candidate sample.
            report += [
                "4. LABEL ALIGNMENT IN PRIMARY GAZE CANDIDATES",
                "-" * 55,
                "source_label_agreement | distinct word tokens | observations",
            ]
            rows = cur.execute(
                """
                SELECT
                    COALESCE(w.source_label_agreement, -1) AS agreement,
                    COUNT(DISTINCT e.word_token_id) AS token_n,
                    COUNT(*) AS observation_n
                FROM eye_tracking_observations AS e
                LEFT JOIN word_tokens AS w
                    ON e.word_token_id = w.word_token_id
                WHERE e.IA_SKIP = 0
                  AND e.IA_FIRST_FIX_PROGRESSIVE = 1
                  AND e.IA_FIRST_RUN_DWELL_TIME IS NOT NULL
                  AND e.word_token_id IS NOT NULL
                GROUP BY COALESCE(w.source_label_agreement, -1)
                ORDER BY agreement;
                """
            ).fetchall()
            for r in rows:
                report.append(
                    f"{r['agreement']} | {r['token_n']} | {r['observation_n']}"
                )
            report.append("")

            report.append("5. WORD-LABEL MISMATCHES: TOKEN-LEVEL REVIEW LIST")
            report.append("-" * 55)
            report.append(
                "token_id | Text_ID | source_ID | eye_position | eye_word | "
                "cleaned_eye | norms_position | norms_word | primary_obs"
            )
            rows = cur.execute(
                """
                SELECT
                    w.word_token_id,
                    w.text_id,
                    w.source_word_unique_id,
                    w.word_number_eye,
                    w.word_eye,
                    w.word_cleaned_eye,
                    w.word_number_norms,
                    w.word_norms,
                    COUNT(e.observation_id) AS primary_obs
                FROM word_tokens AS w
                LEFT JOIN eye_tracking_observations AS e
                    ON e.word_token_id = w.word_token_id
                   AND e.IA_SKIP = 0
                   AND e.IA_FIRST_FIX_PROGRESSIVE = 1
                   AND e.IA_FIRST_RUN_DWELL_TIME IS NOT NULL
                WHERE w.source_label_agreement = 0
                GROUP BY w.word_token_id
                ORDER BY w.text_id, w.word_number_eye;
                """
            ).fetchall()
            for r in rows:
                report.append(
                    " | ".join(
                        fmt(r[k])
                        for k in [
                            "word_token_id", "text_id", "source_word_unique_id",
                            "word_number_eye", "word_eye", "word_cleaned_eye",
                            "word_number_norms", "word_norms", "primary_obs",
                        ]
                    )
                )
            report.append("")

            report.append("6. TOKENS WITHOUT SOURCE-LABEL AGREEMENT VALUE")
            report.append("-" * 55)
            rows = cur.execute(
                """
                SELECT
                    word_token_id, text_id, source_word_unique_id,
                    word_number_eye, word_eye, word_number_norms, word_norms,
                    source_presence
                FROM word_tokens
                WHERE source_label_agreement IS NULL
                ORDER BY text_id, source_word_unique_id;
                """
            ).fetchall()
            if not rows:
                report.append("None.")
            for r in rows:
                report.append(
                    " | ".join(
                        fmt(r[k])
                        for k in [
                            "word_token_id", "text_id", "source_word_unique_id",
                            "word_number_eye", "word_eye", "word_number_norms",
                            "word_norms", "source_presence",
                        ]
                    )
                )
            report.append("")

            report += [
                "7. INTERPRETATION CAUTIONS",
                "-" * 55,
                "- A zero total dwell time may indicate that an interest area was "
                "never fixated; inspect the corpus documentation before treating "
                "zero as an ordinary continuous reading-time value.",
                "- Gaze-duration candidates are restricted to first-pass "
                "progressive fixations and linked word tokens.",
                "- Label differences are flagged, not automatically excluded. "
                "Contractions, possessives and normalization conventions may "
                "explain some differences.",
                "- Token-level mismatch counts and participant-by-token "
                "observation counts are different quantities.",
                "- Final sample inclusion rules must be specified before "
                "confirmatory modelling.",
            ]

    except sqlite3.Error as exc:
        print(f"SQLite error: {exc}", file=sys.stderr)
        return 1

    text = "\n".join(report) + "\n"
    output_path.write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved report to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
