#!/usr/bin/env python3
"""Inspect the PROVO SQLite database without modifying it.

Run from the repository root:
    python scripts/inspect_database.py
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path


def quote_identifier(identifier: str) -> str:
    """Safely quote an SQLite identifier obtained from sqlite_master."""
    return '"' + identifier.replace('"', '""') + '"'


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    db_path = project_root / "database" / "provo.db"
    output_dir = project_root / "reports" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "database_inspection.txt"

    if not db_path.exists():
        print(f"ERROR: Database not found: {db_path}", file=sys.stderr)
        return 1

    lines: list[str] = [
        "PROVO SQLITE DATABASE INSPECTION",
        "=" * 36,
        f"Database: {db_path}",
        "",
    ]

    try:
        # Open in read-only mode so this inspection cannot alter the database.
        connection_uri = f"{db_path.as_uri()}?mode=ro"
        with sqlite3.connect(connection_uri, uri=True) as connection:
            connection.row_factory = sqlite3.Row
            cursor = connection.cursor()

            table_rows = cursor.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
                  AND name NOT LIKE 'sqlite_%'
                ORDER BY name;
                """
            ).fetchall()
            table_names = [row["name"] for row in table_rows]
            lines.extend([f"Number of application tables: {len(table_names)}", ""])

            for table_name in table_names:
                quoted_table = quote_identifier(table_name)
                count = cursor.execute(
                    f"SELECT COUNT(*) FROM {quoted_table};"
                ).fetchone()[0]
                lines.extend([f"TABLE: {table_name}", f"Rows: {count}", "Columns:"])

                columns = cursor.execute(
                    f"PRAGMA table_info({quoted_table});"
                ).fetchall()
                for column in columns:
                    labels = []
                    if column["notnull"]:
                        labels.append("NOT NULL")
                    if column["pk"]:
                        labels.append("PRIMARY KEY")
                    suffix = f" [{', '.join(labels)}]" if labels else ""
                    lines.append(
                        f"  - {column['name']}: {column['type']}{suffix}"
                    )

                foreign_keys = cursor.execute(
                    f"PRAGMA foreign_key_list({quoted_table});"
                ).fetchall()
                if foreign_keys:
                    lines.append("Foreign keys:")
                    for fk in foreign_keys:
                        lines.append(
                            f"  - {fk['from']} -> {fk['table']}.{fk['to']} "
                            f"(on delete: {fk['on_delete']})"
                        )
                else:
                    lines.append("Foreign keys: none")
                lines.append("")

            fk_issues = cursor.execute("PRAGMA foreign_key_check;").fetchall()
            quick_check = [row[0] for row in cursor.execute("PRAGMA quick_check;")]
            lines.extend([
                "VALIDATION",
                "-" * 36,
                f"Foreign-key violations: {len(fk_issues)}",
                f"SQLite quick_check: {quick_check}",
            ])
            if fk_issues:
                lines.append("Foreign-key issue details:")
                for issue in fk_issues[:20]:
                    lines.append(f"  - {tuple(issue)}")

    except sqlite3.Error as exc:
        print(f"SQLite error: {exc}", file=sys.stderr)
        return 1

    report_text = "\n".join(lines) + "\n"
    report_path.write_text(report_text, encoding="utf-8")
    print(report_text)
    print(f"Saved inspection report to: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
