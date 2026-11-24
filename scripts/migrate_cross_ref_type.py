"""Add and maintain the legal_cross_refs.ref_type column in the local DB."""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data" / "legal_sources_civil_code.sqlite"
ALLOWED_TYPES = {"explicit_ref", "prev_article", "judicial_interp", "topic_interp"}


def migrate(connection: sqlite3.Connection) -> dict[str, int | bool]:
    connection.execute("PRAGMA foreign_keys = ON")
    columns = {
        row["name"]: row
        for row in connection.execute("PRAGMA table_info(legal_cross_refs)")
    }
    if not columns:
        raise RuntimeError("数据库中不存在 legal_cross_refs 表")

    added = "ref_type" not in columns
    if not added:
        column = columns["ref_type"]
        default = str(column["dflt_value"]).strip("'\"") if column["dflt_value"] is not None else None
        if (str(column["type"]).upper() != "TEXT" or int(column["notnull"]) != 1
                or default != "explicit_ref"):
            raise RuntimeError(
                "现有 ref_type 列定义与预期不兼容："
                f"type={column['type']}, notnull={column['notnull']}, default={column['dflt_value']}"
            )
    if added:
        connection.execute(
            "ALTER TABLE legal_cross_refs "
            "ADD COLUMN ref_type TEXT NOT NULL DEFAULT 'explicit_ref'"
        )

    # 只按原始引用文本重分类，不依赖行号或当前记录总数。
    previous = connection.execute(
        "UPDATE legal_cross_refs SET ref_type = 'prev_article' "
        "WHERE ref_text = '前条' AND ref_type <> 'prev_article'"
    ).rowcount
    placeholders = ",".join("?" for _ in ALLOWED_TYPES)
    invalid = connection.execute(
        "SELECT ref_id, ref_type FROM legal_cross_refs "
        f"WHERE ref_type NOT IN ({placeholders}) OR ref_type IS NULL LIMIT 10",
        tuple(sorted(ALLOWED_TYPES)),
    ).fetchall()
    if invalid:
        raise RuntimeError(f"发现不支持的 ref_type 值：{[tuple(r) for r in invalid]}")

    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_cross_ref_target_type "
        "ON legal_cross_refs(to_law_id, to_article_no, ref_type)"
    )

    return {"column_added": added, "previous_rows_reclassified": previous}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    args = parser.parse_args()
    db = args.db.resolve()
    if not db.is_file():
        parser.error(f"数据库不存在：{db}")
    connection = sqlite3.connect(db)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            result = migrate(connection)
    finally:
        connection.close()
    print(f"数据库：{db}")
    print(f"新增 ref_type 字段：{result['column_added']}")
    print(f"重分类为 prev_article：{result['previous_rows_reclassified']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
