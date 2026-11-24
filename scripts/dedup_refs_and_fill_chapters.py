"""Deduplicate legal_cross_refs edges and fill empty chapter_path_json entries.

Supports --dry-run (default) and --apply:
- Creates an atomic SQLite backup in data/backups/ before applying changes.
- Deduplicates legal_cross_refs by (from_version_id, to_law_id, to_article_no),
  keeping the highest-priority ref_type and earliest char_offset, and adds
  UNIQUE INDEX uq_cross_ref_edge to prevent future duplicate target edges.
- Populates empty chapter_path_json ('[]') for the 3 chapter-less judicial
  interpretations using config/supplemental_chapter_paths.json.
- Verifies zero duplicate target edges, zero empty chapter_path_json, and
  100% cross-ref offset/target integrity, and writes an audit report to reports/.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data" / "legal_sources_civil_code.sqlite"
DEFAULT_CONFIG = ROOT / "config" / "supplemental_chapter_paths.json"
DEFAULT_BACKUP_DIR = ROOT / "data" / "backups"
DEFAULT_REPORT_DIR = ROOT / "reports"

REF_TYPE_PRIORITY = {
    "judicial_interp": 0,
    "explicit_ref": 1,
    "prev_article": 2,
    "topic_interp": 3,
}


def backup_sqlite(src_db: Path, backup_dir: Path) -> Path:
    backup_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    dst = backup_dir / f"legal_sources_before_dedup_chapters_{ts}.sqlite"
    src_conn = sqlite3.connect(f"file:{src_db}?mode=ro", uri=True)
    dst_conn = sqlite3.connect(dst)
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()
    return dst


def load_chapter_map(config_path: Path) -> dict[tuple[str, int], list[str]]:
    data = json.loads(config_path.read_text(encoding="utf-8"))
    mapping: dict[tuple[str, int], list[str]] = {}
    for law_id, spec in data["laws"].items():
        for sec in spec["sections"]:
            start = int(sec["from"])
            end = int(sec["to"])
            path = list(sec["chapter_path"])
            if start > end or not path:
                raise ValueError(f"Invalid section range in {law_id}: {sec}")
            for art_no in range(start, end + 1):
                key = (law_id, art_no)
                if key in mapping:
                    raise ValueError(f"Overlapping article mapping for {key}")
                mapping[key] = path
    return mapping


def plan_dedup_refs(conn: sqlite3.Connection) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = conn.execute(
        "SELECT ref_id, from_version_id, to_law_id, to_article_no, char_offset, ref_text, ref_type "
        "FROM legal_cross_refs"
    ).fetchall()

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in rows:
        key = (r["from_version_id"], r["to_law_id"], r["to_article_no"])
        grouped.setdefault(key, []).append(dict(r))

    kept_records: list[dict[str, Any]] = []
    deleted_records: list[dict[str, Any]] = []

    for key, items in sorted(grouped.items()):
        if len(items) <= 1:
            continue
        items_sorted = sorted(
            items,
            key=lambda x: (
                REF_TYPE_PRIORITY.get(x["ref_type"], 99),
                x["char_offset"],
                x["ref_id"],
            ),
        )
        kept_records.append(items_sorted[0])
        deleted_records.extend(items_sorted[1:])

    return kept_records, deleted_records


def plan_chapter_fills(
    conn: sqlite3.Connection, chapter_map: dict[tuple[str, int], list[str]]
) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT version_id, law_id, article_no, article_no_sort, chapter_path_json "
        "FROM legal_article_versions "
        "ORDER BY law_id, article_no_sort"
    ).fetchall()

    updates: list[dict[str, Any]] = []
    for r in rows:
        key = (r["law_id"], int(r["article_no_sort"]))
        is_empty = r["chapter_path_json"] in (None, "", "[]")
        if key in chapter_map:
            new_json = json.dumps(chapter_map[key], ensure_ascii=False)
            if r["chapter_path_json"] != new_json:
                updates.append(
                    {
                        "version_id": r["version_id"],
                        "law_id": r["law_id"],
                        "article_no": r["article_no"],
                        "old_chapter_path_json": r["chapter_path_json"],
                        "new_chapter_path_json": new_json,
                    }
                )
        elif is_empty:
            raise RuntimeError(f"Unmapped empty chapter_path_json article: {r['version_id']}")

    return updates


def verify_database(conn: sqlite3.Connection) -> dict[str, Any]:
    total_articles = conn.execute("SELECT COUNT(*) FROM legal_article_versions").fetchone()[0]
    total_refs = conn.execute("SELECT COUNT(*) FROM legal_cross_refs").fetchone()[0]

    empty_chapters = conn.execute(
        "SELECT COUNT(*) FROM legal_article_versions "
        "WHERE chapter_path_json IS NULL OR chapter_path_json IN ('', '[]')"
    ).fetchone()[0]

    dup_edges = conn.execute(
        "SELECT COUNT(*) FROM ("
        "  SELECT from_version_id, to_law_id, to_article_no "
        "  FROM legal_cross_refs "
        "  GROUP BY from_version_id, to_law_id, to_article_no "
        "  HAVING COUNT(*) > 1"
        ")"
    ).fetchone()[0]

    unique_index_exists = (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='index' AND name='uq_cross_ref_edge'"
        ).fetchone()
        is not None
    )

    # Verify all remaining cross_refs offsets and targets
    text_by_vid = {
        r["version_id"]: r["text"]
        for r in conn.execute("SELECT version_id, text FROM legal_article_versions")
    }
    article_keys = {
        (r["law_id"], r["article_no"])
        for r in conn.execute("SELECT law_id, article_no FROM legal_article_versions")
    }
    bad_offsets = 0
    dangling_targets = 0
    for ref in conn.execute("SELECT * FROM legal_cross_refs"):
        if (ref["to_law_id"], ref["to_article_no"]) not in article_keys:
            dangling_targets += 1
        if ref["ref_type"] == "topic_interp":
            continue
        t = text_by_vid[ref["from_version_id"]]
        off = ref["char_offset"]
        rt = ref["ref_text"]
        if t[off : off + len(rt)] != rt:
            bad_offsets += 1

    # Verify every chapter_path_json parses as non-empty JSON list of strings
    invalid_chapter_json = 0
    for (cp,) in conn.execute("SELECT chapter_path_json FROM legal_article_versions"):
        try:
            parsed = json.loads(cp)
            if not isinstance(parsed, list) or not parsed or not all(isinstance(x, str) and x.strip() for x in parsed):
                invalid_chapter_json += 1
        except Exception:
            invalid_chapter_json += 1

    passed = (
        total_articles == 1508
        and empty_chapters == 0
        and dup_edges == 0
        and unique_index_exists
        and bad_offsets == 0
        and dangling_targets == 0
        and invalid_chapter_json == 0
    )
    return {
        "total_articles": total_articles,
        "total_cross_refs": total_refs,
        "empty_chapters_count": empty_chapters,
        "duplicate_edges_count": dup_edges,
        "unique_index_exists": unique_index_exists,
        "bad_offsets_count": bad_offsets,
        "dangling_targets_count": dangling_targets,
        "invalid_chapter_json_count": invalid_chapter_json,
        "passed": passed,
    }


def run(
    db_path: Path, config_path: Path, apply: bool, backup_dir: Path, report_dir: Path
) -> dict[str, Any]:
    chapter_map = load_chapter_map(config_path)
    backup_path: Path | None = None
    if apply:
        backup_path = backup_sqlite(db_path, backup_dir)

    conn = sqlite3.connect(db_path) if apply else sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row

    try:
        kept_refs, deleted_refs = plan_dedup_refs(conn)
        chapter_updates = plan_chapter_fills(conn, chapter_map)

        verification: dict[str, Any] | None = None
        if apply:
            with conn:
                conn.execute("PRAGMA foreign_keys = ON")
                if deleted_refs:
                    conn.executemany(
                        "DELETE FROM legal_cross_refs WHERE ref_id = ?",
                        [(r["ref_id"],) for r in deleted_refs],
                    )
                conn.execute(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_cross_ref_edge "
                    "ON legal_cross_refs(from_version_id, to_law_id, to_article_no)"
                )
                if chapter_updates:
                    conn.executemany(
                        "UPDATE legal_article_versions SET chapter_path_json = ? WHERE version_id = ?",
                        [(u["new_chapter_path_json"], u["version_id"]) for u in chapter_updates],
                    )
                verification = verify_database(conn)
                if not verification["passed"]:
                    raise RuntimeError(f"Post-apply verification failed: {verification}")
    finally:
        conn.close()

    by_law_counts: dict[str, int] = {}
    for u in chapter_updates:
        by_law_counts[u["law_id"]] = by_law_counts.get(u["law_id"], 0) + 1

    report: dict[str, Any] = {
        "mode": "apply" if apply else "dry-run",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "db_path": str(db_path),
        "config_path": str(config_path),
        "backup_path": str(backup_path) if backup_path else None,
        "summary": {
            "duplicate_groups_found": len(kept_refs),
            "duplicate_refs_deleted": len(deleted_refs),
            "chapter_paths_filled": len(chapter_updates),
            "chapter_paths_filled_by_law": by_law_counts,
        },
        "kept_duplicate_representatives": kept_refs,
        "deleted_duplicate_refs": deleted_refs,
        "chapter_updates": chapter_updates,
        "verification": verification,
    }

    report_dir.mkdir(parents=True, exist_ok=True)
    report_file = report_dir / (
        "dedup_refs_and_fill_chapters_applied.json"
        if apply
        else "dedup_refs_and_fill_chapters_dry-run.json"
    )
    report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    report["report_file"] = str(report_file)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--backup-dir", type=Path, default=DEFAULT_BACKUP_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--apply", action="store_true", help="Apply changes to the SQLite database")
    args = parser.parse_args()

    db = args.db.resolve()
    cfg = args.config.resolve()
    if not db.is_file():
        parser.error(f"Database not found: {db}")
    if not cfg.is_file():
        parser.error(f"Config not found: {cfg}")

    report = run(
        db_path=db,
        config_path=cfg,
        apply=args.apply,
        backup_dir=args.backup_dir.resolve(),
        report_dir=args.report_dir.resolve(),
    )
    s = report["summary"]
    print(f"Mode: {report['mode']}")
    print(f"DB: {report['db_path']}")
    if report["backup_path"]:
        print(f"Backup: {report['backup_path']}")
    print(f"Report: {report['report_file']}")
    print(
        f"Summary: dup_groups={s['duplicate_groups_found']}, "
        f"deleted_refs={s['duplicate_refs_deleted']}, "
        f"chapter_paths_filled={s['chapter_paths_filled']} ({s['chapter_paths_filled_by_law']})"
    )
    if report["verification"]:
        print("Verification:", json.dumps(report["verification"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
