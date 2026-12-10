"""Clean dirty annotations, chapter leakage, and Markdown list syntax in legal_sources_civil_code.sqlite.

Supports --dry-run (default) and --apply:
- Creates an atomic SQLite backup in data/backups/ before modifying the database.
- Removes personal study notes, stray symbols/bolding, and trailing section heading leakage (Class A, 16 records).
- Normalizes Markdown list formatting across the 5 Markdown-sourced judicial interpretations into unified plain text (Class B, 210 records).
- Mathematically remaps and verifies every affected legal_cross_refs.char_offset inside the same transaction.
- Writes a full audit report to reports/.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data" / "legal_sources_civil_code.sqlite"
DEFAULT_BACKUP_DIR = ROOT / "data" / "backups"
DEFAULT_REPORT_DIR = ROOT / "reports"

MD_JUDICIAL_INTERP_LAWS = {
    "civil-code-contract-general-interpretation-2023",
    "civil-code-security-system-interpretation-2020",
    "construction-contract-interpretation-2020-1",
    "housing-rental-contract-interpretation-2020",
    "sale-contract-interpretation-2020",
    "technology-contract-interpretation-2020",
}


def apply_span_edits(text: str, edits: list[tuple[int, int, str]]) -> tuple[str, list[int]]:
    """Apply non-overlapping (start, end, replacement) edits and return (new_text, old_to_new_index).

    old_to_new_index[i] maps character position i in `text` (for 0 <= i <= len(text))
    to its corresponding index in `new_text`.
    """
    sorted_edits = sorted(edits, key=lambda x: (x[0], x[1]))
    # Validate non-overlapping
    prev_end = 0
    for start, end, _ in sorted_edits:
        if start < prev_end or start > end or end > len(text):
            raise ValueError(f"Invalid or overlapping edit span: {(start, end)} (prev_end={prev_end})")
        prev_end = end

    out_parts: list[str] = []
    old_to_new: list[int] = [0] * (len(text) + 1)
    old_pos = 0
    new_pos = 0

    for start, end, repl in sorted_edits:
        # Copy untouched prefix [old_pos, start)
        if start > old_pos:
            chunk = text[old_pos:start]
            out_parts.append(chunk)
            for i in range(old_pos, start):
                old_to_new[i] = new_pos + (i - old_pos)
            new_pos += start - old_pos

        # Map edited region [start, end) to start of replacement
        for i in range(start, end):
            old_to_new[i] = new_pos
        if repl:
            out_parts.append(repl)
            new_pos += len(repl)
        old_pos = end

    # Copy remaining tail [old_pos, len(text))
    if old_pos < len(text):
        chunk = text[old_pos:]
        out_parts.append(chunk)
        for i in range(old_pos, len(text)):
            old_to_new[i] = new_pos + (i - old_pos)
        new_pos += len(text) - old_pos

    old_to_new[len(text)] = new_pos
    return "".join(out_parts), old_to_new


def compute_text_edits(version_id: str, law_id: str, text: str) -> tuple[list[tuple[int, int, str]], list[str]]:
    """Return deterministic span edits and human-readable reasons for a single article."""
    edits: list[tuple[int, int, str]] = []
    reasons: list[str] = []

    # --- Class A1: Civil Code personal study notes ---
    if version_id in {
        "civil-code-cn:21:v1",
        "civil-code-cn:37:v1",
        "civil-code-cn:75:v1",
        "civil-code-cn:155:v1",
        "civil-code-cn:168:v1",
        "civil-code-cn:169:v1",
        "civil-code-cn:171:v1",
        "civil-code-cn:184:v1",
        "civil-code-cn:205:v1",
        "civil-code-cn:279:v1",
        "civil-code-cn:312:v1",
    }:
        if version_id in {"civil-code-cn:205:v1", "civil-code-cn:312:v1"}:
            # Everything from \n<hr> to end of text is study notes
            m = re.search(r"\n<hr>[\s\S]*$", text)
            if m:
                edits.append((m.start(), m.end(), ""))
                reasons.append("remove_hr_study_note_block")
        else:
            # Inline /note or <hr>...note up to end of line
            for m in re.finditer(r"(?:<hr>|/)[^\n]*", text):
                edits.append((m.start(), m.end(), ""))
                reasons.append("remove_inline_study_note")

    # --- Class A2: Civil Code stray trailing hyphen / inline markdown bold ---
    if version_id == "civil-code-cn:303:v1" and text.endswith("-"):
        edits.append((len(text) - 1, len(text), ""))
        reasons.append("remove_stray_trailing_hyphen")

    if version_id in {"civil-code-cn:417:v1", "civil-code-cn:658:v1"}:
        for m in re.finditer(r"\*\*", text):
            edits.append((m.start(), m.end(), ""))
            reasons.append("remove_inline_markdown_bold")

    # --- Class A3: Trailing section/subsection heading leakage ---
    if version_id == "civil-code-contract-general-interpretation-2023:68:v1":
        m = re.search(r"\n\n## 九、\u3000附则$", text)
        if m:
            edits.append((m.start(), m.end(), ""))
            reasons.append("remove_leaked_section_heading")

    if version_id == "civil-code-security-system-interpretation-2020:36:v1":
        m = re.search(r"\n\n三、关于担保物权\n\n（一）担保合同与担保物权的效力$", text)
        if m:
            edits.append((m.start(), m.end(), ""))
            reasons.append("remove_leaked_section_heading")

    if version_id == "civil-code-security-system-interpretation-2020:45:v1":
        m = re.search(r"\n\n（二）不动产抵押$", text)
        if m:
            edits.append((m.start(), m.end(), ""))
            reasons.append("remove_leaked_subsection_heading")

    if version_id == "civil-code-security-system-interpretation-2020:52:v1":
        m = re.search(r"\n\n（三）动产与权利担保$", text)
        if m:
            edits.append((m.start(), m.end(), ""))
            reasons.append("remove_leaked_subsection_heading")

    # --- Class B: Systematic Markdown list normalization on 5 MD judicial interps ---
    if law_id in MD_JUDICIAL_INTERP_LAWS:
        # 1) Leading `- **第X条**　　` -> `第X条 `
        m_lead = re.match(r"^- \*\*(第[^*]+条)\*\*[\u3000 ]+", text)
        if m_lead:
            # Remove `- **` before article header
            edits.append((0, 4, ""))
            # Replace `**　　` after article header with a single ASCII space
            art_end = m_lead.end(1)
            edits.append((art_end, m_lead.end(), " "))
            reasons.append("normalize_md_article_header")

        # 2) Subsequent lines: `  - （一）` -> `（一）` and `  段落` -> `段落`
        for m_line in re.finditer(r"(?<=\n)(  - |  )(?=\S)", text):
            edits.append((m_line.start(1), m_line.end(1), ""))
            if m_line.group(1) == "  - ":
                reasons.append("normalize_md_bullet_item")
            else:
                reasons.append("normalize_md_paragraph_indent")

    # Deduplicate reasons while preserving order
    dedup_reasons = list(dict.fromkeys(reasons))
    return edits, dedup_reasons


def backup_sqlite(src_db: Path, backup_dir: Path) -> Path:
    backup_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    dst = backup_dir / f"legal_sources_before_dirty_cleanup_{ts}.sqlite"
    src_conn = sqlite3.connect(f"file:{src_db}?mode=ro", uri=True)
    dst_conn = sqlite3.connect(dst)
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()
    return dst


def verify_database(conn: sqlite3.Connection) -> dict[str, Any]:
    """Run full post-cleanup integrity checks across all 1,508 articles and 452 cross-refs."""
    rows = conn.execute(
        "SELECT version_id, law_id, article_no, article_no_sort, chapter_path_json, text "
        "FROM legal_article_versions ORDER BY law_id, article_no_sort"
    ).fetchall()
    text_by_vid = {r["version_id"]: r["text"] for r in rows}

    html_hits = []
    slash_hits = []
    md_hits = []
    trailing_hyphen_hits = []
    fullwidth_space_hits = []

    for r in rows:
        vid = r["version_id"]
        t = r["text"]
        if re.search(r"<[^>]+>", t):
            html_hits.append(vid)
        if "/" in t or "\\" in t:
            slash_hits.append(vid)
        if "**" in t or re.search(r"(?:^|\n)\s*-\s", t) or re.search(r"(?:^|\n)#+\s", t):
            md_hits.append(vid)
        if t.endswith("-"):
            trailing_hyphen_hits.append(vid)
        if "\u3000" in t:
            fullwidth_space_hits.append(vid)

    # Verify all cross_refs offsets & targets
    bad_offsets = []
    dangling_targets = []
    article_keys = {(r["law_id"], r["article_no"]) for r in rows}
    total_refs = 0
    for ref in conn.execute("SELECT * FROM legal_cross_refs"):
        total_refs += 1
        if (ref["to_law_id"], ref["to_article_no"]) not in article_keys:
            dangling_targets.append(ref["ref_id"])
        if ref["ref_type"] == "topic_interp":
            continue
        t = text_by_vid[ref["from_version_id"]]
        off = ref["char_offset"]
        rt = ref["ref_text"]
        actual = t[off : off + len(rt)]
        if actual != rt:
            bad_offsets.append(
                {
                    "ref_id": ref["ref_id"],
                    "from_version_id": ref["from_version_id"],
                    "char_offset": off,
                    "expected": rt,
                    "actual": actual,
                }
            )

    # Check Art 69 chapter_path_json
    art69_chap = conn.execute(
        "SELECT chapter_path_json FROM legal_article_versions "
        "WHERE version_id = 'civil-code-contract-general-interpretation-2023:69:v1'"
    ).fetchone()["chapter_path_json"]

    return {
        "total_articles": len(rows),
        "total_cross_refs": total_refs,
        "html_hits": html_hits,
        "slash_hits": slash_hits,
        "md_hits": md_hits,
        "trailing_hyphen_hits": trailing_hyphen_hits,
        "fullwidth_space_hits": fullwidth_space_hits,
        "bad_offsets_count": len(bad_offsets),
        "bad_offsets_sample": bad_offsets[:10],
        "dangling_targets_count": len(dangling_targets),
        "art69_chapter_path_json": art69_chap,
        "passed": (
            len(rows) == 1579
            and total_refs >= 466
            and not html_hits
            and not slash_hits
            and not md_hits
            and not trailing_hyphen_hits
            and not fullwidth_space_hits
            and not bad_offsets
            and not dangling_targets
            and art69_chap == json.dumps(["九、附则"], ensure_ascii=False)
        ),
    }


def run_cleanup(db_path: Path, apply: bool, backup_dir: Path, report_dir: Path) -> dict[str, Any]:
    backup_path: Path | None = None
    if apply:
        backup_path = backup_sqlite(db_path, backup_dir)

    conn = sqlite3.connect(db_path) if apply else sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row

    article_changes: list[dict[str, Any]] = []
    chapter_changes: list[dict[str, Any]] = []
    offset_updates: list[dict[str, Any]] = []

    try:
        rows = conn.execute(
            "SELECT version_id, law_id, article_no, article_no_sort, chapter_path_json, text "
            "FROM legal_article_versions ORDER BY law_id, article_no_sort"
        ).fetchall()

        refs_by_vid: dict[str, list[sqlite3.Row]] = {}
        for ref in conn.execute("SELECT * FROM legal_cross_refs"):
            refs_by_vid.setdefault(ref["from_version_id"], []).append(ref)

        pending_text_updates: list[tuple[str, str]] = []
        pending_chapter_updates: list[tuple[str, str]] = []
        pending_offset_updates: list[tuple[int, str]] = []

        for r in rows:
            vid = r["version_id"]
            law_id = r["law_id"]
            old_text = r["text"]

            edits, reasons = compute_text_edits(vid, law_id, old_text)
            if edits:
                new_text, old_to_new = apply_span_edits(old_text, edits)
                if new_text != old_text:
                    pending_text_updates.append((new_text, vid))
                    article_changes.append(
                        {
                            "version_id": vid,
                            "law_id": law_id,
                            "article_no": r["article_no"],
                            "reasons": reasons,
                            "old_len": len(old_text),
                            "new_len": len(new_text),
                            "old_text": old_text,
                            "new_text": new_text,
                        }
                    )

                    # Remap every non-topic_interp cross_ref on this article
                    for ref in refs_by_vid.get(vid, []):
                        if ref["ref_type"] == "topic_interp":
                            continue
                        old_off = ref["char_offset"]
                        rt = ref["ref_text"]
                        # Verify old offset before remapping
                        if old_text[old_off : old_off + len(rt)] != rt:
                            raise RuntimeError(
                                f"Pre-check offset mismatch on {ref['ref_id']} ({vid}): "
                                f"expected {rt!r}, got {old_text[old_off:old_off+len(rt)]!r}"
                            )
                        new_off = old_to_new[old_off]
                        if new_text[new_off : new_off + len(rt)] != rt:
                            raise RuntimeError(
                                f"Post-remap offset mismatch on {ref['ref_id']} ({vid}): "
                                f"old_off={old_off} -> new_off={new_off}, expected {rt!r}, "
                                f"got {new_text[new_off:new_off+len(rt)]!r}"
                            )
                        if new_off != old_off:
                            pending_offset_updates.append((new_off, ref["ref_id"]))
                            offset_updates.append(
                                {
                                    "ref_id": ref["ref_id"],
                                    "from_version_id": vid,
                                    "ref_type": ref["ref_type"],
                                    "ref_text": rt,
                                    "old_offset": old_off,
                                    "new_offset": new_off,
                                }
                            )

            # Fix Art 69 chapter_path_json and security interpretation subsection paths
            target_chap: str | None = None
            if vid == "civil-code-contract-general-interpretation-2023:69:v1":
                target_chap = json.dumps(["九、附则"], ensure_ascii=False)
            elif law_id == "civil-code-security-system-interpretation-2020":
                art_sort = int(r["article_no_sort"])
                if 37 <= art_sort <= 45:
                    target_chap = json.dumps(["三、关于担保物权", "（一）担保合同与担保物权的效力"], ensure_ascii=False)
                elif 46 <= art_sort <= 52:
                    target_chap = json.dumps(["三、关于担保物权", "（二）不动产抵押"], ensure_ascii=False)
                elif 53 <= art_sort <= 62:
                    target_chap = json.dumps(["三、关于担保物权", "（三）动产与权利担保"], ensure_ascii=False)
            if target_chap is not None and r["chapter_path_json"] != target_chap:
                pending_chapter_updates.append((target_chap, vid))
                chapter_changes.append(
                    {
                        "version_id": vid,
                        "old_chapter_path_json": r["chapter_path_json"],
                        "new_chapter_path_json": target_chap,
                    }
                )

        verification: dict[str, Any] | None = None
        if apply:
            with conn:
                conn.execute("PRAGMA foreign_keys = ON")
                conn.executemany(
                    "UPDATE legal_article_versions SET text = ? WHERE version_id = ?",
                    pending_text_updates,
                )
                conn.executemany(
                    "UPDATE legal_article_versions SET chapter_path_json = ? WHERE version_id = ?",
                    pending_chapter_updates,
                )
                conn.executemany(
                    "UPDATE legal_cross_refs SET char_offset = ? WHERE ref_id = ?",
                    pending_offset_updates,
                )
                verification = verify_database(conn)
                if not verification["passed"]:
                    raise RuntimeError(f"Post-cleanup verification failed: {verification}")
    finally:
        conn.close()

    # Build report (include full old/new text for Class A; summary for Class B to keep report readable)
    class_a_vids = {
        "civil-code-cn:21:v1", "civil-code-cn:37:v1", "civil-code-cn:75:v1",
        "civil-code-cn:155:v1", "civil-code-cn:168:v1", "civil-code-cn:169:v1",
        "civil-code-cn:171:v1", "civil-code-cn:184:v1", "civil-code-cn:205:v1",
        "civil-code-cn:279:v1", "civil-code-cn:303:v1", "civil-code-cn:312:v1",
        "civil-code-cn:417:v1", "civil-code-cn:658:v1",
        "civil-code-contract-general-interpretation-2023:68:v1",
        "civil-code-security-system-interpretation-2020:36:v1",
        "civil-code-security-system-interpretation-2020:45:v1",
        "civil-code-security-system-interpretation-2020:52:v1",
    }
    class_a_changes = [c for c in article_changes if c["version_id"] in class_a_vids]
    class_b_changes = [
        {k: v for k, v in c.items() if k not in ("old_text", "new_text")}
        for c in article_changes
        if c["version_id"] not in class_a_vids
    ]

    report: dict[str, Any] = {
        "mode": "apply" if apply else "dry-run",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "db_path": str(db_path),
        "backup_path": str(backup_path) if backup_path else None,
        "summary": {
            "total_article_text_updates": len(article_changes),
            "class_a_text_updates": len(class_a_changes),
            "class_b_md_only_updates": len(class_b_changes),
            "chapter_path_updates": len(chapter_changes),
            "cross_ref_offset_updates": len(offset_updates),
        },
        "class_a_changes": class_a_changes,
        "chapter_changes": chapter_changes,
        "class_b_changes_summary": class_b_changes,
        "offset_updates": offset_updates,
        "verification": verification,
    }

    report_dir.mkdir(parents=True, exist_ok=True)
    report_file = report_dir / (
        "dirty_articles_cleanup_applied.json" if apply else "dirty_articles_cleanup_dry-run.json"
    )
    report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    report["report_file"] = str(report_file)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--backup-dir", type=Path, default=DEFAULT_BACKUP_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--apply", action="store_true", help="Apply changes to the SQLite database")
    args = parser.parse_args()

    db = args.db.resolve()
    if not db.is_file():
        parser.error(f"Database not found: {db}")

    report = run_cleanup(db, apply=args.apply, backup_dir=args.backup_dir.resolve(), report_dir=args.report_dir.resolve())
    s = report["summary"]
    print(f"Mode: {report['mode']}")
    print(f"DB: {report['db_path']}")
    if report["backup_path"]:
        print(f"Backup: {report['backup_path']}")
    print(f"Report: {report['report_file']}")
    print(
        f"Summary: text_updates={s['total_article_text_updates']} "
        f"(class_a={s['class_a_text_updates']}, class_b_only={s['class_b_md_only_updates']}), "
        f"chapter_updates={s['chapter_path_updates']}, "
        f"offset_updates={s['cross_ref_offset_updates']}"
    )
    if report["verification"]:
        print("Verification:", json.dumps(report["verification"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
