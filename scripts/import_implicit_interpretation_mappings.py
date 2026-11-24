"""Import reviewed topic-level links from the configured mapping JSON."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from migrate_cross_ref_type import migrate


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data" / "legal_sources_civil_code.sqlite"
DEFAULT_CONFIG = ROOT / "config" / "implicit_interpretation_mappings.json"
REPORT_DIR = ROOT / "reports"


def project_path(path: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise ValueError(f"只允许读写项目目录内的路径：{resolved}") from exc
    return resolved


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != "1.0":
        raise ValueError("不支持的隐式映射配置版本")
    if config.get("ref_type") != "topic_interp":
        raise ValueError("ref_type 必须为 topic_interp")
    if not config.get("target_law_id"):
        raise ValueError("配置必须包含 target_law_id")

    batches = config.get("batches")
    if batches is None and config.get("law_id") and config.get("mappings"):
        # Backward compatibility with the first-stage single-law config.
        batches = [{
            "law_id": config["law_id"],
            "excluded_articles": [],
            "mappings": config["mappings"],
        }]
    if not isinstance(batches, list) or not batches:
        raise ValueError("配置必须包含非空 batches 数组")

    seen_laws: set[str] = set()
    seen_edges: set[tuple[str, str, str]] = set()
    for batch in batches:
        law_id = batch.get("law_id")
        mappings = batch.get("mappings")
        excluded = [str(n) for n in batch.get("excluded_articles", [])]
        if not law_id or not isinstance(mappings, list):
            raise ValueError(f"批次缺少 law_id 或 mappings：{batch}")
        if law_id in seen_laws:
            raise ValueError(f"重复的 law_id 批次：{law_id}")
        seen_laws.add(law_id)
        if len(excluded) != len(set(excluded)):
            raise ValueError(f"排除条号重复：{law_id}")
        source_articles: set[str] = set()
        for mapping in mappings:
            article_no = str(mapping.get("article_no", ""))
            targets = [str(target) for target in mapping.get("to_articles", [])]
            if not article_no or not targets:
                raise ValueError(f"映射缺少源条号或目标条号：{mapping}")
            if article_no in source_articles:
                raise ValueError(f"同批次源条文重复：{law_id}:{article_no}")
            source_articles.add(article_no)
            if article_no in excluded:
                raise ValueError(f"条文同时被映射和排除：{law_id}:{article_no}")
            marker = mapping.get("ref_text", "")
            if not (marker.startswith("[实质解释:") and marker.endswith("]")):
                raise ValueError(f"ref_text 格式错误：{marker}")
            if len(targets) != len(set(targets)):
                raise ValueError(f"目标条号重复：{law_id}:{article_no}")
            for target in targets:
                key = (law_id, article_no, target)
                if key in seen_edges:
                    raise ValueError(f"重复映射：{key}")
                seen_edges.add(key)
    config["batches"] = batches
    return config


def make_ref_id(
    from_version_id: str,
    to_law_id: str,
    to_article_no: str,
    char_offset: int,
    ref_type: str,
) -> str:
    raw = f"{from_version_id}|{to_law_id}|{to_article_no}|{char_offset}|{ref_type}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def prepare(connection: sqlite3.Connection, config: dict[str, Any]) -> list[dict[str, Any]]:
    prepared = []
    for batch in config["batches"]:
        law_id = batch["law_id"]
        articles = {
            str(row[0]) for row in connection.execute(
                "SELECT article_no FROM legal_article_versions WHERE law_id=?",
                (law_id,),
            )
        }
        mapped = {str(item["article_no"]) for item in batch["mappings"]}
        excluded = {str(item) for item in batch.get("excluded_articles", [])}
        missing_exclusions = excluded - articles
        missing_mappings = mapped - articles
        if missing_exclusions or missing_mappings:
            raise ValueError(
                f"{law_id} 存在不存在的源条号："
                f"excluded={sorted(missing_exclusions)}, mapped={sorted(missing_mappings)}"
            )
        explicit = {
            str(row[0]) for row in connection.execute(
                "SELECT DISTINCT v.article_no FROM legal_article_versions v "
                "JOIN legal_cross_refs c ON c.from_version_id=v.version_id "
                "WHERE v.law_id=? AND c.to_law_id=? AND c.ref_type='judicial_interp'",
                (law_id, config["target_law_id"]),
            )
        }
        uncovered = articles - mapped - excluded - explicit
        if uncovered:
            raise ValueError(f"{law_id} 条文未映射、未显式关联且未排除：{sorted(uncovered)}")

        for mapping in batch["mappings"]:
            from_id = f"{law_id}:{mapping['article_no']}:v1"
            if connection.execute(
                "SELECT 1 FROM legal_article_versions WHERE version_id=? AND law_id=?",
                (from_id, law_id),
            ).fetchone() is None:
                raise ValueError(f"源条文不存在：{from_id}")
            for target in mapping["to_articles"]:
                to_no = str(target)
                to_id = f"{config['target_law_id']}:{to_no}:v1"
                if connection.execute(
                    "SELECT 1 FROM legal_article_versions WHERE version_id=? AND law_id=?",
                    (to_id, config["target_law_id"]),
                ).fetchone() is None:
                    raise ValueError(f"目标条文不存在：{to_id}")
                prepared.append({
                    "from_version_id": from_id,
                    "to_law_id": config["target_law_id"],
                    "to_article_no": to_no,
                    "char_offset": 0,
                    "ref_text": mapping["ref_text"],
                    "ref_type": config["ref_type"],
                    "rule_layer": mapping.get("rule_layer"),
                    "reason": mapping.get("reason"),
                    "source_law_id": law_id,
                })
    return prepared


def create_backup(db_path: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = project_path(ROOT / "data" / "backups" / f"legal_sources_before_topic_mappings_{timestamp}.sqlite")
    backup.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(db_path, backup)
    return backup


def apply_edges(db_path: Path, edges: list[dict[str, Any]]) -> dict[str, int]:
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    inserted = 0
    unchanged = 0
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        with connection:
            migrate(connection)
            for edge in edges:
                ref_id = make_ref_id(
                    edge["from_version_id"], edge["to_law_id"],
                    edge["to_article_no"], edge["char_offset"], edge["ref_type"],
                )
                existing = connection.execute(
                    "SELECT ref_id, ref_text, char_offset FROM legal_cross_refs "
                    "WHERE from_version_id=? AND to_law_id=? AND to_article_no=? AND ref_type=?",
                    (edge["from_version_id"], edge["to_law_id"], edge["to_article_no"], edge["ref_type"]),
                ).fetchone()
                if existing:
                    if (existing[0], existing[1], existing[2]) != (
                        ref_id, edge["ref_text"], edge["char_offset"]
                    ):
                        raise ValueError(
                            "发现相同逻辑关系但 ID 或内容不同的记录："
                            f"{edge['from_version_id']} -> {edge['to_article_no']}"
                        )
                    unchanged += 1
                    continue
                connection.execute(
                    "INSERT INTO legal_cross_refs "
                    "(ref_id,from_version_id,to_law_id,to_article_no,char_offset,ref_text,ref_type) "
                    "VALUES(?,?,?,?,?,?,?)",
                    (ref_id, edge["from_version_id"], edge["to_law_id"],
                     edge["to_article_no"], edge["char_offset"], edge["ref_text"], edge["ref_type"]),
                )
                inserted += 1
    finally:
        connection.close()
    return {"inserted": inserted, "unchanged": unchanged}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="备份数据库并写入映射")
    mode.add_argument("--dry-run", action="store_true", help="只校验配置（默认）")
    args = parser.parse_args()
    db_path = project_path(args.db)
    config_path = project_path(args.config)
    if not db_path.is_file():
        parser.error(f"数据库不存在：{db_path}")

    config = load_config(config_path)
    connection = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        edges = prepare(connection, config)
    finally:
        connection.close()

    print(f"映射批次：{len(config['batches'])}")
    print(f"映射源条文：{sum(len(batch['mappings']) for batch in config['batches'])}")
    print(f"目标关联边：{len(edges)}")
    print("已核对全部源版本和目标民法典版本存在，ref_type=topic_interp，char_offset=0。")
    result = {"inserted": 0, "unchanged": len(edges)}
    backup = None
    mode_name = "dry-run"
    if args.apply:
        backup = create_backup(db_path)
        result = apply_edges(db_path, edges)
        mode_name = "applied"
        print(f"写入结果：{result}")
        print(f"数据库备份：{backup.relative_to(ROOT)}")
    else:
        print("预览模式；数据库未修改。加 --apply 执行导入。")

    report = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": mode_name,
        "batch_count": len(config["batches"]),
        "mapping_count": sum(len(batch["mappings"]) for batch in config["batches"]),
        "edge_count": len(edges),
        "inserted": result["inserted"],
        "unchanged": result["unchanged"],
        "batches": [
            {
                "law_id": batch["law_id"],
                "mapping_count": len(batch["mappings"]),
                "excluded_articles": batch.get("excluded_articles", []),
            }
            for batch in config["batches"]
        ],
        "review_notes": config.get("review_notes", []),
        "edges": edges,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = project_path(REPORT_DIR / f"{config_path.stem}_{mode_name}.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"报告：{report_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
