"""Parse, preview, validate, and import the configured judicial interpretations."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from migrate_cross_ref_type import migrate


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data" / "legal_sources_civil_code.sqlite"
DEFAULT_CONFIG = ROOT / "config" / "judicial_interpretations.json"
REPORT_DIR = ROOT / "reports"
CN_DIGITS = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3,
    "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
CN_UNITS = {"十": 10, "百": 100, "千": 1000}
CN_NUM = r"[一二三四五六七八九十百千零〇两]+"
ARTICLE_START = re.compile(
    rf"^[ \t]*(?:[-*+]\s*)?(?:\*\*)?第(?P<base>{CN_NUM})条"
    rf"(?:之(?P<sub>{CN_NUM}))?(?:\*\*)?(?=[ \t\u3000]|$)"
)
ARTICLE_REF = re.compile(rf"第(?P<base>{CN_NUM})条(?:之(?P<sub>{CN_NUM}))?")
PREV_REF = re.compile(r"前条")
LAW_CONTEXT = re.compile(
    r"民法典|本解释|本法|民事诉讼法|消费者权益保护法|建筑法|担保法"
)
SECTION = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]*)?(?:第[一二三四五六七八九十百千万〇零两]+[章节编]|"
    r"[一二三四五六七八九十]+、)[ \t\u3000]*\S.*$"
)
SUBSECTION = re.compile(
    r"^[ \t]*(?:[-*+][ \t]*)?[（(][一二三四五六七八九十]+[）)][ \t]*[^。；：！？\n]{1,30}$"
)


@dataclass(frozen=True)
class Article:
    article_no: str
    article_no_sort: int
    chapter_path: tuple[str, ...]
    text: str
    sha256: str


@dataclass(frozen=True)
class CrossRef:
    to_law_id: str
    to_article_no: str
    char_offset: int
    ref_text: str
    ref_type: str


def chinese_number(value: str) -> int:
    if not value:
        raise ValueError("空中文数字")
    total = 0
    pending = 0
    for char in value:
        if char in CN_DIGITS:
            pending = CN_DIGITS[char]
        elif char in CN_UNITS:
            total += (pending or 1) * CN_UNITS[char]
            pending = 0
        else:
            raise ValueError(f"无法识别的中文数字：{value}")
    result = total + pending
    if result <= 0:
        raise ValueError(f"无效条号：{value}")
    return result


def article_number(base: str, sub: str | None) -> str:
    number = str(chinese_number(base))
    return f"{number}-{chinese_number(sub)}" if sub else number


def safe_project_path(path: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise ValueError(f"只允许读写项目目录内的路径：{resolved}") from exc
    return resolved


def strip_front_matter(text: str) -> tuple[str, dict[str, str]]:
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        return text, {}
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    if end is None:
        raise ValueError("front matter 缺少结束的 ---")
    metadata: dict[str, str] = {}
    for line in lines[1:end]:
        match = re.match(r"^([A-Za-z_][\w-]*):\s*(.*?)\s*$", line)
        if match:
            value = match.group(2).strip().strip("'\"")
            metadata[match.group(1)] = value
    return "".join(lines[end + 1:]), metadata


def parse_articles(body: str) -> tuple[Article, ...]:
    lines = body.splitlines(keepends=True)
    starts: list[tuple[int, re.Match[str]]] = []
    section_before: dict[int, tuple[str, ...]] = {}
    section_stack: list[str] = []
    for index, line in enumerate(lines):
        match = ARTICLE_START.match(line.rstrip("\r\n"))
        if match:
            starts.append((index, match))
            section_before[index] = tuple(section_stack)
            continue
        stripped_line = line.rstrip("\r\n")
        section = SECTION.match(stripped_line)
        if section:
            title = section.group(0).strip().lstrip("#").strip()
            title = re.sub(r"、[ \t\u3000]+", "、", title)
            section_stack = [title]
            continue
        subsection = SUBSECTION.match(stripped_line)
        if subsection:
            sub_title = re.sub(r"^[ \t]*[-*+][ \t]*", "", stripped_line.strip())
            section_stack = [section_stack[0], sub_title] if section_stack else [sub_title]

    articles: list[Article] = []
    for i, (line_index, match) in enumerate(starts):
        end_index = starts[i + 1][0] if i + 1 < len(starts) else len(lines)
        segment = "".join(lines[line_index:end_index]).rstrip()
        # Chapter/subsection labels between neighboring articles belong to neither article.
        segment_lines = segment.splitlines(keepends=True)
        while len(segment_lines) > 1 and not segment_lines[-1].strip():
            segment_lines.pop()
        while len(segment_lines) > 1 and (
            SECTION.match(segment_lines[-1].rstrip("\r\n"))
            or SUBSECTION.match(segment_lines[-1].rstrip("\r\n"))
        ):
            segment_lines.pop()
            while len(segment_lines) > 1 and not segment_lines[-1].strip():
                segment_lines.pop()
        segment = "".join(segment_lines).rstrip()
        base = chinese_number(match.group("base"))
        sub = match.group("sub")
        no = f"{base}-{chinese_number(sub)}" if sub else str(base)
        articles.append(
            Article(
                article_no=no,
                article_no_sort=base,
                chapter_path=section_before.get(line_index, ()),
                text=segment,
                sha256=hashlib.sha256(segment.encode("utf-8")).hexdigest(),
            )
        )
    if not articles:
        raise ValueError("没有识别到条文；支持 `第一条`、`- **第一条**` 格式")
    numbers = [item.article_no for item in articles]
    duplicates = sorted({n for n in numbers if numbers.count(n) > 1})
    if duplicates:
        raise ValueError(f"文件内条号重复：{duplicates}")
    return tuple(articles)


def header_end(article: Article) -> int:
    first_line = article.text.splitlines(keepends=True)[0]
    match = ARTICLE_START.match(first_line.rstrip("\r\n"))
    return match.end() if match else 0


def extract_refs(
    article: Article, previous_article: str | None, law_id: str
) -> tuple[CrossRef, ...]:
    refs: list[CrossRef] = []
    own_header_end = header_end(article)
    for match in PREV_REF.finditer(article.text):
        if match.start() < own_header_end:
            continue
        if previous_article is not None:
            refs.append(CrossRef(
                to_law_id="", to_article_no=previous_article,
                char_offset=match.start(), ref_text=match.group(0),
                ref_type="prev_article",
            ))

    matches = list(ARTICLE_REF.finditer(article.text))
    boundaries = [-1]
    boundaries.extend(m.end() for m in re.finditer(r"[。！？；\n]", article.text))
    boundaries.append(len(article.text))
    for match in matches:
        if match.start() < own_header_end:
            continue
        start = max(boundary for boundary in boundaries if boundary <= match.start()) + 1
        context = article.text[start:match.start()]
        mentions = list(LAW_CONTEXT.finditer(context))
        if not mentions:
            continue
        to_no = article_number(match.group("base"), match.group("sub"))
        context_law = mentions[-1].group(0)
        if context_law == "民法典":
            refs.append(CrossRef(
                to_law_id="civil-code-cn", to_article_no=to_no,
                char_offset=match.start(), ref_text=match.group(0),
                ref_type="judicial_interp",
            ))
        elif context_law == "本解释":
            refs.append(CrossRef(
                to_law_id=law_id, to_article_no=to_no,
                char_offset=match.start(), ref_text=match.group(0),
                ref_type="explicit_ref",
            ))

    # Expand an explicit closed interval such as “第五百一十条至第五百一十二条”.
    expanded: list[CrossRef] = []
    refs_by_offset = {ref.char_offset: ref for ref in refs}
    ordered_matches = [m for m in matches if m.start() >= own_header_end]
    for ref in refs:
        expanded.append(ref)
    for left, right in zip(ordered_matches, ordered_matches[1:]):
        if not re.fullmatch(r"\s*(?:至|到|至第)\s*", article.text[left.end():right.start()]):
            continue
        left_ref = refs_by_offset.get(left.start())
        right_ref = refs_by_offset.get(right.start())
        if not left_ref or not right_ref or left_ref.ref_type != "judicial_interp":
            continue
        a = chinese_number(left.group("base"))
        b = chinese_number(right.group("base"))
        if right.group("sub") or left.group("sub") or b < a or b - a > 100:
            continue
        range_text = article.text[left.start():right.end()]
        expanded = [r for r in expanded if r.char_offset not in (left.start(), right.start())]
        for number in range(a, b + 1):
            expanded.append(CrossRef(
                to_law_id="civil-code-cn", to_article_no=str(number),
                char_offset=left.start(), ref_text=range_text,
                ref_type="judicial_interp",
            ))
    unique: dict[tuple[Any, ...], CrossRef] = {}
    for ref in expanded:
        key = (ref.to_law_id, ref.to_article_no, ref.char_offset, ref.ref_type)
        unique[key] = ref
    return tuple(sorted(unique.values(), key=lambda item: (item.char_offset, item.to_article_no)))


def load_config(path: Path) -> list[dict[str, Any]]:
    config = json.loads(path.read_text(encoding="utf-8"))
    sources = config.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("配置必须包含非空 sources 数组")
    ids: set[str] = set()
    for source in sources:
        for required in ("source_file", "law_id", "title", "base_effective_from"):
            if not source.get(required):
                raise ValueError(f"来源配置缺少 {required}: {source}")
        if source["law_id"] in ids:
            raise ValueError(f"law_id 重复：{source['law_id']}")
        ids.add(source["law_id"])
        date.fromisoformat(source["base_effective_from"])
        if source.get("enacted_on"):
            date.fromisoformat(source["enacted_on"])
    return sources


def prepare(db: sqlite3.Connection, sources: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    prepared: list[dict[str, Any]] = []
    problems: list[str] = []
    known_targets = {
        row[0] for row in db.execute(
            "SELECT article_no FROM legal_article_versions WHERE law_id = 'civil-code-cn'"
        )
    }
    for source in sources:
        source_path = safe_project_path(ROOT / source["source_file"])
        if not source_path.is_file():
            raise ValueError(f"源文件不存在：{source_path}")
        raw = source_path.read_text(encoding="utf-8")
        body, frontmatter = strip_front_matter(raw)
        articles = parse_articles(body)
        previous: str | None = None
        rows = []
        refs_total = 0
        unresolved: list[dict[str, Any]] = []
        for article in articles:
            refs = extract_refs(article, previous, source["law_id"])
            for ref in refs:
                if ref.ref_type == "judicial_interp" and ref.to_article_no not in known_targets:
                    unresolved.append({
                        "from_article_no": article.article_no,
                        "to_article_no": ref.to_article_no,
                        "ref_text": ref.ref_text,
                        "char_offset": ref.char_offset,
                    })
            refs_total += len(refs)
            rows.append((article, refs))
            previous = article.article_no
        prepared.append({
            "source": source,
            "source_path": str(source_path.relative_to(ROOT)),
            "source_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
            "frontmatter": frontmatter,
            "articles": rows,
            "article_count": len(rows),
            "cross_ref_count": refs_total,
            "judicial_interp_ref_count": sum(
                ref.ref_type == "judicial_interp" for _, refs in rows for ref in refs
            ),
            "prev_article_ref_count": sum(
                ref.ref_type == "prev_article" for _, refs in rows for ref in refs
            ),
            "internal_ref_count": sum(
                ref.ref_type == "explicit_ref" for _, refs in rows for ref in refs
            ),
            "unresolved_targets": unresolved,
        })
        if unresolved:
            problems.append(
                f"{source['source_file']}: {len(unresolved)} 个司法解释引用目标不在当前民法典版本中"
            )
    return prepared, problems


def backup_database(db_path: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = safe_project_path(ROOT / "data" / "backups" / f"legal_sources_before_import_{stamp}.sqlite")
    backup.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(db_path, backup)
    return backup


def source_identity(connection: sqlite3.Connection, source: dict[str, Any]) -> None:
    existing = connection.execute(
        "SELECT * FROM legal_sources WHERE law_id = ?", (source["law_id"],)
    ).fetchone()
    fields = {
        "title": source["title"],
        "short_title": source.get("short_title"),
        "enacting_body": source.get("enacting_body"),
        "enacted_on": source.get("enacted_on"),
        "base_effective_from": source["base_effective_from"],
    }
    if existing is None:
        connection.execute(
            "INSERT INTO legal_sources(law_id,title,short_title,enacting_body,enacted_on,base_effective_from) "
            "VALUES(?,?,?,?,?,?)",
            (source["law_id"], fields["title"], fields["short_title"], fields["enacting_body"],
             fields["enacted_on"], fields["base_effective_from"]),
        )
        return
    conflicts = [key for key, value in fields.items() if existing[key] != value]
    if conflicts:
        raise ValueError(f"法源 {source['law_id']} 已存在但身份字段不一致：{conflicts}")


def apply_import(db_path: Path, prepared: list[dict[str, Any]]) -> tuple[dict[str, int], dict[str, int | bool]]:
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    counts = {"articles_inserted": 0, "articles_unchanged": 0, "refs_inserted": 0}
    migration: dict[str, int | bool] = {}
    try:
        with connection:
            migration = migrate(connection)
            for entry in prepared:
                source = entry["source"]
                source_identity(connection, source)
                for article, refs in entry["articles"]:
                    version_id = f"{source['law_id']}:{article.article_no}:v1"
                    existing = connection.execute(
                        "SELECT text FROM legal_article_versions WHERE version_id = ?",
                        (version_id,),
                    ).fetchone()
                    if existing and existing["text"] != article.text:
                        raise ValueError(
                            f"{version_id} 已存在但正文不同；拒绝静默覆盖，请制定版本迁移。"
                        )
                    if existing is None:
                        connection.execute(
                            "INSERT INTO legal_article_versions "
                            "(version_id,law_id,article_no,article_no_sort,chapter_path_json,text) "
                            "VALUES(?,?,?,?,?,?)",
                            (version_id, source["law_id"], article.article_no,
                             article.article_no_sort,
                             json.dumps(list(article.chapter_path), ensure_ascii=False),
                             article.text),
                        )
                        counts["articles_inserted"] += 1
                    else:
                        counts["articles_unchanged"] += 1
                    for ref in refs:
                        if ref.ref_type == "judicial_interp" and connection.execute(
                            "SELECT 1 FROM legal_article_versions WHERE law_id=? AND article_no=? LIMIT 1",
                            (ref.to_law_id, ref.to_article_no),
                        ).fetchone() is None:
                            continue
                        target_law_id = ref.to_law_id or source["law_id"]
                        ref_id = hashlib.sha256(
                            f"{version_id}:{target_law_id}:{ref.to_article_no}:"
                            f"{ref.char_offset}:{ref.ref_type}".encode("utf-8")
                        ).hexdigest()[:24]
                        cursor = connection.execute(
                            "INSERT OR IGNORE INTO legal_cross_refs "
                            "(ref_id,from_version_id,to_law_id,to_article_no,char_offset,ref_text,ref_type) "
                            "VALUES(?,?,?,?,?,?,?)",
                            (ref_id, version_id, target_law_id, ref.to_article_no,
                             ref.char_offset, ref.ref_text, ref.ref_type),
                        )
                        counts["refs_inserted"] += max(cursor.rowcount, 0)
    finally:
        connection.close()
    return counts, migration


def report_data(prepared: list[dict[str, Any]], problems: list[str], mode: str) -> dict[str, Any]:
    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": mode,
        "sources": [
            {
                "source_file": item["source_path"],
                "law_id": item["source"]["law_id"],
                "title": item["source"]["title"],
                "articles": item["article_count"],
                "cross_refs": item["cross_ref_count"],
                "judicial_interp_refs": item["judicial_interp_ref_count"],
                "prev_article_refs": item["prev_article_ref_count"],
                "internal_refs": item["internal_ref_count"],
                "unresolved_targets": item["unresolved_targets"],
            }
            for item in prepared
        ],
        "problems": problems,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="备份数据库并实际写入")
    mode.add_argument("--dry-run", action="store_true", help="只解析并输出预览（默认）")
    args = parser.parse_args()
    db_path = safe_project_path(args.db)
    config_path = safe_project_path(args.config)
    if not db_path.is_file():
        parser.error(f"数据库不存在：{db_path}")
    sources = load_config(config_path)
    connection = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        prepared, problems = prepare(connection, sources)
    finally:
        connection.close()

    print("解析预览")
    for item in prepared:
        print(
            f"{item['source_path']}: 条文 {item['article_count']}，"
            f"司法解释→民法典引用 {item['judicial_interp_ref_count']}，"
            f"前条指代 {item['prev_article_ref_count']}，"
            f"解释内部引用 {item['internal_ref_count']}，"
            f"待核验目标 {len(item['unresolved_targets'])}"
        )
    if problems:
        for problem in problems:
            print(f"待核验：{problem}")

    if args.apply:
        backup = backup_database(db_path)
        applied, migration = apply_import(db_path, prepared)
        print(f"备份：{backup.relative_to(ROOT)}")
        print(f"迁移：{migration}")
        print(f"写入结果：{applied}")
        mode_name = "applied"
    else:
        print("预览模式；数据库未修改。加 --apply 执行迁移和导入。")
        mode_name = "dry-run"

    report = report_data(prepared, problems, mode_name)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = safe_project_path(REPORT_DIR / f"judicial_interpretations_{mode_name}.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"报告：{report_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
