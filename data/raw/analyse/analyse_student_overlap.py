from __future__ import annotations

import csv
import itertools
from pathlib import Path


RAW_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = Path(__file__).resolve().parent
BASE_FILE = "学生基本信息.csv"
OUTPUT_FILE = OUT_DIR / "用户重叠度分析.txt"

CSV_FILES = [
    "学生基本信息.csv",
    "25秋学生行为统计.csv",
    "25秋期末成绩.csv",
    "学分相关数据.csv",
    "直播相关数据.csv",
    "转学转专业相关数据.csv",
    "违纪相关.csv",
]

EXCLUDED_FILES = [
    "各分部开设课程及学分.csv",
]


def open_csv(path: Path):
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            handle = path.open("r", encoding=encoding, newline="")
            handle.readline()
            handle.seek(0)
            return handle
        except UnicodeDecodeError:
            handle.close()
    return path.open("r", encoding="gb18030", errors="replace", newline="")


def read_student_ids(path: Path) -> tuple[set[str], str | None]:
    with open_csv(path) as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration:
            return set(), "空文件"

        normalized_header = [column.strip().lstrip("\ufeff") for column in header]
        if "学号" not in normalized_header:
            return set(), "缺少学号列"

        id_index = normalized_header.index("学号")
        student_ids: set[str] = set()
        for row in reader:
            if id_index >= len(row):
                continue
            student_id = row[id_index].strip()
            if student_id:
                student_ids.add(student_id)
        return student_ids, None


def format_percent(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "0.00%"
    return f"{numerator / denominator * 100:.2f}%"


def main() -> None:
    id_sets: dict[str, set[str]] = {}
    notes: dict[str, str] = {}

    for filename in CSV_FILES:
        student_ids, note = read_student_ids(RAW_DIR / filename)
        id_sets[filename] = student_ids
        if note:
            notes[filename] = note

    base_ids = id_sets[BASE_FILE]
    base_count = len(base_ids)
    other_files = [filename for filename in CSV_FILES if filename != BASE_FILE]

    lines: list[str] = [
        "学生用户重叠度分析",
        f"基准表：{Path(BASE_FILE).stem}",
        f"基准唯一学号数：{base_count}",
        "口径：以“学生基本信息.csv”的唯一学号集合为分母；有效用户必须同时出现在“学生基本信息.csv”和当前组合内所有被选 CSV 中，即取这些表唯一学号集合的交集。",
        f"已排除非学生级数据表：{'、'.join(Path(filename).stem for filename in EXCLUDED_FILES)}",
        "",
        "各学生级表学号覆盖检查：",
    ]

    for filename in CSV_FILES:
        label = Path(filename).stem
        note = f"，{notes[filename]}" if filename in notes else ""
        table_ids = id_sets[filename]
        overlap_count = len(base_ids & table_ids)
        outside_base_count = len(table_ids - base_ids)
        lines.append(
            f"{label}：表内唯一学号{len(table_ids)}，与基准重叠{overlap_count}，不在基准表中{outside_base_count}{note}"
        )

    lines.extend(["", "组合重叠度："])

    all_other_tuple = tuple(other_files)
    subsets: list[tuple[str, ...]] = []
    for size in range(1, len(other_files) + 1):
        for subset in itertools.combinations(other_files, size):
            if subset != all_other_tuple:
                subsets.append(subset)
    subsets.append(all_other_tuple)

    for subset in subsets:
        combination = (BASE_FILE, *subset)
        overlap_ids = set(base_ids)
        for filename in subset:
            overlap_ids &= id_sets[filename]

        labels = "+".join(Path(filename).stem for filename in combination)
        percent = format_percent(len(overlap_ids), base_count)
        subset_notes = [f"{Path(filename).stem}{notes[filename]}" for filename in subset if filename in notes]
        note = f"；说明：{'; '.join(subset_notes)}" if subset_notes else ""
        lines.append(f"{labels}：{percent}（{len(overlap_ids)}/{base_count}）{note}")

    OUTPUT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
