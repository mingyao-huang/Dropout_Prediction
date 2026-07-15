from __future__ import annotations

import csv
from pathlib import Path


RAW_DIR = Path(__file__).resolve().parents[1]
DROPOUT_INFO_FILE = RAW_DIR / "辍学学生基本信息.csv"
DROPOUT_BEHAVIOR_FILE = RAW_DIR / "辍学学生学习行为数据.csv"
REPORT_FILE = Path(__file__).resolve().parent / "辍学学生基本信息与学习行为数据交集分析.txt"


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


def collect_ids(path: Path) -> tuple[set[str], int, int, int, set[str]]:
    student_ids: set[str] = set()
    terms: set[str] = set()
    total_rows = 0
    duplicate_rows = 0
    blank_rows = 0

    with open_csv(path) as handle:
        reader = csv.reader(handle)
        header = [column.strip().lstrip("\ufeff") for column in next(reader)]
        if "学号" not in header:
            raise KeyError(f"{path.name} 缺少学号列")
        id_index = header.index("学号")
        term_index = header.index("学期") if "学期" in header else None

        for row in reader:
            total_rows += 1
            student_id = row[id_index].strip() if id_index < len(row) else ""
            if not student_id:
                blank_rows += 1
            else:
                if student_id in student_ids:
                    duplicate_rows += 1
                student_ids.add(student_id)

            if term_index is not None and term_index < len(row):
                term = row[term_index].strip()
                if term:
                    terms.add(term)

    return student_ids, total_rows, duplicate_rows, blank_rows, terms


def percent(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "0.00%"
    return f"{numerator / denominator * 100:.2f}%"


def main() -> None:
    info_ids, info_rows, info_duplicates, info_blanks, info_terms = collect_ids(DROPOUT_INFO_FILE)
    behavior_ids, behavior_rows, behavior_duplicates, behavior_blanks, behavior_terms = collect_ids(DROPOUT_BEHAVIOR_FILE)

    overlap_ids = info_ids & behavior_ids
    behavior_only_ids = behavior_ids - info_ids
    info_only_ids = info_ids - behavior_ids

    lines = [
        "辍学学生基本信息与学习行为数据交集分析",
        "",
        f"辍学学生基本信息总行数：{info_rows}",
        f"辍学学生基本信息唯一学号数：{len(info_ids)}",
        f"辍学学生基本信息重复学号行数：{info_duplicates}",
        f"辍学学生基本信息空学号行数：{info_blanks}",
        "",
        f"辍学学生学习行为数据总行数：{behavior_rows}",
        f"辍学学生学习行为数据唯一学号数：{len(behavior_ids)}",
        f"辍学学生学习行为数据重复学号行数：{behavior_duplicates}",
        f"辍学学生学习行为数据空学号行数：{behavior_blanks}",
        f"辍学学生学习行为数据学期取值：{', '.join(sorted(behavior_terms)) if behavior_terms else '无学期列或无有效学期'}",
        "",
        f"交集唯一学号数：{len(overlap_ids)}",
        f"交集占辍学学生基本信息唯一学号比例：{percent(len(overlap_ids), len(info_ids))}",
        f"交集占辍学学生学习行为数据唯一学号比例：{percent(len(overlap_ids), len(behavior_ids))}",
        f"仅在辍学学生基本信息中的唯一学号数：{len(info_only_ids)}",
        f"仅在辍学学生学习行为数据中的唯一学号数：{len(behavior_only_ids)}",
        f"辍学学生学习行为数据是否为辍学学生基本信息的子集：{'是' if not behavior_only_ids else '否'}",
        "",
        "交集学号示例：",
        ",".join(sorted(overlap_ids)[:30]),
        "",
        "有基本信息但无学习行为数据的辍学学号示例：",
        ",".join(sorted(info_only_ids)[:30]),
        "",
        "有学习行为数据但无基本信息的辍学学号示例：",
        ",".join(sorted(behavior_only_ids)[:30]),
    ]

    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(REPORT_FILE)


if __name__ == "__main__":
    main()
