from __future__ import annotations

import csv
from pathlib import Path


RAW_DIR = Path(__file__).resolve().parents[1]
DROPOUT_FILE = RAW_DIR / "辍学学生基本信息.csv"
CREDIT_FILE = RAW_DIR / "学分相关数据.csv"
REPORT_FILE = Path(__file__).resolve().parent / "辍学学生与学分相关数据交集分析.txt"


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


def collect_ids(path: Path) -> tuple[set[str], int, int, int]:
    student_ids: set[str] = set()
    total_rows = 0
    duplicate_rows = 0
    blank_rows = 0

    with open_csv(path) as handle:
        reader = csv.reader(handle)
        header = [column.strip().lstrip("\ufeff") for column in next(reader)]
        if "学号" not in header:
            raise KeyError(f"{path.name} 缺少学号列")
        id_index = header.index("学号")

        for row in reader:
            total_rows += 1
            student_id = row[id_index].strip() if id_index < len(row) else ""
            if not student_id:
                blank_rows += 1
                continue
            if student_id in student_ids:
                duplicate_rows += 1
            student_ids.add(student_id)

    return student_ids, total_rows, duplicate_rows, blank_rows


def percent(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "0.00%"
    return f"{numerator / denominator * 100:.2f}%"


def main() -> None:
    dropout_ids, dropout_rows, dropout_duplicates, dropout_blanks = collect_ids(DROPOUT_FILE)
    credit_ids, credit_rows, credit_duplicates, credit_blanks = collect_ids(CREDIT_FILE)

    overlap_ids = dropout_ids & credit_ids
    dropout_only_ids = dropout_ids - credit_ids
    credit_only_ids = credit_ids - dropout_ids

    lines = [
        "辍学学生与学分相关数据交集分析",
        "",
        f"辍学学生基本信息总行数：{dropout_rows}",
        f"辍学学生基本信息唯一学号数：{len(dropout_ids)}",
        f"辍学学生基本信息重复学号行数：{dropout_duplicates}",
        f"辍学学生基本信息空学号行数：{dropout_blanks}",
        "",
        f"学分相关数据总行数：{credit_rows}",
        f"学分相关数据唯一学号数：{len(credit_ids)}",
        f"学分相关数据重复学号行数：{credit_duplicates}",
        f"学分相关数据空学号行数：{credit_blanks}",
        "",
        f"交集唯一学号数：{len(overlap_ids)}",
        f"交集占辍学学生唯一学号比例：{percent(len(overlap_ids), len(dropout_ids))}",
        f"交集占学分相关数据唯一学号比例：{percent(len(overlap_ids), len(credit_ids))}",
        f"仅在辍学学生基本信息中的唯一学号数：{len(dropout_only_ids)}",
        f"仅在学分相关数据中的唯一学号数：{len(credit_only_ids)}",
        "",
        "交集学号示例：",
        ",".join(sorted(overlap_ids)[:30]),
        "",
        "辍学但无学分记录学号示例：",
        ",".join(sorted(dropout_only_ids)[:30]),
    ]

    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(REPORT_FILE)


if __name__ == "__main__":
    main()
