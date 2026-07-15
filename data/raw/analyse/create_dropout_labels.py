from __future__ import annotations

import csv
from pathlib import Path


RAW_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = Path(__file__).resolve().parent

STUDENT_INFO_FILE = RAW_DIR / "学生基本信息.csv"
DROPOUT_INFO_FILE = RAW_DIR / "辍学学生基本信息.csv"

LABELED_STUDENT_INFO_FILE = RAW_DIR / "学生基本信息_带辍学标签.csv"
UNION_LABELED_STUDENT_INFO_FILE = RAW_DIR / "全量学生基本信息_带辍学标签.csv"
LABELS_FILE = RAW_DIR / "labels.csv"
UNION_LABELS_FILE = RAW_DIR / "labels_全量.csv"
REPORT_FILE = OUT_DIR / "辍学标签构造报告.txt"

ID_COL = "学号"
LABEL_COL = "是否辍学"
POSITIVE_LABEL = "辍学"
NEGATIVE_LABEL = "未辍学"


def open_csv_reader(path: Path):
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            handle = path.open("r", encoding=encoding, newline="")
            handle.readline()
            handle.seek(0)
            return handle
        except UnicodeDecodeError:
            handle.close()
    return path.open("r", encoding="gb18030", errors="replace", newline="")


def normalize_header(header: list[str]) -> list[str]:
    return [column.strip().lstrip("\ufeff") for column in header]


def collect_ids(path: Path) -> tuple[set[str], int, int]:
    ids: set[str] = set()
    total_rows = 0
    duplicate_rows = 0

    with open_csv_reader(path) as handle:
        reader = csv.reader(handle)
        header = normalize_header(next(reader))
        if ID_COL not in header:
            raise KeyError(f"{path.name} 缺少字段：{ID_COL}")
        id_index = header.index(ID_COL)

        for row in reader:
            total_rows += 1
            if id_index >= len(row):
                continue
            student_id = row[id_index].strip()
            if not student_id:
                continue
            if student_id in ids:
                duplicate_rows += 1
            ids.add(student_id)

    return ids, total_rows, duplicate_rows


def write_labeled_student_info(dropout_ids: set[str]) -> tuple[int, int]:
    labeled_positive = 0
    labeled_negative = 0

    with open_csv_reader(STUDENT_INFO_FILE) as read_handle:
        reader = csv.reader(read_handle)
        header = normalize_header(next(reader))
        if ID_COL not in header:
            raise KeyError(f"{STUDENT_INFO_FILE.name} 缺少字段：{ID_COL}")

        if LABEL_COL in header:
            label_index = header.index(LABEL_COL)
            output_header = header
        else:
            label_index = len(header)
            output_header = [*header, LABEL_COL]

        id_index = header.index(ID_COL)

        with LABELED_STUDENT_INFO_FILE.open("w", encoding="utf-8-sig", newline="") as write_handle:
            writer = csv.writer(write_handle)
            writer.writerow(output_header)

            for row in reader:
                if len(row) < len(header):
                    row.extend([""] * (len(header) - len(row)))
                student_id = row[id_index].strip() if id_index < len(row) else ""
                label = POSITIVE_LABEL if student_id in dropout_ids else NEGATIVE_LABEL
                if label == POSITIVE_LABEL:
                    labeled_positive += 1
                else:
                    labeled_negative += 1

                if label_index < len(row):
                    row[label_index] = label
                else:
                    row.append(label)
                writer.writerow(row)

    return labeled_positive, labeled_negative


def write_labels_file(main_ids: set[str], dropout_ids: set[str]) -> tuple[int, int]:
    positive_count = 0
    negative_count = 0

    with LABELS_FILE.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([ID_COL, LABEL_COL])
        for student_id in sorted(main_ids):
            label = POSITIVE_LABEL if student_id in dropout_ids else NEGATIVE_LABEL
            if label == POSITIVE_LABEL:
                positive_count += 1
            else:
                negative_count += 1
            writer.writerow([student_id, label])

    return positive_count, negative_count


def write_union_labeled_student_info(main_ids: set[str], dropout_ids: set[str]) -> tuple[int, int, int]:
    main_positive = 0
    main_negative = 0
    appended_dropout_rows = 0
    written_dropout_ids: set[str] = set()

    with open_csv_reader(STUDENT_INFO_FILE) as student_handle:
        student_reader = csv.reader(student_handle)
        student_header = normalize_header(next(student_reader))
        if ID_COL not in student_header:
            raise KeyError(f"{STUDENT_INFO_FILE.name} 缺少字段：{ID_COL}")
        student_id_index = student_header.index(ID_COL)

        if LABEL_COL in student_header:
            label_index = student_header.index(LABEL_COL)
            output_header = student_header
        else:
            label_index = len(student_header)
            output_header = [*student_header, LABEL_COL]

        with UNION_LABELED_STUDENT_INFO_FILE.open("w", encoding="utf-8-sig", newline="") as write_handle:
            writer = csv.writer(write_handle)
            writer.writerow(output_header)

            for row in student_reader:
                if len(row) < len(student_header):
                    row.extend([""] * (len(student_header) - len(row)))
                student_id = row[student_id_index].strip() if student_id_index < len(row) else ""
                label = POSITIVE_LABEL if student_id in dropout_ids else NEGATIVE_LABEL
                if label == POSITIVE_LABEL:
                    main_positive += 1
                else:
                    main_negative += 1

                if label_index < len(row):
                    row[label_index] = label
                else:
                    row.append(label)
                writer.writerow(row)

            with open_csv_reader(DROPOUT_INFO_FILE) as dropout_handle:
                dropout_reader = csv.reader(dropout_handle)
                dropout_header = normalize_header(next(dropout_reader))
                if dropout_header != student_header:
                    raise ValueError(
                        f"{DROPOUT_INFO_FILE.name} 与 {STUDENT_INFO_FILE.name} 字段不一致，无法直接合并。"
                    )
                dropout_id_index = dropout_header.index(ID_COL)

                for row in dropout_reader:
                    if len(row) < len(dropout_header):
                        row.extend([""] * (len(dropout_header) - len(row)))
                    student_id = row[dropout_id_index].strip() if dropout_id_index < len(row) else ""
                    if not student_id or student_id in main_ids or student_id in written_dropout_ids:
                        continue
                    written_dropout_ids.add(student_id)
                    row.append(POSITIVE_LABEL)
                    writer.writerow(row)
                    appended_dropout_rows += 1

    return main_positive, main_negative, appended_dropout_rows


def write_union_labels_file(main_ids: set[str], dropout_ids: set[str]) -> tuple[int, int]:
    union_ids = main_ids | dropout_ids
    positive_count = 0
    negative_count = 0

    with UNION_LABELS_FILE.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([ID_COL, LABEL_COL])
        for student_id in sorted(union_ids):
            label = POSITIVE_LABEL if student_id in dropout_ids else NEGATIVE_LABEL
            if label == POSITIVE_LABEL:
                positive_count += 1
            else:
                negative_count += 1
            writer.writerow([student_id, label])

    return positive_count, negative_count


def main() -> None:
    main_ids, main_rows, main_duplicate_rows = collect_ids(STUDENT_INFO_FILE)
    dropout_ids, dropout_rows, dropout_duplicate_rows = collect_ids(DROPOUT_INFO_FILE)

    matched_dropout_ids = dropout_ids & main_ids
    unmatched_dropout_ids = dropout_ids - main_ids
    is_subset = not unmatched_dropout_ids

    labeled_positive, labeled_negative = write_labeled_student_info(dropout_ids)
    labels_positive, labels_negative = write_labels_file(main_ids, dropout_ids)
    union_main_positive, union_main_negative, union_appended_dropout_rows = write_union_labeled_student_info(
        main_ids, dropout_ids
    )
    union_labels_positive, union_labels_negative = write_union_labels_file(main_ids, dropout_ids)

    lines = [
        "辍学标签构造报告",
        "",
        f"主表：{STUDENT_INFO_FILE.name}",
        f"辍学学生表：{DROPOUT_INFO_FILE.name}",
        f"输出带标签学生基本信息：{LABELED_STUDENT_INFO_FILE.name}",
        f"输出训练标签文件：{LABELS_FILE.name}",
        f"输出全量带标签学生基本信息：{UNION_LABELED_STUDENT_INFO_FILE.name}",
        f"输出全量训练标签文件：{UNION_LABELS_FILE.name}",
        "",
        "子集关系检查：",
        f"学生基本信息总行数：{main_rows}",
        f"学生基本信息唯一学号数：{len(main_ids)}",
        f"学生基本信息重复学号行数：{main_duplicate_rows}",
        f"辍学学生基本信息总行数：{dropout_rows}",
        f"辍学学生基本信息唯一学号数：{len(dropout_ids)}",
        f"辍学学生基本信息重复学号行数：{dropout_duplicate_rows}",
        f"辍学学生学号在学生基本信息中命中数：{len(matched_dropout_ids)}",
        f"辍学学生学号不在学生基本信息中数量：{len(unmatched_dropout_ids)}",
        f"辍学学生基本信息是否为学生基本信息的子集：{'是' if is_subset else '否'}",
        "",
        "标签构造结果：",
        f"{LABELED_STUDENT_INFO_FILE.name} 中标记为“{POSITIVE_LABEL}”的行数：{labeled_positive}",
        f"{LABELED_STUDENT_INFO_FILE.name} 中标记为“{NEGATIVE_LABEL}”的行数：{labeled_negative}",
        f"{LABELS_FILE.name} 中标记为“{POSITIVE_LABEL}”的唯一学号数：{labels_positive}",
        f"{LABELS_FILE.name} 中标记为“{NEGATIVE_LABEL}”的唯一学号数：{labels_negative}",
        "",
        "补充全量标签结果：",
        f"{UNION_LABELED_STUDENT_INFO_FILE.name} 中来自主表且标记为“{POSITIVE_LABEL}”的行数：{union_main_positive}",
        f"{UNION_LABELED_STUDENT_INFO_FILE.name} 中来自主表且标记为“{NEGATIVE_LABEL}”的行数：{union_main_negative}",
        f"{UNION_LABELED_STUDENT_INFO_FILE.name} 中追加的主表外辍学学生唯一学号行数：{union_appended_dropout_rows}",
        f"{UNION_LABELS_FILE.name} 中标记为“{POSITIVE_LABEL}”的唯一学号数：{union_labels_positive}",
        f"{UNION_LABELS_FILE.name} 中标记为“{NEGATIVE_LABEL}”的唯一学号数：{union_labels_negative}",
    ]

    if unmatched_dropout_ids:
        lines.extend(["", "未在学生基本信息中找到的辍学学号示例："])
        lines.extend(sorted(unmatched_dropout_ids)[:50])

    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(REPORT_FILE)
    print(LABELED_STUDENT_INFO_FILE)
    print(LABELS_FILE)
    print(UNION_LABELED_STUDENT_INFO_FILE)
    print(UNION_LABELS_FILE)


if __name__ == "__main__":
    main()
