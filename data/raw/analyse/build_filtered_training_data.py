from __future__ import annotations

import csv
from pathlib import Path


RAW_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = RAW_DIR / "filltered"

MAIN_INFO_FILE = RAW_DIR / "学生基本信息.csv"
DROPOUT_INFO_FILE = RAW_DIR / "辍学学生基本信息.csv"
MAIN_BEHAVIOR_FILE = RAW_DIR / "25秋学生行为统计.csv"
DROPOUT_BEHAVIOR_FILE = RAW_DIR / "辍学学生学习行为数据.csv"
SCORE_FILE = RAW_DIR / "25秋期末成绩.csv"
UNION_INFO_FILE = RAW_DIR / "全量学生基本信息_带辍学标签.csv"
UNION_LABEL_FILE = RAW_DIR / "labels_全量.csv"

OUTPUT_LABEL_FILE = OUT_DIR / "筛选后样本标签.csv"
OUTPUT_INFO_FILE = OUT_DIR / "筛选后学生基本信息_带标签.csv"
OUTPUT_BEHAVIOR_FILE = OUT_DIR / "筛选后学生行为数据_带标签.csv"
OUTPUT_SCORE_FILE = OUT_DIR / "第一组学生期末成绩_带标签.csv"
OUTPUT_REPORT_FILE = OUT_DIR / "筛选训练数据构造报告.txt"

ID_COL = "学号"
TERM_COL = "学期"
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


def require_columns(path: Path, header: list[str], columns: tuple[str, ...]) -> None:
    missing = [column for column in columns if column not in header]
    if missing:
        raise KeyError(f"{path.name} 缺少字段：{', '.join(missing)}")


def read_unique_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    with open_csv_reader(path) as handle:
        reader = csv.reader(handle)
        header = normalize_header(next(reader))
        require_columns(path, header, (ID_COL,))
        id_index = header.index(ID_COL)
        for row in reader:
            if id_index < len(row):
                student_id = row[id_index].strip()
                if student_id:
                    ids.add(student_id)
    return ids


def read_labels(path: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    with open_csv_reader(path) as handle:
        reader = csv.reader(handle)
        header = normalize_header(next(reader))
        require_columns(path, header, (ID_COL, LABEL_COL))
        id_index = header.index(ID_COL)
        label_index = header.index(LABEL_COL)
        for row in reader:
            if max(id_index, label_index) >= len(row):
                continue
            student_id = row[id_index].strip()
            label = row[label_index].strip()
            if not student_id:
                continue
            if label not in (POSITIVE_LABEL, NEGATIVE_LABEL):
                raise ValueError(f"{path.name} 中学号 {student_id} 的标签无效：{label!r}")
            if student_id in labels and labels[student_id] != label:
                raise ValueError(f"{path.name} 中学号 {student_id} 存在冲突标签")
            labels[student_id] = label
    return labels


def build_cohorts() -> tuple[set[str], set[str]]:
    main_info_ids = read_unique_ids(MAIN_INFO_FILE)
    main_behavior_ids = read_unique_ids(MAIN_BEHAVIOR_FILE)
    score_ids = read_unique_ids(SCORE_FILE)
    cohort_one = main_info_ids & main_behavior_ids & score_ids

    dropout_info_ids = read_unique_ids(DROPOUT_INFO_FILE)
    dropout_behavior_ids = read_unique_ids(DROPOUT_BEHAVIOR_FILE)
    cohort_two = dropout_info_ids & dropout_behavior_ids
    return cohort_one, cohort_two


def write_labels(
    selected_ids: set[str], labels: dict[str, str]
) -> tuple[int, int]:
    positive_count = 0
    negative_count = 0
    with OUTPUT_LABEL_FILE.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([ID_COL, LABEL_COL])
        for student_id in sorted(selected_ids):
            label = labels[student_id]
            writer.writerow([student_id, label])
            if label == POSITIVE_LABEL:
                positive_count += 1
            else:
                negative_count += 1
    return positive_count, negative_count


def write_student_info(
    selected_ids: set[str], labels: dict[str, str]
) -> tuple[int, int]:
    written_ids: set[str] = set()
    duplicate_rows_skipped = 0

    with open_csv_reader(UNION_INFO_FILE) as read_handle:
        reader = csv.reader(read_handle)
        header = normalize_header(next(reader))
        require_columns(UNION_INFO_FILE, header, (ID_COL, LABEL_COL))
        id_index = header.index(ID_COL)
        label_index = header.index(LABEL_COL)

        with OUTPUT_INFO_FILE.open("w", encoding="utf-8-sig", newline="") as write_handle:
            writer = csv.writer(write_handle)
            writer.writerow(header)
            for row in reader:
                if id_index >= len(row):
                    continue
                student_id = row[id_index].strip()
                if student_id not in selected_ids:
                    continue
                if student_id in written_ids:
                    duplicate_rows_skipped += 1
                    continue
                if len(row) < len(header):
                    row.extend([""] * (len(header) - len(row)))
                row[label_index] = labels[student_id]
                writer.writerow(row[: len(header)])
                written_ids.add(student_id)

    missing_ids = selected_ids - written_ids
    if missing_ids:
        raise ValueError(f"全量学生基本信息缺少 {len(missing_ids)} 个目标学号")
    return len(written_ids), duplicate_rows_skipped


def behavior_header(path: Path) -> list[str]:
    with open_csv_reader(path) as handle:
        return normalize_header(next(csv.reader(handle)))


def merge_behavior_rows(
    existing: tuple[str, ...], incoming: tuple[str, ...], id_index: int, term_index: int
) -> tuple[str, ...]:
    merged = list(existing)
    for index, (old_value, new_value) in enumerate(zip(existing, incoming)):
        if index in (id_index, term_index) or old_value == new_value:
            continue
        if not old_value:
            merged[index] = new_value
            continue
        if not new_value:
            continue
        try:
            merged[index] = new_value if float(new_value) > float(old_value) else old_value
        except ValueError:
            # 行为字段理论上均为数值；异常文本冲突时稳定保留原文件首值。
            merged[index] = old_value
    return tuple(merged)


def write_behavior_rows(
    cohort_one: set[str], cohort_two: set[str], labels: dict[str, str]
) -> tuple[int, int, int, int, int, int]:
    main_header = behavior_header(MAIN_BEHAVIOR_FILE)
    dropout_header = behavior_header(DROPOUT_BEHAVIOR_FILE)
    if main_header != dropout_header:
        raise ValueError("两份学习行为数据字段不一致，无法合并")
    require_columns(MAIN_BEHAVIOR_FILE, main_header, (ID_COL, TERM_COL))
    id_index = main_header.index(ID_COL)
    term_index = main_header.index(TERM_COL)

    selected_ids = cohort_one | cohort_two
    main_only_ids = cohort_one - cohort_two
    behavior_students: set[str] = set()
    main_rows = 0
    dropout_rows = 0
    duplicate_keys_skipped = 0
    exact_duplicate_keys = 0
    conflicting_duplicate_keys = 0
    behavior_rows: dict[tuple[str, str], tuple[str, ...]] = {}

    sources = (
        (MAIN_BEHAVIOR_FILE, main_only_ids, "main"),
        (DROPOUT_BEHAVIOR_FILE, cohort_two, "dropout"),
    )
    for path, allowed_ids, source_name in sources:
        with open_csv_reader(path) as read_handle:
            reader = csv.reader(read_handle)
            header = normalize_header(next(reader))
            if header != main_header:
                raise ValueError(f"{path.name} 的字段在读取过程中发生变化")
            for row in reader:
                if max(id_index, term_index) >= len(row):
                    continue
                student_id = row[id_index].strip()
                if student_id not in allowed_ids or student_id not in selected_ids:
                    continue
                term = row[term_index].strip()
                key = (student_id, term)
                if len(row) < len(main_header):
                    row.extend([""] * (len(main_header) - len(row)))
                normalized_row = tuple(row[: len(main_header)])
                if key in behavior_rows:
                    duplicate_keys_skipped += 1
                    if behavior_rows[key] == normalized_row:
                        exact_duplicate_keys += 1
                    else:
                        conflicting_duplicate_keys += 1
                        behavior_rows[key] = merge_behavior_rows(
                            behavior_rows[key], normalized_row, id_index, term_index
                        )
                    continue
                behavior_rows[key] = normalized_row
                behavior_students.add(student_id)
                if source_name == "main":
                    main_rows += 1
                else:
                    dropout_rows += 1

    with OUTPUT_BEHAVIOR_FILE.open("w", encoding="utf-8-sig", newline="") as write_handle:
        writer = csv.writer(write_handle)
        writer.writerow([*main_header, LABEL_COL])
        for row in behavior_rows.values():
            writer.writerow([*row, labels[row[id_index].strip()]])

    missing_ids = selected_ids - behavior_students
    if missing_ids:
        raise ValueError(f"筛选后行为表缺少 {len(missing_ids)} 个目标学号")
    return (
        main_rows,
        dropout_rows,
        duplicate_keys_skipped,
        exact_duplicate_keys,
        conflicting_duplicate_keys,
        len(behavior_students),
    )


def write_score_rows(
    cohort_one: set[str], labels: dict[str, str]
) -> tuple[int, int]:
    written_rows = 0
    score_students: set[str] = set()
    with open_csv_reader(SCORE_FILE) as read_handle:
        reader = csv.reader(read_handle)
        header = normalize_header(next(reader))
        require_columns(SCORE_FILE, header, (ID_COL,))
        id_index = header.index(ID_COL)
        with OUTPUT_SCORE_FILE.open("w", encoding="utf-8-sig", newline="") as write_handle:
            writer = csv.writer(write_handle)
            writer.writerow([*header, LABEL_COL])
            for row in reader:
                if id_index >= len(row):
                    continue
                student_id = row[id_index].strip()
                if student_id not in cohort_one:
                    continue
                if len(row) < len(header):
                    row.extend([""] * (len(header) - len(row)))
                writer.writerow([*row[: len(header)], labels[student_id]])
                written_rows += 1
                score_students.add(student_id)
    return written_rows, len(score_students)


def validate_output_file(
    path: Path,
    expected_ids: set[str],
    labels: dict[str, str],
    unique_ids: bool,
    unique_id_term: bool = False,
) -> tuple[int, int]:
    row_count = 0
    found_ids: set[str] = set()
    found_keys: set[tuple[str, str]] = set()

    with open_csv_reader(path) as handle:
        reader = csv.reader(handle)
        header = normalize_header(next(reader))
        required = (ID_COL, LABEL_COL, TERM_COL) if unique_id_term else (ID_COL, LABEL_COL)
        require_columns(path, header, required)
        id_index = header.index(ID_COL)
        label_index = header.index(LABEL_COL)
        term_index = header.index(TERM_COL) if unique_id_term else -1

        for row in reader:
            row_count += 1
            if max(id_index, label_index, term_index) >= len(row):
                raise ValueError(f"{path.name} 第 {row_count + 1} 行字段数量不足")
            student_id = row[id_index].strip()
            if student_id not in expected_ids:
                raise ValueError(f"{path.name} 出现非目标学号：{student_id}")
            if row[label_index].strip() != labels[student_id]:
                raise ValueError(f"{path.name} 中学号 {student_id} 的标签不一致")
            if unique_ids and student_id in found_ids:
                raise ValueError(f"{path.name} 中学号 {student_id} 重复")
            if unique_id_term:
                key = (student_id, row[term_index].strip())
                if key in found_keys:
                    raise ValueError(f"{path.name} 中学号+学期重复：{key}")
                found_keys.add(key)
            found_ids.add(student_id)

    if found_ids != expected_ids:
        raise ValueError(
            f"{path.name} 学号覆盖不完整：期望 {len(expected_ids)}，实际 {len(found_ids)}"
        )
    return row_count, len(found_ids)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cohort_one, cohort_two = build_cohorts()
    selected_ids = cohort_one | cohort_two
    overlap_ids = cohort_one & cohort_two
    labels = read_labels(UNION_LABEL_FILE)
    missing_labels = selected_ids - labels.keys()
    if missing_labels:
        raise ValueError(f"labels_全量.csv 缺少 {len(missing_labels)} 个目标学号")

    positive_count, negative_count = write_labels(selected_ids, labels)
    info_count, info_duplicate_rows = write_student_info(selected_ids, labels)
    (
        main_behavior_rows,
        dropout_behavior_rows,
        behavior_duplicate_keys,
        behavior_exact_duplicates,
        behavior_conflicting_duplicates,
        behavior_students,
    ) = write_behavior_rows(cohort_one, cohort_two, labels)
    score_rows, score_students = write_score_rows(cohort_one, labels)

    validate_output_file(OUTPUT_LABEL_FILE, selected_ids, labels, unique_ids=True)
    validate_output_file(OUTPUT_INFO_FILE, selected_ids, labels, unique_ids=True)
    validate_output_file(
        OUTPUT_BEHAVIOR_FILE,
        selected_ids,
        labels,
        unique_ids=False,
        unique_id_term=True,
    )
    validate_output_file(OUTPUT_SCORE_FILE, cohort_one, labels, unique_ids=False)

    cohort_one_positive = sum(labels[student_id] == POSITIVE_LABEL for student_id in cohort_one)
    cohort_two_negative = sum(labels[student_id] == NEGATIVE_LABEL for student_id in cohort_two)
    terms = set()
    with open_csv_reader(OUTPUT_BEHAVIOR_FILE) as handle:
        reader = csv.reader(handle)
        header = normalize_header(next(reader))
        term_index = header.index(TERM_COL)
        for row in reader:
            if term_index < len(row) and row[term_index].strip():
                terms.add(row[term_index].strip())

    lines = [
        "筛选训练数据构造报告",
        "",
        "样本筛选口径：",
        "第一组 = 学生基本信息.csv ∩ 25秋学生行为统计.csv ∩ 25秋期末成绩.csv",
        "第二组 = 辍学学生基本信息.csv ∩ 辍学学生学习行为数据.csv",
        "最终样本 = 第一组 ∪ 第二组，学号去重；标签来自 labels_全量.csv",
        "",
        f"第一组唯一学生数：{len(cohort_one)}",
        f"第二组唯一学生数：{len(cohort_two)}",
        f"两组重复学生数：{len(overlap_ids)}",
        f"最终唯一学生数：{len(selected_ids)}",
        f"辍学学生数：{positive_count}",
        f"未辍学学生数：{negative_count}",
        f"辍学学生占比：{positive_count / len(selected_ids) * 100:.2f}%",
        "",
        "标签一致性检查：",
        f"第一组中被 labels_全量.csv 标记为辍学的学生数：{cohort_one_positive}",
        f"第二组中被 labels_全量.csv 标记为未辍学的学生数：{cohort_two_negative}",
        "说明：标签严格按全量标签表查询，不按样本来源强制赋值。",
        "",
        "输出文件：",
        f"{OUTPUT_LABEL_FILE.name}：{len(selected_ids)} 行（每名学生一行）",
        f"{OUTPUT_INFO_FILE.name}：{info_count} 行（每名学生一行）",
        f"{OUTPUT_BEHAVIOR_FILE.name}：{main_behavior_rows + dropout_behavior_rows} 行，覆盖 {behavior_students} 名学生",
        f"{OUTPUT_SCORE_FILE.name}：{score_rows} 行，覆盖第一组 {score_students} 名学生",
        "",
        "动态行为合并规则：",
        f"第一组非第二组学生的25秋行为记录：{main_behavior_rows} 行",
        f"第二组学生的多学期辍学行为记录：{dropout_behavior_rows} 行",
        f"按“学号+学期”去除的重复行为记录：{behavior_duplicate_keys} 行",
        f"其中完全相同的重复记录：{behavior_exact_duplicates} 行",
        f"其中字段值冲突、按各行为计数字段最大值合并的记录：{behavior_conflicting_duplicates} 行",
        f"筛选后行为数据包含学期：{', '.join(sorted(terms))}",
        "第二组学生优先使用辍学行为表中的多学期记录；两组重叠学生不重复写入25秋行为表记录。",
        "",
        "数据质量说明：",
        f"全量学生基本信息中目标学生的重复行跳过数：{info_duplicate_rows}",
        "第一组期末成绩仅用于样本筛选和审计。由于第二组缺少同口径成绩，训练统一模型时不应直接使用该成绩表，否则可能产生数据来源/标签泄漏。",
        "输出训练表未增加“样本来源”字段，避免模型利用来源字段直接推断标签。",
        "未辍学组行为主要来自202509，辍学组行为来自多个历史学期；学期值和序列长度与标签高度相关。正式建模前应统一观察窗口、改用相对时间步，并按时间/入学批次划分训练测试集。",
        "“未辍学”仅表示未出现在现有辍学名单中，并不等价于已经确认顺利毕业，仍可能存在标签遗漏。",
        "",
        "输出一致性校验：通过（学号覆盖、唯一性、学号+学期唯一性、标签一致性均已检查）。",
    ]
    OUTPUT_REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(OUTPUT_REPORT_FILE)
    print(OUTPUT_LABEL_FILE)
    print(OUTPUT_INFO_FILE)
    print(OUTPUT_BEHAVIOR_FILE)
    print(OUTPUT_SCORE_FILE)


if __name__ == "__main__":
    main()
