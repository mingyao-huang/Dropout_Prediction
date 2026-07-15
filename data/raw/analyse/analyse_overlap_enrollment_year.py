from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager


RAW_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = Path(__file__).resolve().parent

OVERLAP_FILES = [
    "学生基本信息.csv",
    "25秋学生行为统计.csv",
    "25秋期末成绩.csv",
    "学分相关数据.csv",
]

SUMMARY_TXT = OUT_DIR / "重叠学生入学年份统计.txt"
DETAIL_CSV = OUT_DIR / "重叠学生入学年份明细.csv"
CHART_PNG = OUT_DIR / "重叠学生入学年份分布.png"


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


def read_student_ids(path: Path) -> set[str]:
    with open_csv(path) as handle:
        reader = csv.DictReader(handle)
        fieldnames = [name.strip().lstrip("\ufeff") for name in reader.fieldnames or []]
        if "学号" not in fieldnames:
            raise ValueError(f"{path.name} 缺少学号列")

        ids: set[str] = set()
        for row in reader:
            student_id = (row.get("学号") or "").strip()
            if student_id:
                ids.add(student_id)
        return ids


def parse_enrollment_year(student_id: str) -> int | None:
    prefix = student_id[:2]
    if len(prefix) != 2 or not prefix.isdigit():
        return None
    return 2000 + int(prefix)


def setup_chinese_font() -> None:
    preferred_fonts = ["Microsoft YaHei", "SimHei", "SimSun", "Arial Unicode MS"]
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    for font in preferred_fonts:
        if font in available_fonts:
            plt.rcParams["font.sans-serif"] = [font]
            break
    plt.rcParams["axes.unicode_minus"] = False


def save_detail_csv(year_by_id: dict[str, int]) -> None:
    with DETAIL_CSV.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["学号", "入学年份"])
        for student_id, year in sorted(year_by_id.items()):
            writer.writerow([student_id, year])


def save_chart(year_counts: dict[int, int], total: int) -> None:
    setup_chinese_font()

    years = sorted(year_counts)
    ratios = [year_counts[year] / total * 100 if total else 0 for year in years]

    fig_width = max(8, len(years) * 0.7)
    fig, ax = plt.subplots(figsize=(fig_width, 6), dpi=160)
    bars = ax.bar([str(year) for year in years], ratios, color="#10B981", edgecolor="#065F46", linewidth=0.8)

    ax.set_title("重叠学生入学年份分布")
    ax.set_xlabel("入学年份")
    ax.set_ylabel("学生占比（%）")
    ax.set_ylim(0, max(ratios) * 1.18 if ratios else 1)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.bar_label(
        bars,
        labels=[f"{ratio:.1f}%\n({year_counts[year]})" for year, ratio in zip(years, ratios)],
        padding=3,
        fontsize=8,
    )

    fig.tight_layout()
    fig.savefig(CHART_PNG)
    plt.close(fig)


def main() -> None:
    id_sets = {filename: read_student_ids(RAW_DIR / filename) for filename in OVERLAP_FILES}
    overlap_ids = set(id_sets[OVERLAP_FILES[0]])
    for filename in OVERLAP_FILES[1:]:
        overlap_ids &= id_sets[filename]

    year_by_id: dict[str, int] = {}
    invalid_ids: list[str] = []
    for student_id in overlap_ids:
        year = parse_enrollment_year(student_id)
        if year is None:
            invalid_ids.append(student_id)
        else:
            year_by_id[student_id] = year

    year_counts: dict[int, int] = {}
    for year in year_by_id.values():
        year_counts[year] = year_counts.get(year, 0) + 1

    valid_count = len(year_by_id)
    years = list(year_by_id.values())
    earliest_year = min(years) if years else 0
    latest_year = max(years) if years else 0
    average_year = sum(years) / valid_count if valid_count else 0

    save_detail_csv(year_by_id)
    save_chart(year_counts, valid_count)

    lines = [
        "重叠学生入学年份统计",
        f"分析组合：{'+'.join(Path(filename).stem for filename in OVERLAP_FILES)}",
        "口径：有效学生必须同时出现在上述全部 CSV 的学号集合中；入学年份按学号前两位解析为 20xx 年。",
        "",
        f"组合重叠学生数：{len(overlap_ids)}",
        f"可解析入学年份学生数：{valid_count}",
        f"不可解析学号数：{len(invalid_ids)}",
        "",
        f"最早入学年份：{earliest_year}",
        f"最晚入学年份：{latest_year}",
        f"平均入学年份：{average_year:.2f}",
        "",
        "入学年份分布：",
    ]

    for year in sorted(year_counts):
        count = year_counts[year]
        ratio = count / valid_count * 100 if valid_count else 0
        lines.append(f"{year}：{ratio:.2f}%（{count}/{valid_count}）")

    if invalid_ids:
        lines.extend(["", "不可解析学号示例："])
        lines.extend(sorted(invalid_ids)[:20])

    lines.extend(
        [
            "",
            f"明细文件：{DETAIL_CSV.name}",
            f"柱状图：{CHART_PNG.name}",
        ]
    )

    SUMMARY_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(SUMMARY_TXT)
    print(CHART_PNG)


if __name__ == "__main__":
    main()
