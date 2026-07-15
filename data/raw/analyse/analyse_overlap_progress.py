from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager


RAW_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = Path(__file__).resolve().parent

BASE_FILE = "学生基本信息.csv"
OVERLAP_FILES = [
    "学生基本信息.csv",
    "25秋学生行为统计.csv",
    "25秋期末成绩.csv",
    "学分相关数据.csv",
]
CREDIT_FILE = "学分相关数据.csv"

SUMMARY_TXT = OUT_DIR / "重叠学生学习进度统计.txt"
DETAIL_CSV = OUT_DIR / "重叠学生学习进度明细.csv"
CHART_PNG = OUT_DIR / "重叠学生学习进度分布.png"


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
        if not reader.fieldnames or "学号" not in [name.strip().lstrip("\ufeff") for name in reader.fieldnames]:
            raise ValueError(f"{path.name} 缺少学号列")

        ids: set[str] = set()
        for row in reader:
            student_id = (row.get("学号") or "").strip()
            if student_id:
                ids.add(student_id)
        return ids


def parse_progress(value: str) -> float | None:
    text = value.strip()
    if not text:
        return None
    try:
        if text.endswith("%"):
            return float(text[:-1].strip()) / 100
        return float(text)
    except ValueError:
        return None


def read_credit_progress(target_ids: set[str]) -> tuple[dict[str, float], int, int]:
    progress_by_id: dict[str, float] = {}
    duplicate_rows = 0
    invalid_rows = 0

    with open_csv(RAW_DIR / CREDIT_FILE) as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            student_id = (row.get("学号") or "").strip()
            if student_id not in target_ids:
                continue

            progress = parse_progress(row.get("百分比") or "")
            if progress is None:
                invalid_rows += 1
                continue

            if student_id in progress_by_id:
                duplicate_rows += 1
                progress_by_id[student_id] = max(progress_by_id[student_id], progress)
            else:
                progress_by_id[student_id] = progress

    return progress_by_id, duplicate_rows, invalid_rows


def setup_chinese_font() -> None:
    preferred_fonts = ["Microsoft YaHei", "SimHei", "SimSun", "Arial Unicode MS"]
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    for font in preferred_fonts:
        if font in available_fonts:
            plt.rcParams["font.sans-serif"] = [font]
            break
    plt.rcParams["axes.unicode_minus"] = False


def bucket_progress(progress_values: list[float]) -> tuple[list[str], list[int], list[float]]:
    labels = [f"{start}-{start + 10}%" for start in range(0, 100, 10)] + [">=100%"]
    counts = [0 for _ in labels]

    for progress in progress_values:
        percent = progress * 100
        if percent >= 100:
            counts[-1] += 1
        elif percent < 0:
            counts[0] += 1
        else:
            counts[int(percent // 10)] += 1

    total = len(progress_values)
    ratios = [count / total * 100 if total else 0 for count in counts]
    return labels, counts, ratios


def save_detail_csv(progress_by_id: dict[str, float]) -> None:
    with DETAIL_CSV.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["学号", "学习进度百分比"])
        for student_id, progress in sorted(progress_by_id.items()):
            writer.writerow([student_id, f"{progress * 100:.2f}%"])


def save_chart(labels: list[str], ratios: list[float], counts: list[int]) -> None:
    setup_chinese_font()

    fig_width = max(10, len(labels) * 0.75)
    fig, ax = plt.subplots(figsize=(fig_width, 6), dpi=160)
    bars = ax.bar(labels, ratios, color="#3B82F6", edgecolor="#1E3A8A", linewidth=0.8)

    ax.set_title("重叠学生学习进度分布")
    ax.set_xlabel("学习进度百分比")
    ax.set_ylabel("学生占比（%）")
    ax.set_ylim(0, max(ratios) * 1.18 if ratios else 1)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.bar_label(bars, labels=[f"{ratio:.1f}%\n({count})" for ratio, count in zip(ratios, counts)], padding=3, fontsize=8)

    fig.tight_layout()
    fig.savefig(CHART_PNG)
    plt.close(fig)


def main() -> None:
    id_sets = {filename: read_student_ids(RAW_DIR / filename) for filename in OVERLAP_FILES}
    base_ids = id_sets[BASE_FILE]
    overlap_ids = set(base_ids)
    for filename in OVERLAP_FILES:
        overlap_ids &= id_sets[filename]

    progress_by_id, duplicate_rows, invalid_rows = read_credit_progress(overlap_ids)
    progress_values = list(progress_by_id.values())
    labels, counts, ratios = bucket_progress(progress_values)

    save_detail_csv(progress_by_id)
    save_chart(labels, ratios, counts)

    avg_progress = sum(progress_values) / len(progress_values) if progress_values else 0
    min_progress = min(progress_values) if progress_values else 0
    max_progress = max(progress_values) if progress_values else 0

    lines = [
        "重叠学生学习进度统计",
        f"分析组合：{'+'.join(Path(filename).stem for filename in OVERLAP_FILES)}",
        "口径：有效学生必须同时出现在上述全部 CSV 的学号集合中；学习进度取“学分相关数据.csv”的“百分比”字段。",
        "重复学号处理：若同一学生存在多条学分记录，取最高百分比作为该学生当前累计学习进度。",
        "",
        f"学生基本信息唯一学号数：{len(base_ids)}",
        f"组合重叠学生数：{len(overlap_ids)}",
        f"有有效学习进度的重叠学生数：{len(progress_values)}",
        f"学分相关数据中重复命中的记录数：{duplicate_rows}",
        f"学分相关数据中无效百分比记录数：{invalid_rows}",
        "",
        f"平均学习百分比：{avg_progress * 100:.2f}%",
        f"最高学习百分比：{max_progress * 100:.2f}%",
        f"最低学习百分比：{min_progress * 100:.2f}%",
        "",
        "学习进度分布：",
    ]

    for label, count, ratio in zip(labels, counts, ratios):
        lines.append(f"{label}：{ratio:.2f}%（{count}/{len(progress_values)}）")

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
