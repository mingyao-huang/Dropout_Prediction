from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from feature_engineering import (  # noqa: E402
    build_behavior_aggregate_features,
    build_behavior_timestep_features,
    build_current_model_table,
)
from models.deep_model import GatedFusionModel  # noqa: E402


class CurrentPipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = {
            "data": {"id_col": "学号", "label_col": "是否辍学"},
            "preprocessing": {"current_year": 2026, "min_category_count": 1},
            "temporal": {"max_sequence_length": 2, "include_sequence_length_feature": False},
        }
        self.behavior = pd.DataFrame(
            {
                "学期": ["202403", "202409", "202509"],
                "学号": ["20001", "20001", "21001"],
                "在线天数": [1, 3, 2],
                "学生课程行为总数": [10, 30, 20],
                "学生浏览数据": [5, 15, 10],
                "学生提交形考数": [1, 2, 1],
                "学生被评阅形考数": [1, 2, 1],
                "学生发帖总次数": [0, 1, 0],
                "学生回帖总次数": [0, 1, 0],
                "学生被回帖数": [0, 1, 0],
                "学生访问时长": [100, 300, 200],
            }
        )

    def test_behavior_is_sorted_and_absolute_term_is_not_feature(self) -> None:
        steps = build_behavior_timestep_features(self.behavior, self.config)
        self.assertEqual(steps.loc[steps["学号"] == "20001", "学期"].tolist(), ["202403", "202409"])
        aggregate = build_behavior_aggregate_features(self.behavior, self.config)
        self.assertNotIn("学期", aggregate.columns)
        self.assertNotIn("行为_观测学期数", aggregate.columns)
        slope = aggregate.loc[aggregate["学号"] == "20001", "行为_趋势_在线天数"].iloc[0]
        self.assertEqual(float(slope), 2.0)

    def test_current_model_table_has_one_row_per_student(self) -> None:
        students = pd.DataFrame(
            {
                "学号": ["20001", "21001"],
                "分部代码": ["330", "330"],
                "班级信息": ["2020秋", "2021秋"],
                "出生日期": ["1990", "1995"],
                "专业层次": ["本科", "专科"],
                "性别": ["男", "女"],
            }
        )
        courses = pd.DataFrame(
            {
                "单位代码": ["330"],
                "分部开设课程数": [10],
                "分部课程学分有效数": [10],
                "分部课程总学分": [30.0],
                "分部课程平均学分": [3.0],
                "分部课程学分标准差": [0.5],
                "分部课程最低学分": [1.0],
                "分部课程最高学分": [5.0],
                "分部统设课程比例": [0.5],
                "分部必修课程比例": [0.6],
                "分部选修课程比例": [0.4],
                "分部总部考试课程比例": [0.2],
                "分部课程学分缺失比例": [0.0],
            }
        )
        labels = pd.DataFrame({"学号": ["20001", "21001"], "是否辍学": ["辍学", "未辍学"]})
        result = build_current_model_table(students, self.behavior, courses, labels, self.config)
        self.assertEqual(len(result), 2)
        self.assertEqual(result["学号"].nunique(), 2)
        self.assertEqual(result["是否辍学"].tolist(), [1, 0])
        self.assertEqual(result["入学年份"].tolist(), [2020.0, 2021.0])

    def test_gated_gru_forward_shape(self) -> None:
        import torch

        model = GatedFusionModel(
            cat_cardinalities=[4, 3],
            num_static_num_features=5,
            num_dynamic_features=7,
            embedding_dim=4,
            hidden_dim=8,
            dropout=0.1,
        )
        batch = {
            "static_cat": torch.tensor([[1, 2], [2, 1]], dtype=torch.long),
            "static_num": torch.randn(2, 5),
            "dynamic_seq": torch.randn(2, 3, 7),
            "sequence_length": torch.tensor([3, 2], dtype=torch.long),
        }
        logits, gates = model(batch)
        self.assertEqual(tuple(logits.shape), (2,))
        self.assertEqual(tuple(gates["gate_static"].shape), (2, 8))
        self.assertEqual(tuple(gates["gate_dynamic"].shape), (2, 8))


if __name__ == "__main__":
    unittest.main()
