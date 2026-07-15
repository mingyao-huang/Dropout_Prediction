from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.utils.data import Dataset


class DropoutDataset(Dataset):
    def __init__(self, processed_data: dict[str, Any]):
        self.data = processed_data

    def __len__(self) -> int:
        return len(self.data["id"])

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = {
            "static_cat": torch.as_tensor(self.data["static_cat"][idx], dtype=torch.long),
            "static_num": torch.as_tensor(self.data["static_num"][idx], dtype=torch.float32),
            "behavior_num": torch.as_tensor(self.data["behavior_num"][idx], dtype=torch.float32),
            "grade_num": torch.as_tensor(self.data["grade_num"][idx], dtype=torch.float32),
            "id": self.data["id"][idx],
        }
        if self.data.get("label") is not None:
            item["label"] = torch.as_tensor(self.data["label"][idx], dtype=torch.float32)
        return item


class StaticEncoder(nn.Module):
    def __init__(
        self,
        cat_cardinalities: list[int],
        num_static_num_features: int,
        embedding_dim: int,
        hidden_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.embeddings = nn.ModuleList(
            [nn.Embedding(cardinality, embedding_dim, padding_idx=0) for cardinality in cat_cardinalities]
        )
        input_dim = len(cat_cardinalities) * embedding_dim + num_static_num_features
        self.encoder = nn.Sequential(
            nn.Linear(max(input_dim, 1), hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, static_cat: torch.Tensor, static_num: torch.Tensor) -> torch.Tensor:
        parts = []
        if self.embeddings:
            parts.extend(embedding(static_cat[:, i]) for i, embedding in enumerate(self.embeddings))
        if static_num.shape[-1] > 0:
            parts.append(static_num)
        if not parts:
            parts.append(torch.zeros((static_cat.shape[0], 1), device=static_cat.device))
        return self.encoder(torch.cat(parts, dim=-1))


class BehaviorEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(max(input_dim, 1), 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, behavior_num: torch.Tensor) -> torch.Tensor:
        if behavior_num.shape[-1] == 0:
            behavior_num = torch.zeros((behavior_num.shape[0], 1), device=behavior_num.device)
        return self.encoder(behavior_num)


class GradeEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(max(input_dim, 1), 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, grade_num: torch.Tensor) -> torch.Tensor:
        if grade_num.shape[-1] == 0:
            grade_num = torch.zeros((grade_num.shape[0], 1), device=grade_num.device)
        return self.encoder(grade_num)


class GatedFusionModel(nn.Module):
    def __init__(
        self,
        cat_cardinalities: list[int],
        num_static_num_features: int,
        num_behavior_features: int,
        num_grade_features: int,
        embedding_dim: int = 16,
        hidden_dim: int = 128,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.static_encoder = StaticEncoder(
            cat_cardinalities, num_static_num_features, embedding_dim, hidden_dim, dropout
        )
        self.behavior_encoder = BehaviorEncoder(num_behavior_features, hidden_dim, dropout)
        self.grade_encoder = GradeEncoder(num_grade_features, hidden_dim, dropout)
        self.gate_behavior = nn.Linear(hidden_dim * 3, hidden_dim)
        self.gate_grade = nn.Linear(hidden_dim * 3, hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, batch: dict[str, torch.Tensor]):
        static_repr = self.static_encoder(batch["static_cat"], batch["static_num"])
        behavior_repr = self.behavior_encoder(batch["behavior_num"])
        grade_repr = self.grade_encoder(batch["grade_num"])

        fusion_input = torch.cat([static_repr, behavior_repr, grade_repr], dim=-1)
        gate_behavior = torch.sigmoid(self.gate_behavior(fusion_input))
        gate_grade = torch.sigmoid(self.gate_grade(fusion_input))
        fused_behavior = gate_behavior * behavior_repr
        fused_grade = gate_grade * grade_repr
        final_repr = torch.cat([static_repr, fused_behavior, fused_grade], dim=-1)
        logits = self.classifier(final_repr).squeeze(-1)
        return logits, {"gate_behavior": gate_behavior, "gate_grade": gate_grade}

