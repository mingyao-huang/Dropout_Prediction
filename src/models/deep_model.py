from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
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
            "dynamic_seq": torch.as_tensor(self.data["dynamic_seq"][idx], dtype=torch.float32),
            "sequence_length": torch.as_tensor(self.data["sequence_length"][idx], dtype=torch.long),
            "id": self.data["id"][idx],
        }
        if self.data.get("label") is not None:
            item["label"] = torch.as_tensor(self.data["label"][idx], dtype=torch.float32)
        return item


class StudentSideEncoder(nn.Module):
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
            nn.LayerNorm(hidden_dim),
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


class TemporalBehaviorEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        bidirectional: bool,
    ):
        super().__init__()
        self.bidirectional = bidirectional
        self.input_projection = nn.Sequential(
            nn.Linear(max(input_dim, 1), hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        gru_output_dim = hidden_dim * (2 if bidirectional else 1)
        self.output_projection = nn.Sequential(
            nn.Linear(gru_output_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, sequence: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if sequence.shape[-1] == 0:
            sequence = torch.zeros((*sequence.shape[:-1], 1), device=sequence.device)
        projected = self.input_projection(sequence)
        packed = pack_padded_sequence(
            projected,
            lengths.detach().cpu().clamp(min=1),
            batch_first=True,
            enforce_sorted=False,
        )
        _, hidden = self.gru(packed)
        if self.bidirectional:
            representation = torch.cat([hidden[-2], hidden[-1]], dim=-1)
        else:
            representation = hidden[-1]
        return self.output_projection(representation)


class GatedFusionModel(nn.Module):
    def __init__(
        self,
        cat_cardinalities: list[int],
        num_static_num_features: int,
        num_dynamic_features: int,
        embedding_dim: int = 16,
        hidden_dim: int = 128,
        dropout: float = 0.2,
        recurrent_layers: int = 1,
        bidirectional: bool = False,
    ):
        super().__init__()
        self.student_encoder = StudentSideEncoder(
            cat_cardinalities, num_static_num_features, embedding_dim, hidden_dim, dropout
        )
        self.dynamic_encoder = TemporalBehaviorEncoder(
            num_dynamic_features,
            hidden_dim,
            recurrent_layers,
            dropout,
            bidirectional,
        )
        self.gate_static = nn.Linear(hidden_dim * 2, hidden_dim)
        self.gate_dynamic = nn.Linear(hidden_dim * 2, hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, batch: dict[str, torch.Tensor]):
        student_repr = self.student_encoder(batch["static_cat"], batch["static_num"])
        dynamic_repr = self.dynamic_encoder(batch["dynamic_seq"], batch["sequence_length"])
        fusion_input = torch.cat([student_repr, dynamic_repr], dim=-1)
        gate_static = torch.sigmoid(self.gate_static(fusion_input))
        gate_dynamic = torch.sigmoid(self.gate_dynamic(fusion_input))
        fused_static = gate_static * student_repr
        fused_dynamic = gate_dynamic * dynamic_repr
        logits = self.classifier(torch.cat([fused_static, fused_dynamic], dim=-1)).squeeze(-1)
        return logits, {"gate_static": gate_static, "gate_dynamic": gate_dynamic}
