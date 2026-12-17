"""Gated Attention-Based Multiple Instance Learning (Gated ABMIL) model.

Reference:
    Ilse, M., Tomczak, J., & Welling, M. (2018).
    Attention-based Deep Multiple Instance Learning (ICML 2018).
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedABMIL(nn.Module):
    """Gated ABMIL classifier for Whole-Slide Image (WSI) bag embeddings.

    Architecture:
        1. Instance projection: Linear(input_dim -> hidden_dim) + ReLU + Dropout(dropout)
        2. Gated Attention Pooling:
            a_i = softmax_i( w^T ( tanh(V h_i) * sigmoid(U h_i) ) )
            z = sum_i a_i h_i
        3. Bag-level classifier: Linear(hidden_dim -> num_classes)
    """

    def __init__(
        self,
        input_dim: int = 1024,
        hidden_dim: int = 256,
        attention_dim: int = 128,
        dropout: float = 0.25,
        num_classes: int = 6,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.attention_dim = attention_dim
        self.num_classes = num_classes

        self.feature_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
        )

        # Gated attention branches: V (tanh) and U (sigmoid)
        self.attention_V = nn.Sequential(
            nn.Linear(hidden_dim, attention_dim),
            nn.Tanh(),
        )
        self.attention_U = nn.Sequential(
            nn.Linear(hidden_dim, attention_dim),
            nn.Sigmoid(),
        )
        self.attention_w = nn.Linear(attention_dim, 1)

        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass for a single WSI bag.

        Args:
            x: Patch embeddings of shape (N, input_dim) or (1, N, input_dim).

        Returns:
            logits: Class logits of shape (1, num_classes).
            attention_weights: Normalized attention weights of shape (1, N), summing to 1.
        """
        if x.ndim == 3:
            if x.shape[0] != 1:
                raise ValueError(
                    f"GatedABMIL expects batch_size=1 WSI per forward pass, got shape {tuple(x.shape)}"
                )
            x = x.squeeze(0)
        elif x.ndim != 2:
            raise ValueError(f"Expected 2D or 3D input tensor, got shape {tuple(x.shape)}")

        # (N, hidden_dim)
        h = self.feature_proj(x)

        # Gated attention scores: (N, attention_dim) -> (N, 1) -> (1, N)
        gated = self.attention_V(h) * self.attention_U(h)
        raw_scores = self.attention_w(gated).transpose(0, 1)  # (1, N)
        attention_weights = F.softmax(raw_scores, dim=1)  # (1, N)

        # Weighted bag embedding: (1, N) @ (N, hidden_dim) -> (1, hidden_dim)
        bag_embedding = torch.mm(attention_weights, h)

        # Classification logits: (1, num_classes)
        logits = self.classifier(bag_embedding)
        return logits, attention_weights
