# -*- coding: utf-8 -*-
"""Ortak model tanımları (DynamicDANN ve Gradient Reversal Layer)."""

import torch
import torch.nn as nn


class GradReverse(torch.autograd.Function):
    """İleri geçişte birim işlem, geri geçişte gradyanı -lambda_ ile çarpar."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, lambda_: float) -> torch.Tensor:
        ctx.lambda_ = float(lambda_)
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambda_ * grad_output, None


class DynamicDANN(nn.Module):
    """Gen ekspresyonu ve ilaç parmak izini birleştiren DANN / Source-Only mimarisi."""

    def __init__(self, gene_dim: int, drug_dim: int = 1024, dropout: float = 0.3):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Linear(gene_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )
        self.task_predictor = nn.Sequential(
            nn.Linear(128 + drug_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        self.domain_classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, g: torch.Tensor, d: torch.Tensor = None, lambda_: float = 1.0):
        feat = self.feature_extractor(g)
        rev_feat = GradReverse.apply(feat, lambda_)
        dom_logits = self.domain_classifier(rev_feat)
        task_logits = (
            self.task_predictor(torch.cat([feat, d], dim=1))
            if d is not None
            else None
        )
        return task_logits, dom_logits, feat

    def predict_task(self, g: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        feat = self.feature_extractor(g)
        return self.task_predictor(torch.cat([feat, d], dim=1))
