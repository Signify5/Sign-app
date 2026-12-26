"""Sequence classifier over sts_landmarks_v1 features (optionally expanded).

Default arch=gru is TemporalConvGRU (unchanged state_dict layout). Optional
arches behind --arch: gru, tcn, transformer, gru_large.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from sign_to_speech.landmarks.normalize import FEAT_DIM, SEQ_LEN

ARCH_CHOICES = ("gru", "tcn", "transformer", "gru_large", "gru_xl", "gru_wide")


class TemporalConvGRU(nn.Module):
    """(B, T, F) -> logits (B, C) and optional embedding (B, D)."""

    def __init__(
        self,
        num_classes: int,
        feat_dim: int = FEAT_DIM,
        hidden: int = 128,
        embed_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.3,
        head: str = "cosine",
        temperature: float = 10.0,
        subcenters: int = 1,
    ) -> None:
        super().__init__()
        if head not in ("cosine", "linear"):
            raise ValueError(f"head must be 'cosine' or 'linear', got {head!r}")
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.embed_dim = embed_dim
        self.arch = "gru" if num_layers == 1 and hidden == 128 and embed_dim == 128 else "gru_large"
        self.head_type = head
        self.logit_scale = nn.Parameter(torch.tensor(float(temperature)))

        self.front = nn.Sequential(
            nn.Conv1d(feat_dim, hidden, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.0 if num_layers == 1 else dropout,
        )
        self.proj = nn.Sequential(
            nn.Linear(hidden * 2, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
        )
        if head == "cosine":
            self.subcenters = max(1, int(subcenters))
            self.weight = nn.Parameter(torch.empty(num_classes * self.subcenters, embed_dim))
            nn.init.xavier_uniform_(self.weight)
            self.bias = None
        else:
            self.fc = nn.Linear(embed_dim, num_classes)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, F) -> embedding (B, D)."""
        h = self.front(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.gru(h)
        pooled = out.mean(dim=1)
        return self.proj(pooled)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (logits, embedding)."""
        emb = self.encode(x)
        if self.head_type == "cosine":
            emb_n = F.normalize(emb, dim=-1)
            w_n = F.normalize(self.weight, dim=-1)
            cos = emb_n @ w_n.t()
            if self.subcenters > 1:  # sub-center head: best of k centres per class
                cos = cos.view(cos.size(0), -1, self.subcenters).amax(dim=-1)
            logits = self.logit_scale.clamp(min=1e-2) * cos
        else:
            logits = self.fc(emb)
        return logits, emb

    def resize_num_classes(self, num_classes: int) -> None:
        """Grow/shrink the classification head (used when expanding after pretrain)."""
        if num_classes == self.num_classes:
            return
        device = next(self.parameters()).device
        if self.head_type == "cosine":
            new_w = torch.empty(num_classes, self.embed_dim, device=device)
            nn.init.xavier_uniform_(new_w)
            n = min(num_classes, self.num_classes)
            new_w[:n].copy_(self.weight[:n].detach())
            self.weight = nn.Parameter(new_w)
        else:
            new_fc = nn.Linear(self.embed_dim, num_classes).to(device)
            n = min(num_classes, self.num_classes)
            new_fc.weight.data[:n].copy_(self.fc.weight.data[:n])
            new_fc.bias.data[:n].copy_(self.fc.bias.data[:n])
            self.fc = new_fc
        self.num_classes = num_classes


def _apply_head(
    emb: torch.Tensor,
    *,
    head_type: str,
    weight: Optional[nn.Parameter],
    fc: Optional[nn.Module],
    logit_scale: nn.Parameter,
) -> torch.Tensor:
    if head_type == "cosine":
        emb_n = F.normalize(emb, dim=-1)
        w_n = F.normalize(weight, dim=-1)
        return logit_scale.clamp(min=1e-2) * (emb_n @ w_n.t())
    return fc(emb)


class _TemporalBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        pad = ((5 - 1) // 2) * dilation
        self.conv1 = nn.Conv1d(
            channels, channels, kernel_size=5, padding=pad, dilation=dilation
        )
        self.conv2 = nn.Conv1d(
            channels, channels, kernel_size=5, padding=pad, dilation=dilation
        )
        self.drop = nn.Dropout(dropout)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.conv1(x))
        y = self.drop(y)
        y = self.act(self.conv2(y))
        y = self.drop(y)
        return self.act(x + y)


class TCNClassifier(nn.Module):
    """Dilated residual TCN (k=5, dilations 1,2,4,8) + avg/max pool + head."""

    def __init__(
        self,
        num_classes: int,
        feat_dim: int = FEAT_DIM,
        hidden: int = 128,
        embed_dim: int = 128,
        dropout: float = 0.3,
        head: str = "cosine",
        temperature: float = 10.0,
        dilations: Tuple[int, ...] = (1, 2, 4, 8),
    ) -> None:
        super().__init__()
        if head not in ("cosine", "linear"):
            raise ValueError(f"head must be 'cosine' or 'linear', got {head!r}")
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.embed_dim = embed_dim
        self.arch = "tcn"
        self.head_type = head
        self.logit_scale = nn.Parameter(torch.tensor(float(temperature)))
        self.in_proj = nn.Conv1d(feat_dim, hidden, kernel_size=1)
        self.blocks = nn.Sequential(
            *[_TemporalBlock(hidden, d, dropout) for d in dilations]
        )
        self.proj = nn.Sequential(
            nn.Linear(hidden * 2, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
        )
        if head == "cosine":
            self.weight = nn.Parameter(torch.empty(num_classes, embed_dim))
            nn.init.xavier_uniform_(self.weight)
            self.fc = None
        else:
            self.fc = nn.Linear(embed_dim, num_classes)
            self.weight = None

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x.transpose(1, 2))
        h = self.blocks(h)
        avg = h.mean(dim=-1)
        mx = h.max(dim=-1).values
        return self.proj(torch.cat([avg, mx], dim=-1))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        emb = self.encode(x)
        logits = _apply_head(
            emb,
            head_type=self.head_type,
            weight=self.weight,
            fc=self.fc,
            logit_scale=self.logit_scale,
        )
        return logits, emb

    def resize_num_classes(self, num_classes: int) -> None:
        if num_classes == self.num_classes:
            return
        device = next(self.parameters()).device
        if self.head_type == "cosine":
            new_w = torch.empty(num_classes, self.embed_dim, device=device)
            nn.init.xavier_uniform_(new_w)
            n = min(num_classes, self.num_classes)
            new_w[:n].copy_(self.weight[:n].detach())
            self.weight = nn.Parameter(new_w)
        else:
            new_fc = nn.Linear(self.embed_dim, num_classes).to(device)
            n = min(num_classes, self.num_classes)
            new_fc.weight.data[:n].copy_(self.fc.weight.data[:n])
            new_fc.bias.data[:n].copy_(self.fc.bias.data[:n])
            self.fc = new_fc
        self.num_classes = num_classes


class TransformerClassifier(nn.Module):
    """Small pre-norm Transformer + attention pooling. ONNX-friendly ops only."""

    def __init__(
        self,
        num_classes: int,
        feat_dim: int = FEAT_DIM,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 4,
        embed_dim: int = 128,
        dropout: float = 0.2,
        head: str = "cosine",
        temperature: float = 10.0,
        seq_len: int = SEQ_LEN,
    ) -> None:
        super().__init__()
        if head not in ("cosine", "linear"):
            raise ValueError(f"head must be 'cosine' or 'linear', got {head!r}")
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.embed_dim = embed_dim
        self.arch = "transformer"
        self.head_type = head
        self.logit_scale = nn.Parameter(torch.tensor(float(temperature)))
        self.input_proj = nn.Linear(feat_dim, d_model)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.pool_query = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.pool_query, std=0.02)
        self.pool_score = nn.Linear(d_model, d_model)
        self.proj = nn.Sequential(
            nn.Linear(d_model, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
        )
        if head == "cosine":
            self.weight = nn.Parameter(torch.empty(num_classes, embed_dim))
            nn.init.xavier_uniform_(self.weight)
            self.fc = None
        else:
            self.fc = nn.Linear(embed_dim, num_classes)
            self.weight = None

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        h = self.input_proj(x) + self.pos[:, :t, :]
        h = self.encoder(h)
        q = self.pool_query.expand(h.size(0), -1, -1)
        scores = torch.matmul(q, self.pool_score(h).transpose(1, 2))
        weights = torch.softmax(scores, dim=-1)
        pooled = torch.matmul(weights, h).squeeze(1)
        return self.proj(pooled)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        emb = self.encode(x)
        logits = _apply_head(
            emb,
            head_type=self.head_type,
            weight=self.weight,
            fc=self.fc,
            logit_scale=self.logit_scale,
        )
        return logits, emb

    def resize_num_classes(self, num_classes: int) -> None:
        if num_classes == self.num_classes:
            return
        device = next(self.parameters()).device
        if self.head_type == "cosine":
            new_w = torch.empty(num_classes, self.embed_dim, device=device)
            nn.init.xavier_uniform_(new_w)
            n = min(num_classes, self.num_classes)
            new_w[:n].copy_(self.weight[:n].detach())
            self.weight = nn.Parameter(new_w)
        else:
            new_fc = nn.Linear(self.embed_dim, num_classes).to(device)
            n = min(num_classes, self.num_classes)
            new_fc.weight.data[:n].copy_(self.fc.weight.data[:n])
            new_fc.bias.data[:n].copy_(self.fc.bias.data[:n])
            self.fc = new_fc
        self.num_classes = num_classes


class PhonologicalHeads(nn.Module):
    """Training-only linear heads on the embedding (not exported to ONNX)."""

    def __init__(self, embed_dim: int, attr_num_classes: Dict[str, int]) -> None:
        super().__init__()
        self.attrs = sorted(attr_num_classes.keys())
        self.heads = nn.ModuleDict(
            {a: nn.Linear(embed_dim, int(attr_num_classes[a])) for a in self.attrs}
        )

    def forward(self, emb: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {a: self.heads[a](emb) for a in self.attrs}


class TemperatureScaler(nn.Module):
    """Single-parameter temperature for logit calibration (fit on val only)."""

    def __init__(self, init: float = 1.0) -> None:
        super().__init__()
        self.log_t = nn.Parameter(torch.tensor(float(init)).log())

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_t.exp().clamp(min=1e-3)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def build_model(
    num_classes: int,
    *,
    head: str = "cosine",
    hidden: int = 128,
    embed_dim: int = 128,
    dropout: float = 0.3,
    feat_dim: int = FEAT_DIM,
    arch: str = "gru",
    num_layers: int = 1,
    subcenters: int = 1,
) -> nn.Module:
    arch = str(arch).lower()
    if int(subcenters) > 1 and (head != "cosine" or arch not in ("gru", "gru_large", "gru_wide")):
        raise ValueError("subcenters needs a cosine head on a gru, gru_large or gru_wide model")
    if arch == "gru":
        return TemporalConvGRU(
            num_classes=num_classes,
            feat_dim=feat_dim,
            hidden=hidden,
            embed_dim=embed_dim,
            num_layers=num_layers,
            dropout=dropout,
            head=head,
            subcenters=subcenters,
        )
    if arch == "gru_large":
        m = TemporalConvGRU(
            num_classes=num_classes,
            feat_dim=feat_dim,
            hidden=256,
            embed_dim=192,
            num_layers=2,
            dropout=dropout,
            head=head,
            subcenters=subcenters,
        )
        m.arch = "gru_large"
        return m
    if arch == "gru_wide":
        # wider than gru_large but still 2 layers (3 layers underfit in gru_xl)
        m = TemporalConvGRU(
            num_classes=num_classes,
            feat_dim=feat_dim,
            hidden=384,
            embed_dim=256,
            num_layers=2,
            dropout=dropout,
            head=head,
            subcenters=subcenters,
        )
        m.arch = "gru_wide"
        return m
    if arch == "gru_xl":
        m = TemporalConvGRU(
            num_classes=num_classes,
            feat_dim=feat_dim,
            hidden=384,
            embed_dim=256,
            num_layers=3,
            dropout=dropout,
            head=head,
        )
        m.arch = "gru_xl"
        return m
    if arch == "tcn":
        return TCNClassifier(
            num_classes=num_classes,
            feat_dim=feat_dim,
            hidden=128,
            embed_dim=embed_dim,
            dropout=dropout,
            head=head,
        )
    if arch == "transformer":
        return TransformerClassifier(
            num_classes=num_classes,
            feat_dim=feat_dim,
            d_model=128,
            nhead=4,
            num_layers=4,
            embed_dim=embed_dim,
            dropout=0.2 if abs(float(dropout) - 0.3) < 1e-9 else dropout,
            head=head,
        )
    raise ValueError(f"unknown arch {arch!r}; expected one of {ARCH_CHOICES}")


class _GradReverseFn(torch.autograd.Function):
    """Gradient reversal for domain-adversarial training (Ganin et al.)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return _GradReverseFn.apply(x, float(lambd))


class SourceClassifier(nn.Module):
    """Small source head used only during DANN training (never exported)."""

    def __init__(self, embed_dim: int, num_sources: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden, num_sources),
        )

    def forward(self, emb: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
        return self.net(grad_reverse(emb, lambd))


MODEL_INPUT_SHAPE = (1, SEQ_LEN, FEAT_DIM)
