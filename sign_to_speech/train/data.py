"""Manifest + feature loading for lexical training."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from sign_to_speech.landmarks.normalize import FEAT_DIM, SEQ_LEN
from sign_to_speech.train.augment import augment_features
from sign_to_speech.train.features_extra import expand_features, feat_dim_for

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "sign_to_speech" / "dataset" / "lexical_manifest.json"
DEFAULT_FEATURES = ROOT / "sign_to_speech" / "landmarks" / "features"

# Source priority for --source-balance: real signers above scraped/synthetic.
SOURCE_PRIORITY = {
    "wlasl": 1.0,
    "signbank": 1.0,
    "hf_asl": 0.5,
    "synthetic": 0.25,
}
DEFAULT_SOURCE_MAX_SHARE = 0.5


def load_manifest(path: Path) -> List[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data.get("clips", []))


def _resolve_feature_path(raw: str) -> Optional[Path]:
    p = Path(raw)
    if p.is_file():
        return p
    alt = ROOT / raw
    if alt.is_file():
        return alt
    return None


def filter_clips_with_features(
    clips: Sequence[dict],
    features_dir: Path,
) -> List[dict]:
    out: List[dict] = []
    for c in clips:
        row = dict(c)
        existing = row.get("feature_path")
        if existing:
            resolved = _resolve_feature_path(str(existing))
            if resolved is not None:
                row["feature_path"] = str(resolved)
                out.append(row)
                continue
        p = features_dir / f"{c['clip_id']}.npy"
        if p.is_file():
            row["feature_path"] = str(p)
            out.append(row)
    return out


def build_class_index(clips: Sequence[dict]) -> Tuple[List[str], Dict[str, int]]:
    glosses = sorted({c["gloss"] for c in clips})
    return glosses, {g: i for i, g in enumerate(glosses)}


def merge_synth_train_only(
    real_clips: Sequence[dict],
    synth_clips: Sequence[dict],
) -> List[dict]:
    """Append synthetic clips forced onto the train split; leave val/test real-only."""
    out = [dict(c) for c in real_clips]
    for c in synth_clips:
        row = dict(c)
        row["split"] = "train"
        row["source"] = row.get("source") or "synthetic"
        row["signer_id"] = None
        out.append(row)
    return out


def merge_extra_train_only(
    base_clips: Sequence[dict],
    extra_clips: Sequence[dict],
) -> List[dict]:
    """Append extra-manifest clips forced onto train; leave val/test untouched.

    Keeps each row's `source` (for per-source metrics / DANN). Sets split=train.
    Preserves `variant` when present (e.g. degraded).
    """
    out = [dict(c) for c in base_clips]
    for c in extra_clips:
        row = dict(c)
        row["split"] = "train"
        out.append(row)
    return out


def build_source_index(clips: Sequence[dict]) -> Tuple[List[str], Dict[str, int]]:
    sources = sorted({str(c.get("source") or "unknown") for c in clips})
    return sources, {s: i for i, s in enumerate(sources)}


def apply_drop_list(
    clips: Sequence[dict],
    drop_ids: Sequence[str],
    *,
    train_only: bool = True,
) -> List[dict]:
    """Remove clip_ids from train (never from val/test when train_only=True)."""
    drop = set(str(x) for x in drop_ids)
    if not drop:
        return list(clips)
    out: List[dict] = []
    for c in clips:
        if c.get("clip_id") in drop and (
            not train_only or c.get("split") == "train"
        ):
            continue
        out.append(c)
    return out


def load_drop_list(path: Path) -> List[str]:
    """Load hf_drop_list-style JSON list or {\"drop\": [...]} / text one-id-per-line."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".json" or text.startswith("{") or text.startswith("["):
        data = json.loads(text)
        if isinstance(data, list):
            return [str(x) for x in data]
        for key in ("drop", "drop_list", "dropped_clip_ids", "clip_ids", "ids"):
            if key in data and isinstance(data[key], list):
                return [str(x) for x in data[key]]
        raise ValueError(f"drop-list JSON at {path} has no recognized list field")
    return [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]


class LandmarkDataset(Dataset):
    """Loads (64, 92) feature windows; optional train-time augmentation + feature_set."""

    def __init__(
        self,
        clips: Sequence[dict],
        class_to_idx: Dict[str, int],
        *,
        augment: bool = False,
        aug_strong: bool = False,
        aug_level: Optional[int] = None,
        aug_extra: Optional[Sequence[str]] = None,
        feature_set: str = "base",
        seed: int = 0,
        allowed_classes: Optional[Sequence[str]] = None,
    ) -> None:
        allowed = set(allowed_classes) if allowed_classes is not None else None
        self.clips: List[dict] = []
        for c in clips:
            if c["gloss"] not in class_to_idx:
                continue
            if allowed is not None and c["gloss"] not in allowed:
                continue
            self.clips.append(c)
        self.class_to_idx = class_to_idx
        self.augment = augment
        self.feature_set = str(feature_set or "base")
        self.aug_extra = [str(x).strip() for x in (aug_extra or []) if str(x).strip()]
        if aug_level is not None:
            self.aug_level = int(aug_level)
        else:
            self.aug_level = 1 if aug_strong else 0
        self.aug_strong = self.aug_level >= 1
        self._rng = np.random.default_rng(seed)
        # Validate feature_set early.
        feat_dim_for(self.feature_set)

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str, str]:
        row = self.clips[idx]
        feats = np.load(row["feature_path"]).astype(np.float32)
        if feats.shape != (SEQ_LEN, FEAT_DIM):
            raise ValueError(
                f"{row['clip_id']}: expected {(SEQ_LEN, FEAT_DIM)}, got {feats.shape}"
            )
        if self.augment:
            # Per-item stream from a forked rng so workers stay reproducible-ish.
            child = np.random.default_rng(self._rng.integers(0, 2**31 - 1))
            feats = augment_features(
                feats,
                child,
                level=self.aug_level,
                extra=self.aug_extra or None,
            )
        feats = expand_features(feats, self.feature_set)
        y = self.class_to_idx[row["gloss"]]
        source = str(row.get("source") or "unknown")
        return torch.from_numpy(feats), y, row["gloss"], source


def _base_sample_weights(
    dataset: LandmarkDataset,
    *,
    synth_weight: float = 1.0,
    degraded_weight: float = 1.0,
) -> List[float]:
    counts = Counter(c["gloss"] for c in dataset.clips)
    weights: List[float] = []
    for c in dataset.clips:
        w = 1.0 / float(counts[c["gloss"]])
        if c.get("source") == "synthetic":
            w *= float(synth_weight)
        if str(c.get("variant") or "") == "degraded":
            w *= float(degraded_weight)
        weights.append(w)
    return weights


def _cap_source_shares(
    weights: Sequence[float],
    sources: Sequence[str],
    *,
    max_share: float = DEFAULT_SOURCE_MAX_SHARE,
    priority: Optional[Dict[str, float]] = None,
) -> List[float]:
    """Down-weight high-priority-penalized sources, then cap any source at max_share."""
    pri = priority or SOURCE_PRIORITY
    out = [float(w) * float(pri.get(s, 0.75)) for w, s in zip(weights, sources)]
    total = sum(out)
    if total <= 0 or max_share <= 0 or max_share >= 1.0:
        return out
    # Iteratively cap the largest over-share source.
    for _ in range(len(set(sources)) + 1):
        total = sum(out)
        if total <= 0:
            break
        by_src: Dict[str, float] = defaultdict(float)
        for w, s in zip(out, sources):
            by_src[s] += w
        over = [(s, mass) for s, mass in by_src.items() if mass / total > max_share + 1e-12]
        if not over:
            break
        # Cap the worst offender first.
        s_bad, mass = max(over, key=lambda kv: kv[1] / total)
        target = max_share * total
        scale = target / mass if mass > 0 else 1.0
        out = [w * scale if s == s_bad else w for w, s in zip(out, sources)]
    return out


def class_balanced_sampler(
    dataset: LandmarkDataset,
    seed: int = 0,
    *,
    synth_weight: float = 1.0,
    degraded_weight: float = 1.0,
    source_balance: bool = False,
    source_max_share: float = DEFAULT_SOURCE_MAX_SHARE,
    num_samples: Optional[int] = None,
) -> WeightedRandomSampler:
    """Inverse-frequency weights so rare glosses are oversampled.

    Synthetic clips (source == 'synthetic') are further multiplied by synth_weight
    so they can be down-weighted relative to real clips of the same gloss.
    Degraded variants (variant == 'degraded') use degraded_weight.

    With source_balance=True, apply SOURCE_PRIORITY (real signers above hf_asl /
    synthetic) and cap any single source at source_max_share of epoch mass.

    num_samples defaults to len(dataset) (one pass over the weighted pool).
    """
    weights = _base_sample_weights(
        dataset, synth_weight=synth_weight, degraded_weight=degraded_weight
    )
    if source_balance:
        sources = [str(c.get("source") or "unknown") for c in dataset.clips]
        weights = _cap_source_shares(
            weights, sources, max_share=float(source_max_share)
        )
    g = torch.Generator()
    g.manual_seed(seed)
    n = int(num_samples) if num_samples is not None else len(weights)
    n = max(1, n) if len(weights) else 0
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=n,
        replacement=True,
        generator=g,
    )


def train_clip_counts(clips: Sequence[dict]) -> Dict[str, int]:
    return dict(Counter(c["gloss"] for c in clips if c.get("split") == "train"))


def classes_with_min_train(clips: Sequence[dict], min_clips: int = 5) -> List[str]:
    counts = train_clip_counts(clips)
    return sorted(g for g, n in counts.items() if n >= min_clips)


def split_clips(clips: Sequence[dict]) -> Dict[str, List[dict]]:
    out: Dict[str, List[dict]] = defaultdict(list)
    for c in clips:
        out[c["split"]].append(c)
    return dict(out)


def limit_clips(clips: Sequence[dict], limit: Optional[int], seed: int = 0) -> List[dict]:
    """Deterministic subsample for smoke tests. Preserves split mix as much as possible."""
    if limit is None or limit >= len(clips):
        return list(clips)
    rng = np.random.default_rng(seed)
    by = split_clips(clips)
    # Proportional take from each split.
    total = len(clips)
    taken: List[dict] = []
    remaining = limit
    splits = [s for s in ("train", "val", "test") if s in by]
    for i, sp in enumerate(splits):
        bucket = by[sp]
        if i == len(splits) - 1:
            n = remaining
        else:
            n = max(1, int(round(limit * len(bucket) / total)))
            n = min(n, len(bucket), remaining - (len(splits) - 1 - i))
        idx = rng.choice(len(bucket), size=min(n, len(bucket)), replace=False)
        taken.extend(bucket[int(j)] for j in idx)
        remaining = limit - len(taken)
        if remaining <= 0:
            break
    return taken[:limit]
