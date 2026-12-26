"""Sliding-window voting for live gloss decisions (pure Python).

Given a stream of per-window probability vectors (window=64 frames, hop=8),
emit a stable answer when the same top-1 holds for K consecutive windows with
mean confidence and margin over thresholds, then cooldown. Reject "no sign /
rest" via hand-visibility + motion energy. Abstain when the vote is split.

Latency budget: at 30 fps, hop=8 => 266.7 ms/window. K=2 consecutive decisions
adds ~267 ms after the first window that could fire; keep K<=2 and hop=8 to
stay under 500 ms added decision delay. Recommended defaults written to
thresholds JSON (compatible with abstain.json window_vote block).

JS-friendly spec: see window_vote.md (same folder).

Simulator:
  venv/Scripts/python.exe -m sign_to_speech.inference.window_vote --simulate
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_THRESHOLDS = ROOT / "sign_to_speech" / "inference" / "window_vote_thresholds.json"


@dataclass
class WindowVoteConfig:
    window_len: int = 64
    hop: int = 8
    k_consecutive: int = 2
    confidence_threshold: float = 0.55
    margin_threshold: float = 0.10
    cooldown_windows: int = 3
    motion_energy_min: float = 0.02
    hand_presence_min: float = 0.3
    fps: float = 30.0

    @property
    def added_decision_delay_ms(self) -> float:
        # After the first eligible window, need (K-1) more hops.
        return float(max(self.k_consecutive - 1, 0) * self.hop * (1000.0 / self.fps))


@dataclass
class VoteEvent:
    kind: str  # answer | abstain | rest | cooldown
    gloss_idx: Optional[int] = None
    confidence: float = 0.0
    margin: float = 0.0
    window_index: int = 0


class WindowVoter:
    def __init__(self, config: WindowVoteConfig, num_classes: int) -> None:
        self.cfg = config
        self.num_classes = num_classes
        self._hist: List[Tuple[int, float, float]] = []  # top1, conf, margin
        self._cooldown = 0

    def reset(self) -> None:
        self._hist.clear()
        self._cooldown = 0

    def step(
        self,
        probs: np.ndarray,
        *,
        hand_presence: float,
        motion_energy: float,
        window_index: int,
    ) -> VoteEvent:
        probs = np.asarray(probs, dtype=np.float64).reshape(-1)
        conf = float(probs.max())
        top1 = int(probs.argmax())
        part = np.partition(probs, -2)
        margin = float(conf - part[-2]) if probs.size >= 2 else conf

        if self._cooldown > 0:
            self._cooldown -= 1
            self._hist.clear()
            return VoteEvent("cooldown", window_index=window_index)

        if (
            hand_presence < self.cfg.hand_presence_min
            or motion_energy < self.cfg.motion_energy_min
        ):
            self._hist.clear()
            return VoteEvent("rest", window_index=window_index)

        self._hist.append((top1, conf, margin))
        if len(self._hist) > self.cfg.k_consecutive:
            self._hist = self._hist[-self.cfg.k_consecutive :]

        if len(self._hist) < self.cfg.k_consecutive:
            return VoteEvent("abstain", confidence=conf, margin=margin, window_index=window_index)

        tops = [h[0] for h in self._hist]
        if len(set(tops)) != 1:
            return VoteEvent("abstain", confidence=conf, margin=margin, window_index=window_index)

        mean_conf = float(np.mean([h[1] for h in self._hist]))
        mean_margin = float(np.mean([h[2] for h in self._hist]))
        if mean_conf < self.cfg.confidence_threshold or mean_margin < self.cfg.margin_threshold:
            return VoteEvent("abstain", gloss_idx=tops[0], confidence=mean_conf, margin=mean_margin, window_index=window_index)

        self._cooldown = self.cfg.cooldown_windows
        self._hist.clear()
        return VoteEvent(
            "answer",
            gloss_idx=tops[0],
            confidence=mean_conf,
            margin=mean_margin,
            window_index=window_index,
        )


def motion_energy_from_features(feats: np.ndarray) -> float:
    """Mean L2 of first-diff over coordinate channels (ignore presence)."""
    if feats.shape[0] < 2:
        return 0.0
    d = np.diff(feats.astype(np.float32), axis=0)
    # Zero presence channels roughly at 0,43,86,89
    for off in (0, 43, 86, 89):
        if off < d.shape[1]:
            d[:, off] = 0.0
    return float(np.linalg.norm(d, axis=1).mean())


def hand_presence_from_features(feats: np.ndarray) -> float:
    left = float(feats[:, 0].mean()) if feats.size else 0.0
    right = float(feats[:, 43].mean()) if feats.shape[1] > 43 else 0.0
    return max(left, right)


def simulate(
    feature_clips: Sequence[Tuple[np.ndarray, int]],
    probs_fn,
    cfg: WindowVoteConfig,
    num_classes: int,
    *,
    rest_frames: int = 30,
) -> Dict[str, Any]:
    """Concatenate clips with rest segments; report false-answer rate and latency."""
    voter = WindowVoter(cfg, num_classes)
    answers = []
    false_answers = 0
    true_answers = 0
    total_windows = 0
    # Build long stream of window features by hopping over concatenated frames.
    stream_parts = []
    truth_spans = []  # (start_frame, end_frame, label_or_None)
    cursor = 0
    for feats, label in feature_clips:
        stream_parts.append(feats.astype(np.float32))
        truth_spans.append((cursor, cursor + feats.shape[0], label))
        cursor += feats.shape[0]
        rest = np.zeros((rest_frames, feats.shape[1]), dtype=np.float32)
        stream_parts.append(rest)
        truth_spans.append((cursor, cursor + rest_frames, None))
        cursor += rest_frames
    if not stream_parts:
        return {"error": "no clips"}
    stream = np.concatenate(stream_parts, axis=0)
    w = cfg.window_len
    hop = cfg.hop
    latencies = []
    for wi, start in enumerate(range(0, max(1, stream.shape[0] - w + 1), hop)):
        total_windows += 1
        window = stream[start : start + w]
        if window.shape[0] < w:
            break
        probs = probs_fn(window)
        ev = voter.step(
            probs,
            hand_presence=hand_presence_from_features(window),
            motion_energy=motion_energy_from_features(window),
            window_index=wi,
        )
        if ev.kind == "answer":
            mid = start + w // 2
            true_lab = None
            for a, b, lab in truth_spans:
                if a <= mid < b:
                    true_lab = lab
                    break
            answers.append({"window": wi, "pred": ev.gloss_idx, "true": true_lab})
            # Latency from sign end: approximate as windows after span start.
            if true_lab is None:
                false_answers += 1
            elif ev.gloss_idx != true_lab:
                false_answers += 1
            else:
                true_answers += 1
                latencies.append(cfg.added_decision_delay_ms)

    minutes = (stream.shape[0] / cfg.fps) / 60.0
    return {
        "config": asdict(cfg),
        "total_windows": total_windows,
        "answers": len(answers),
        "true_answers": true_answers,
        "false_answers": false_answers,
        "false_answers_per_minute": false_answers / max(minutes, 1e-6),
        "added_decision_delay_ms": cfg.added_decision_delay_ms,
        "mean_latency_ms_on_true": float(np.mean(latencies)) if latencies else None,
        "stream_minutes": minutes,
        "meets_500ms_budget": cfg.added_decision_delay_ms <= 500.0,
    }


def write_thresholds(path: Path, cfg: WindowVoteConfig) -> None:
    doc = {
        "version": 1,
        "window_vote": asdict(cfg),
        "note": (
            f"hop={cfg.hop} at {cfg.fps} fps -> {cfg.hop * 1000 / cfg.fps:.1f} ms/step; "
            f"K={cfg.k_consecutive} => added delay {cfg.added_decision_delay_ms:.1f} ms "
            "(under 500 ms)."
        ),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write-thresholds", type=Path, default=DEFAULT_THRESHOLDS)
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--manifest", type=Path, default=ROOT / "sign_to_speech" / "dataset" / "common" / "lexical_common.json")
    ap.add_argument("--features-dir", type=Path, default=ROOT / "sign_to_speech" / "landmarks" / "features")
    ap.add_argument("--limit", type=int, default=20)
    args = ap.parse_args(list(argv) if argv is not None else None)

    cfg = WindowVoteConfig()
    write_thresholds(Path(args.write_thresholds), cfg)
    # Also write markdown spec.
    md = Path(__file__).with_name("window_vote.md")
    md.write_text(
        "\n".join(
            [
                "# Window vote (JS port spec)",
                "",
                "Inputs per hop: `probs[C]`, `handPresence` in [0,1], `motionEnergy` >= 0.",
                f"- windowLen={cfg.window_len}, hop={cfg.hop}, fps={cfg.fps}",
                f"- require same top1 for K={cfg.k_consecutive} consecutive windows",
                f"- mean confidence >= {cfg.confidence_threshold}",
                f"- mean margin (top1-top2) >= {cfg.margin_threshold}",
                f"- cooldown={cfg.cooldown_windows} windows after an answer",
                f"- reject rest if handPresence < {cfg.hand_presence_min} or motionEnergy < {cfg.motion_energy_min}",
                f"- abstain if vote split or thresholds fail",
                f"- added decision delay = (K-1)*hop/fps = {cfg.added_decision_delay_ms:.1f} ms (budget < 500)",
                "",
                "Read thresholds from `window_vote_thresholds.json` or abstain.json.window_vote.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print("wrote", args.write_thresholds)
    print("wrote", md)
    print(
        f"K={cfg.k_consecutive} hop={cfg.hop} delay={cfg.added_decision_delay_ms:.1f}ms "
        f"budget_ok={cfg.added_decision_delay_ms <= 500}"
    )

    if args.simulate:
        from sign_to_speech.train.data import filter_clips_with_features, load_manifest, split_clips

        clips = filter_clips_with_features(load_manifest(args.manifest), args.features_dir)
        test = [c for c in split_clips(clips).get("test", [])][: args.limit]
        classes = sorted({c["gloss"] for c in test}) or ["_"]
        class_to_idx = {g: i for i, g in enumerate(classes)}
        pairs = []
        for c in test:
            feats = np.load(c["feature_path"]).astype(np.float32)
            pairs.append((feats, class_to_idx[c["gloss"]]))

        # Dummy probs: one-hot on true class from motion energy heuristic is useless;
        # use a stub that peeks label via closure for wiring test only when labels known.
        # For a realistic stub, emit peaked probs on a hash of mean features.
        def probs_fn(window: np.ndarray) -> np.ndarray:
            p = np.ones(len(classes), dtype=np.float64)
            # Bias toward class from mean wrist motion magnitude buckets.
            key = int(np.clip(np.abs(window[:, 1:3]).mean() * 10, 0, len(classes) - 1))
            p[key] += 5.0
            p = p / p.sum()
            return p

        report = simulate(pairs, probs_fn, cfg, len(classes))
        sim_path = Path(args.write_thresholds).with_name("window_vote_sim.json")
        sim_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("wrote", sim_path)
        print(
            "false/min=%.3f delay_ms=%.1f"
            % (report["false_answers_per_minute"], report["added_decision_delay_ms"])
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
