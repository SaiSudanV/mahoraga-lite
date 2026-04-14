"""
Performance Analyzer — The "Eyes" of the Neural Schema Update System.

Monitors the model during training and inference, collecting metrics
that the proposer uses to generate improvement suggestions.

Monitors:
  - Loss curves (train/val, per-domain)
  - Gradient flow (per-layer norms)
  - LTC tau distributions (time constant dynamics)
  - Attention entropy (focus patterns)
  - Inference quality (perplexity, confidence)
"""

import os
import json
import math
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field, asdict
from pathlib import Path


@dataclass
class AnalysisReport:
    """Structured output of the analyzer, consumed by the proposer."""
    timestamp: str = ""
    checkpoint_name: str = ""

    # Loss analysis
    train_losses: List[float] = field(default_factory=list)
    val_losses: List[float] = field(default_factory=list)
    loss_trend: str = ""            # "decreasing", "plateau", "increasing", "oscillating"
    loss_plateau_epochs: int = 0    # How many epochs loss hasn't improved
    loss_diverging: bool = False

    # Gradient health
    grad_norms_per_layer: Dict[str, float] = field(default_factory=dict)
    dead_layers: List[int] = field(default_factory=list)       # Layers with near-zero gradients
    exploding_layers: List[int] = field(default_factory=list)  # Layers with very high gradients

    # LTC dynamics
    tau_stats_per_layer: List[Dict] = field(default_factory=list)
    collapsed_tau_layers: List[int] = field(default_factory=list)  # Tau values all similar
    unstable_tau_layers: List[int] = field(default_factory=list)   # Tau values extreme

    # Learning rate
    current_lr: float = 0.0
    lr_history: List[float] = field(default_factory=list)

    # General
    total_steps: int = 0
    tokens_per_sec: float = 0.0
    perplexity: float = 0.0

    # Severity scores (0-1, higher = more urgent)
    severity_scores: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "AnalysisReport":
        with open(path) as f:
            return cls(**json.load(f))


class Analyzer:
    """
    Performance analyzer for the Neural Schema Update system.
    
    Collects and analyzes metrics from training_scripts logs and model state
    to produce an AnalysisReport for the proposer.
    """

    def __init__(
        self,
        log_dir: str = "logs",
        checkpoint_dir: str = "checkpoints",
    ):
        self.log_dir = log_dir
        self.checkpoint_dir = checkpoint_dir

    def analyze(self, checkpoint_name: Optional[str] = None) -> AnalysisReport:
        """
        Run full analysis and produce a report.
        
        Args:
            checkpoint_name: specific checkpoint to analyze (uses latest if None)
            
        Returns:
            AnalysisReport with findings and severity scores
        """
        from datetime import datetime

        report = AnalysisReport()
        report.timestamp = datetime.now().isoformat()
        report.checkpoint_name = checkpoint_name or "latest"

        # 1. Analyze training logs
        self._analyze_loss_curves(report)

        # 2. Analyze gradient health
        self._analyze_gradients(report)

        # 3. Analyze LTC dynamics
        self._analyze_ltc_dynamics(report, checkpoint_name)

        # 4. Compute overall severity scores
        self._compute_severity_scores(report)

        return report

    def _analyze_loss_curves(self, report: AnalysisReport):
        """Analyze training loss for plateaus, divergence, oscillation."""
        log_path = os.path.join(self.log_dir, "training_log.jsonl")
        if not os.path.exists(log_path):
            return

        metrics = []
        with open(log_path) as f:
            for line in f:
                try:
                    metrics.append(json.loads(line.strip()))
                except json.JSONDecodeError:
                    continue

        if not metrics:
            return

        # Extract losses and LR
        report.train_losses = [m["loss"] for m in metrics if "loss" in m]
        report.lr_history = [m["lr"] for m in metrics if "lr" in m]
        report.total_steps = metrics[-1].get("step", 0) if metrics else 0
        report.current_lr = report.lr_history[-1] if report.lr_history else 0.0

        # Compute tokens/sec average
        tok_rates = [m["tokens_per_sec"] for m in metrics if "tokens_per_sec" in m]
        report.tokens_per_sec = np.mean(tok_rates) if tok_rates else 0.0

        # Compute perplexity from latest loss
        if report.train_losses:
            latest_loss = report.train_losses[-1]
            report.perplexity = math.exp(min(latest_loss, 20))  # Cap to avoid overflow

        # Detect loss trend
        report.loss_trend = self._detect_trend(report.train_losses)

        # Detect plateau (loss not improving for last N% of training)
        if len(report.train_losses) > 20:
            recent = report.train_losses[-10:]
            earlier = report.train_losses[-20:-10]
            improvement = (np.mean(earlier) - np.mean(recent)) / max(np.mean(earlier), 1e-8)
            if improvement < 0.01:  # Less than 1% improvement
                report.loss_plateau_epochs = len(recent)

        # Detect divergence
        if len(report.train_losses) > 5:
            recent_5 = report.train_losses[-5:]
            if all(recent_5[i] > recent_5[i-1] for i in range(1, len(recent_5))):
                report.loss_diverging = True

    def _analyze_gradients(self, report: AnalysisReport):
        """Analyze gradient norms from training_scripts logs."""
        log_path = os.path.join(self.log_dir, "training_log.jsonl")
        if not os.path.exists(log_path):
            return

        grad_norms = []
        with open(log_path) as f:
            for line in f:
                try:
                    m = json.loads(line.strip())
                    if "grad_norm" in m:
                        grad_norms.append(m["grad_norm"])
                except json.JSONDecodeError:
                    continue

        if not grad_norms:
            return

        # Simple global gradient analysis
        mean_norm = np.mean(grad_norms)
        max_norm = np.max(grad_norms)

        report.grad_norms_per_layer = {
            "global_mean": float(mean_norm),
            "global_max": float(max_norm),
            "global_std": float(np.std(grad_norms)),
        }

        # Detect exploding gradients
        if max_norm > 10.0:
            report.exploding_layers = [-1]  # -1 = global issue

    def _analyze_ltc_dynamics(self, report: AnalysisReport, checkpoint_name: Optional[str] = None):
        """Analyze LTC tau distributions from checkpoint stats."""
        # Find the latest checkpoint with LTC stats
        if checkpoint_name:
            stats_path = os.path.join(self.checkpoint_dir, checkpoint_name, "ltc_stats.json")
        else:
            stats_path = self._find_latest_ltc_stats()

        if not stats_path or not os.path.exists(stats_path):
            return

        with open(stats_path) as f:
            ltc_stats = json.load(f)

        report.tau_stats_per_layer = ltc_stats

        # Analyze each layer's tau health
        for stat in ltc_stats:
            layer_idx = stat.get("layer", -1)

            tau_std = stat.get("tau_bias_std", 0)
            tau_min = stat.get("tau_bias_min", 0)
            tau_max = stat.get("tau_bias_max", 0)
            tau_mean = stat.get("tau_bias_mean", 1)

            # Collapsed tau: all values too similar (not adapting)
            if tau_std < 0.01:
                report.collapsed_tau_layers.append(layer_idx)

            # Unstable tau: extreme range
            if tau_max > 50 or tau_min < 0.02:
                report.unstable_tau_layers.append(layer_idx)

    def _compute_severity_scores(self, report: AnalysisReport):
        """Compute 0-1 severity scores for each issue category."""
        scores = {}

        # Loss plateau severity
        if report.loss_plateau_epochs > 0:
            scores["loss_plateau"] = min(report.loss_plateau_epochs / 10, 1.0)
        else:
            scores["loss_plateau"] = 0.0

        # Divergence severity
        scores["loss_divergence"] = 1.0 if report.loss_diverging else 0.0

        # Gradient health
        if report.exploding_layers:
            scores["gradient_explosion"] = 0.8
        elif report.dead_layers:
            scores["dead_layers"] = 0.6
        else:
            scores["gradient_health"] = 0.0

        # LTC dynamics
        n_layers = len(report.tau_stats_per_layer) if report.tau_stats_per_layer else 1
        if report.collapsed_tau_layers:
            scores["tau_collapse"] = len(report.collapsed_tau_layers) / n_layers
        if report.unstable_tau_layers:
            scores["tau_instability"] = len(report.unstable_tau_layers) / n_layers

        report.severity_scores = scores

    def _detect_trend(self, values: List[float], window: int = 10) -> str:
        """Detect the trend in a series of values."""
        if len(values) < window * 2:
            return "insufficient_data"

        recent = values[-window:]
        earlier = values[-window*2:-window]

        recent_mean = np.mean(recent)
        earlier_mean = np.mean(earlier)
        recent_std = np.std(recent)

        change = (recent_mean - earlier_mean) / max(abs(earlier_mean), 1e-8)

        if change < -0.05:
            return "decreasing"
        elif change > 0.05:
            return "increasing"
        elif recent_std > abs(recent_mean) * 0.2:
            return "oscillating"
        else:
            return "plateau"

    def _find_latest_ltc_stats(self) -> Optional[str]:
        """Find the most recent ltc_stats.json in checkpoints."""
        if not os.path.exists(self.checkpoint_dir):
            return None

        latest = None
        latest_mtime = 0

        for entry in os.listdir(self.checkpoint_dir):
            stats_path = os.path.join(self.checkpoint_dir, entry, "ltc_stats.json")
            if os.path.exists(stats_path):
                mtime = os.path.getmtime(stats_path)
                if mtime > latest_mtime:
                    latest = stats_path
                    latest_mtime = mtime

        return latest

    def print_summary(self, report: AnalysisReport):
        """Print a human-readable summary of the analysis."""
        print("\n" + "=" * 60)
        print("  NEURAL SCHEMA UPDATE — Analysis Report")
        print("=" * 60)
        print(f"  Checkpoint: {report.checkpoint_name}")
        print(f"  Steps:      {report.total_steps:,}")
        print(f"  Perplexity: {report.perplexity:.2f}")
        print(f"  Tok/sec:    {report.tokens_per_sec:.0f}")

        print(f"\n  Loss Trend: {report.loss_trend}")
        if report.loss_plateau_epochs > 0:
            print(f"  ⚠ Plateau detected ({report.loss_plateau_epochs} intervals without improvement)")
        if report.loss_diverging:
            print(f"  🚨 Loss is DIVERGING!")

        if report.collapsed_tau_layers:
            print(f"  ⚠ Collapsed tau in layers: {report.collapsed_tau_layers}")
        if report.unstable_tau_layers:
            print(f"  ⚠ Unstable tau in layers: {report.unstable_tau_layers}")

        if report.severity_scores:
            print(f"\n  Severity Scores:")
            for key, val in sorted(report.severity_scores.items(), key=lambda x: -x[1]):
                if val > 0:
                    bar = "█" * int(val * 20) + "░" * (20 - int(val * 20))
                    print(f"    {key:25s} [{bar}] {val:.2f}")

        print("=" * 60)
