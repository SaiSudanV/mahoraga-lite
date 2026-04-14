"""
Proposal Generator — Generates self-improvement proposals across 3 tiers.

Tier 1 (LOW risk):    Hyperparameter adjustments (LR, batch size, warmup)
Tier 2 (MEDIUM risk): Data/fine-tuning suggestions (domain rebalancing, curriculum)
Tier 3 (HIGH risk):   Architecture modifications (tau tuning, layer pruning/adding)

Each proposal is a structured JSON with reasoning, current/proposed values,
risk assessment, estimated impact, and rollback plan.
"""

import os
import json
import uuid
from datetime import datetime
from typing import List, Optional, Dict
from dataclasses import dataclass, asdict, field

from .analyzer import AnalysisReport


@dataclass
class Proposal:
    """A single self-improvement proposal."""
    id: str = ""
    tier: int = 1                      # 1, 2, or 3
    type: str = ""                     # "hyperparameter", "data", "architecture"
    title: str = ""                    # Short title
    description: str = ""              # Human-readable description
    reasoning: str = ""                # Why this change is proposed
    current_value: Dict = field(default_factory=dict)
    proposed_value: Dict = field(default_factory=dict)
    risk_level: str = "low"            # "low", "medium", "high"
    estimated_impact: str = ""         # Expected effect
    rollback_plan: str = ""            # How to undo if it goes wrong
    status: str = "pending"            # "pending", "approved", "rejected"
    timestamp: str = ""
    analysis_context: Dict = field(default_factory=dict)  # Relevant metrics

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Proposal":
        return cls(**data)


class Proposer:
    """
    Generates improvement proposals based on analysis reports.
    
    Routes to tier-specific generators based on severity scores.
    """

    def __init__(self, proposals_dir: str = "self_improvement/proposals"):
        self.proposals_dir = proposals_dir
        os.makedirs(proposals_dir, exist_ok=True)

    def generate_proposals(self, report: AnalysisReport) -> List[Proposal]:
        """
        Generate all applicable proposals from an analysis report.
        
        Returns:
            List of Proposal objects, sorted by tier (lowest first)
        """
        proposals = []

        # Tier 1: Hyperparameter proposals
        proposals.extend(self._tier1_hyperparameters(report))

        # Tier 2: Data/training proposals
        proposals.extend(self._tier2_data_training(report))

        # Tier 3: Architecture proposals
        proposals.extend(self._tier3_architecture(report))

        # Assign IDs and timestamps
        for p in proposals:
            if not p.id:
                p.id = f"nsu-{uuid.uuid4().hex[:8]}"
            if not p.timestamp:
                p.timestamp = datetime.now().isoformat()

        return sorted(proposals, key=lambda p: p.tier)

    def save_proposals(self, proposals: List[Proposal]) -> str:
        """Save proposals to a JSON file. Returns the file path."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"proposals_{timestamp}.json"
        filepath = os.path.join(self.proposals_dir, filename)

        data = {
            "generated_at": datetime.now().isoformat(),
            "count": len(proposals),
            "proposals": [p.to_dict() for p in proposals],
        }

        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)

        return filepath

    def load_pending_proposals(self) -> List[Proposal]:
        """Load all pending proposals from the proposals directory."""
        pending = []

        if not os.path.exists(self.proposals_dir):
            return pending

        for filename in sorted(os.listdir(self.proposals_dir)):
            if not filename.endswith(".json"):
                continue
            filepath = os.path.join(self.proposals_dir, filename)
            with open(filepath) as f:
                data = json.load(f)

            for p_data in data.get("proposals", []):
                p = Proposal.from_dict(p_data)
                if p.status == "pending":
                    pending.append(p)

        return pending

    # ── Tier 1: Hyperparameter Proposals ────────────────────────────────

    def _tier1_hyperparameters(self, report: AnalysisReport) -> List[Proposal]:
        """Generate hyperparameter adjustment proposals."""
        proposals = []

        # 1a. Learning rate adjustment for plateau
        plateau_severity = report.severity_scores.get("loss_plateau", 0)
        if plateau_severity > 0.3:
            current_lr = report.current_lr
            proposed_lr = current_lr * 0.5

            proposals.append(Proposal(
                tier=1,
                type="hyperparameter",
                title="Reduce Learning Rate",
                description=f"Reduce learning rate from {current_lr:.2e} to {proposed_lr:.2e}",
                reasoning=(
                    f"Loss has plateaued for {report.loss_plateau_epochs} intervals. "
                    f"Loss trend: {report.loss_trend}. "
                    f"Current perplexity: {report.perplexity:.2f}. "
                    f"A reduced learning rate may help the model converge to a better minimum."
                ),
                current_value={"learning_rate": current_lr},
                proposed_value={"learning_rate": proposed_lr},
                risk_level="low",
                estimated_impact="Should break plateau; expect 5-15% loss reduction over next epoch",
                rollback_plan="Restore previous learning rate from checkpoint",
                analysis_context={
                    "plateau_severity": plateau_severity,
                    "loss_trend": report.loss_trend,
                },
            ))

        # 1b. Emergency LR reduction for divergence
        if report.loss_diverging:
            current_lr = report.current_lr
            proposed_lr = current_lr * 0.1

            proposals.append(Proposal(
                tier=1,
                type="hyperparameter",
                title="🚨 Emergency LR Reduction",
                description=f"Drastically reduce LR from {current_lr:.2e} to {proposed_lr:.2e}",
                reasoning=(
                    "Loss is DIVERGING (increasing over last 5 checkpoints). "
                    "This typically means the learning rate is too high, causing the model "
                    "to overshoot optimal weight values. Immediate reduction recommended."
                ),
                current_value={"learning_rate": current_lr},
                proposed_value={"learning_rate": proposed_lr},
                risk_level="low",
                estimated_impact="Should stabilize training immediately",
                rollback_plan="Restore checkpoint before divergence started",
                analysis_context={"loss_diverging": True},
            ))

        # 1c. Gradient clipping adjustment
        grad_explosion = report.severity_scores.get("gradient_explosion", 0)
        if grad_explosion > 0.5:
            proposals.append(Proposal(
                tier=1,
                type="hyperparameter",
                title="Tighten Gradient Clipping",
                description="Reduce gradient clipping threshold from 1.0 to 0.5",
                reasoning=(
                    f"Gradient norms are excessive: "
                    f"max={report.grad_norms_per_layer.get('global_max', 'N/A')}. "
                    f"Tighter clipping will improve training stability."
                ),
                current_value={"grad_clip": 1.0},
                proposed_value={"grad_clip": 0.5},
                risk_level="low",
                estimated_impact="More stable training, potentially slower convergence",
                rollback_plan="Restore grad_clip to 1.0",
            ))

        return proposals

    # ── Tier 2: Data/Training Proposals ─────────────────────────────────

    def _tier2_data_training(self, report: AnalysisReport) -> List[Proposal]:
        """Generate data and training strategy proposals."""
        proposals = []

        # 2a. Suggest continued training if loss is still decreasing
        if report.loss_trend == "decreasing" and report.total_steps > 1000:
            proposals.append(Proposal(
                tier=2,
                type="data",
                title="Extend Training Duration",
                description="Continue training for 2x more steps",
                reasoning=(
                    f"Loss is still actively decreasing after {report.total_steps:,} steps. "
                    f"Current perplexity: {report.perplexity:.2f}. "
                    f"The model has not yet converged and would benefit from continued training."
                ),
                current_value={"max_steps": report.total_steps},
                proposed_value={"max_steps": report.total_steps * 2},
                risk_level="medium",
                estimated_impact="Further loss reduction; better conversation and code quality",
                rollback_plan="Can stop training at any point; checkpoints are saved",
            ))

        # 2b. Domain rebalancing
        if report.perplexity > 50 and report.total_steps > 5000:
            proposals.append(Proposal(
                tier=2,
                type="data",
                title="Increase Data Diversity",
                description="Add more conversation data to training mix",
                reasoning=(
                    f"Perplexity remains high ({report.perplexity:.2f}) after "
                    f"{report.total_steps:,} steps. The model may benefit from "
                    f"more diverse training data to improve generalization."
                ),
                current_value={"conversation_ratio": 0.6, "code_ratio": 0.4},
                proposed_value={"conversation_ratio": 0.7, "code_ratio": 0.3},
                risk_level="medium",
                estimated_impact="Better conversation quality; slight code performance trade-off",
                rollback_plan="Retrain with original data ratio from last checkpoint",
            ))

        # 2c. Suggest fine-tuning phase
        if report.loss_trend == "plateau" and report.perplexity < 30:
            proposals.append(Proposal(
                tier=2,
                type="data",
                title="Begin Instruction Fine-tuning",
                description="Switch from pre-training to instruction fine-tuning phase",
                reasoning=(
                    f"Pre-training loss has plateaued at perplexity {report.perplexity:.2f}, "
                    f"suggesting the model has learned the base distribution well. "
                    f"Fine-tuning on instruction-following data will improve conversational ability."
                ),
                current_value={"training_phase": "pretraining"},
                proposed_value={"training_phase": "finetuning", "learning_rate": report.current_lr * 0.1},
                risk_level="medium",
                estimated_impact="Significantly improved conversation quality and instruction following",
                rollback_plan="Resume pre-training from current checkpoint",
            ))

        return proposals

    # ── Tier 3: Architecture Proposals ──────────────────────────────────

    def _tier3_architecture(self, report: AnalysisReport) -> List[Proposal]:
        """Generate architecture modification proposals."""
        proposals = []

        # 3a. Adjust LTC tau for collapsed layers
        if report.collapsed_tau_layers:
            proposals.append(Proposal(
                tier=3,
                type="architecture",
                title="Reset Collapsed LTC Tau Parameters",
                description=f"Reinitialize tau in layers {report.collapsed_tau_layers}",
                reasoning=(
                    f"Layers {report.collapsed_tau_layers} have collapsed tau distributions "
                    f"(std < 0.01). This means these LTC cells are not adapting their time "
                    f"constants to input, effectively behaving as static FFN layers. "
                    f"Reinitializing tau will restore adaptive dynamics."
                ),
                current_value={
                    "collapsed_layers": report.collapsed_tau_layers,
                    "action": "none",
                },
                proposed_value={
                    "collapsed_layers": report.collapsed_tau_layers,
                    "action": "reinitialize_tau",
                    "new_tau_mean": 1.0,
                    "new_tau_std": 0.5,
                },
                risk_level="high",
                estimated_impact="Restored adaptive computation; may temporarily increase loss",
                rollback_plan="Restore tau parameters from pre-modification checkpoint",
            ))

        # 3b. Increase LTC integration steps for unstable layers
        if report.unstable_tau_layers:
            proposals.append(Proposal(
                tier=3,
                type="architecture",
                title="Increase LTC Integration Steps",
                description=f"Increase ODE steps from 3 to 5 in layers {report.unstable_tau_layers}",
                reasoning=(
                    f"Layers {report.unstable_tau_layers} show unstable tau dynamics "
                    f"(extreme min/max values). More integration steps will provide "
                    f"finer-grained ODE resolution and smoother dynamics."
                ),
                current_value={
                    "ltc_steps": 3,
                    "affected_layers": report.unstable_tau_layers,
                },
                proposed_value={
                    "ltc_steps": 5,
                    "affected_layers": report.unstable_tau_layers,
                },
                risk_level="high",
                estimated_impact="Better temporal modeling; ~30% more compute per affected layer",
                rollback_plan="Restore ltc_steps to 3 from checkpoint",
            ))

        # 3c. Suggest adding layers if model is underfitting
        if (report.loss_trend == "plateau" and report.perplexity > 100
                and report.total_steps > 10000):
            proposals.append(Proposal(
                tier=3,
                type="architecture",
                title="Add Model Layers",
                description="Add 2 additional LiquidFormer blocks for more capacity",
                reasoning=(
                    f"After {report.total_steps:,} steps, perplexity is still high "
                    f"({report.perplexity:.2f}) and loss has plateaued. "
                    f"The model may be underfitting — not enough capacity to learn "
                    f"the data distribution. Adding layers increases representational power."
                ),
                current_value={"n_layers": "current"},
                proposed_value={"n_layers": "+2", "action": "add_layers"},
                risk_level="high",
                estimated_impact="Better modeling capacity; ~15% more parameters and compute",
                rollback_plan="Remove added layers and restore from checkpoint",
            ))

        # 3d. Prune underperforming layers
        if report.dead_layers:
            proposals.append(Proposal(
                tier=3,
                type="architecture",
                title="Prune Dead Layers",
                description=f"Remove layers {report.dead_layers} with near-zero gradients",
                reasoning=(
                    f"Layers {report.dead_layers} have near-zero gradient norms, "
                    f"meaning they contribute almost nothing to the model's learning. "
                    f"Removing them reduces compute without meaningful quality loss."
                ),
                current_value={"dead_layers": report.dead_layers, "action": "none"},
                proposed_value={"dead_layers": report.dead_layers, "action": "prune"},
                risk_level="high",
                estimated_impact="Reduced compute and memory; minimal quality impact",
                rollback_plan="Restore full architecture from checkpoint",
            ))

        return proposals
