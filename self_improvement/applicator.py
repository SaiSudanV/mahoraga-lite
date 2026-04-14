"""
Change Applicator — Applies approved proposals to the model.

Handles applying changes from all three tiers:
  Tier 1: Modify training config (LR, batch size, grad clip, etc.)
  Tier 2: Modify data config (ratios, add datasets, switch to fine-tuning)
  Tier 3: Modify model architecture (tau reset, integration steps, layer changes)

Always creates a pre-modification checkpoint for rollback.
"""

import os
import json
import torch
import shutil
from typing import List, Optional
from datetime import datetime

from .proposer import Proposal
from .versioning import VersionManager


class Applicator:
    """
    Applies approved proposals to the model and training configuration.
    """

    def __init__(
        self,
        checkpoint_dir: str = "checkpoints",
        config_path: str = "config_active.json",
    ):
        self.checkpoint_dir = checkpoint_dir
        self.config_path = config_path
        self.version_manager = VersionManager(checkpoint_dir)

    def apply_proposals(
        self,
        proposals: List[Proposal],
        model=None,
        config=None,
    ) -> dict:
        """
        Apply a list of approved proposals.
        
        Args:
            proposals: list of approved Proposal objects
            model: LiquidFormer model instance (needed for Tier 3)
            config: LiquidFormerConfig instance
            
        Returns:
            dict with results of each application
        """
        results = {}
        applied_ids = []
        changes = []

        for proposal in proposals:
            if proposal.status != "approved":
                continue

            try:
                if proposal.tier == 1:
                    result = self._apply_tier1(proposal, config)
                elif proposal.tier == 2:
                    result = self._apply_tier2(proposal, config)
                elif proposal.tier == 3:
                    result = self._apply_tier3(proposal, model, config)
                else:
                    result = {"success": False, "error": f"Unknown tier: {proposal.tier}"}

                results[proposal.id] = result
                if result.get("success"):
                    applied_ids.append(proposal.id)
                    changes.append(proposal.title)

            except Exception as e:
                results[proposal.id] = {"success": False, "error": str(e)}

        # Record in version history
        if applied_ids:
            self.version_manager.record_checkpoint(
                name=f"nsu_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                applied_proposals=applied_ids,
                changes_summary="; ".join(changes),
                tags=["post-nsu"],
            )

        # Save updated config
        if config:
            self._save_config(config)

        return results

    def _apply_tier1(self, proposal: Proposal, config) -> dict:
        """Apply hyperparameter changes."""
        proposed = proposal.proposed_value

        if config is None:
            return {"success": False, "error": "No config provided"}

        applied_changes = []

        if "learning_rate" in proposed:
            config.training.learning_rate = proposed["learning_rate"]
            applied_changes.append(f"learning_rate={proposed['learning_rate']:.2e}")

        if "grad_clip" in proposed:
            config.training.grad_clip = proposed["grad_clip"]
            applied_changes.append(f"grad_clip={proposed['grad_clip']}")

        if "batch_size" in proposed:
            config.training.batch_size = proposed["batch_size"]
            applied_changes.append(f"batch_size={proposed['batch_size']}")

        if "warmup_steps" in proposed:
            config.training.warmup_steps = proposed["warmup_steps"]
            applied_changes.append(f"warmup_steps={proposed['warmup_steps']}")

        return {
            "success": True,
            "changes": applied_changes,
            "message": f"Applied: {', '.join(applied_changes)}",
        }

    def _apply_tier2(self, proposal: Proposal, config) -> dict:
        """Apply data/training strategy changes."""
        proposed = proposal.proposed_value

        if config is None:
            return {"success": False, "error": "No config provided"}

        applied_changes = []

        if "conversation_ratio" in proposed:
            config.data.conversation_ratio = proposed["conversation_ratio"]
            config.data.code_ratio = proposed.get("code_ratio", 1 - proposed["conversation_ratio"])
            applied_changes.append(
                f"data_ratio: conv={config.data.conversation_ratio}, code={config.data.code_ratio}"
            )

        if "max_steps" in proposed:
            config.training.max_steps = proposed["max_steps"]
            applied_changes.append(f"max_steps={proposed['max_steps']}")

        if "training_phase" in proposed:
            applied_changes.append(f"phase={proposed['training_phase']}")
            if "learning_rate" in proposed:
                config.training.learning_rate = proposed["learning_rate"]
                applied_changes.append(f"lr={proposed['learning_rate']:.2e}")

        return {
            "success": True,
            "changes": applied_changes,
            "message": f"Applied: {', '.join(applied_changes)}",
        }

    def _apply_tier3(self, proposal: Proposal, model, config) -> dict:
        """Apply architecture changes. Requires model instance."""
        proposed = proposal.proposed_value

        if model is None:
            return {"success": False, "error": "No model provided (required for Tier 3)"}

        applied_changes = []
        action = proposed.get("action", "")

        if action == "reinitialize_tau":
            # Reset tau parameters in specified layers
            layers = proposed.get("collapsed_layers", [])
            new_mean = proposed.get("new_tau_mean", 1.0)
            new_std = proposed.get("new_tau_std", 0.5)

            for layer_idx in layers:
                if layer_idx < len(model.blocks):
                    ltc = model.blocks[layer_idx].ltc_cell
                    with torch.no_grad():
                        ltc.tau_bias.normal_(mean=new_mean, std=new_std)
                        ltc.tau_bias.clamp_(min=0.1)
                    applied_changes.append(f"layer_{layer_idx}_tau_reset")

        elif action == "increase_ltc_steps":
            # Modify LTC integration steps in specified layers
            layers = proposed.get("affected_layers", [])
            new_steps = proposed.get("ltc_steps", 5)

            for layer_idx in layers:
                if layer_idx < len(model.blocks):
                    model.blocks[layer_idx].ltc_cell.num_steps = new_steps
                    applied_changes.append(f"layer_{layer_idx}_steps={new_steps}")

        elif "ltc_steps" in proposed and "affected_layers" in proposed:
            # Generic LTC steps change
            layers = proposed["affected_layers"]
            new_steps = proposed["ltc_steps"]
            for layer_idx in layers:
                if layer_idx < len(model.blocks):
                    model.blocks[layer_idx].ltc_cell.num_steps = new_steps
                    applied_changes.append(f"layer_{layer_idx}_steps={new_steps}")

        if not applied_changes:
            return {
                "success": False,
                "error": f"Unknown action: {action}. Manual intervention may be needed.",
            }

        return {
            "success": True,
            "changes": applied_changes,
            "message": f"Applied: {', '.join(applied_changes)}",
        }

    def _save_config(self, config):
        """Save the updated config."""
        try:
            config.save(self.config_path)
        except Exception:
            pass  # Non-critical

    def create_pre_modification_checkpoint(self, model, config, name: str = None):
        """Save a checkpoint before applying changes (for rollback)."""
        if name is None:
            name = f"pre_nsu_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        save_dir = os.path.join(self.checkpoint_dir, name)
        model.save_pretrained(save_dir, config=config.model)

        self.version_manager.record_checkpoint(
            name=name,
            tags=["pre-nsu", "rollback-point"],
            changes_summary="Pre-NSU safety checkpoint",
        )

        return name
