"""
Checkpoint Versioning — Tracks the lineage of model checkpoints.

Maintains a history of all checkpoints with metadata about:
  - Which proposals were applied
  - Performance metrics at checkpoint time
  - Parent checkpoint (what it was derived from)
  - Diff from parent (what changed)

This enables rollback and audit trails for self-improvement decisions.
"""

import os
import json
from datetime import datetime
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict, field


@dataclass
class CheckpointRecord:
    """Metadata for a single checkpoint in the lineage."""
    name: str = ""
    timestamp: str = ""
    parent: str = ""                           # Name of parent checkpoint
    step: int = 0
    val_loss: float = 0.0
    perplexity: float = 0.0
    applied_proposals: List[str] = field(default_factory=list)  # Proposal IDs
    rejected_proposals: List[str] = field(default_factory=list)
    changes_summary: str = ""                  # Human-readable summary
    tags: List[str] = field(default_factory=list)  # e.g., ["best", "pre-nsu", "post-nsu"]

    def to_dict(self) -> dict:
        return asdict(self)


class VersionManager:
    """
    Manages checkpoint lineage and version history.
    """

    def __init__(self, checkpoint_dir: str = "checkpoints"):
        self.checkpoint_dir = checkpoint_dir
        self.lineage_file = os.path.join(checkpoint_dir, "lineage.json")
        self.records: List[CheckpointRecord] = []
        self._load_lineage()

    def _load_lineage(self):
        """Load existing lineage from disk."""
        if os.path.exists(self.lineage_file):
            with open(self.lineage_file) as f:
                data = json.load(f)
            self.records = [CheckpointRecord(**r) for r in data.get("checkpoints", [])]

    def _save_lineage(self):
        """Save lineage to disk."""
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        data = {
            "updated_at": datetime.now().isoformat(),
            "total_checkpoints": len(self.records),
            "checkpoints": [r.to_dict() for r in self.records],
        }
        with open(self.lineage_file, "w") as f:
            json.dump(data, f, indent=2)

    def record_checkpoint(
        self,
        name: str,
        step: int = 0,
        val_loss: float = 0.0,
        parent: str = "",
        applied_proposals: List[str] = None,
        rejected_proposals: List[str] = None,
        changes_summary: str = "",
        tags: List[str] = None,
    ) -> CheckpointRecord:
        """
        Record a new checkpoint in the lineage.
        
        Args:
            name: checkpoint name (directory name)
            step: training step
            val_loss: validation loss
            parent: parent checkpoint name
            applied_proposals: list of applied proposal IDs
            rejected_proposals: list of rejected proposal IDs
            changes_summary: what changed
            tags: labels for the checkpoint
        """
        import math

        record = CheckpointRecord(
            name=name,
            timestamp=datetime.now().isoformat(),
            parent=parent or (self.records[-1].name if self.records else ""),
            step=step,
            val_loss=val_loss,
            perplexity=math.exp(min(val_loss, 20)) if val_loss > 0 else 0.0,
            applied_proposals=applied_proposals or [],
            rejected_proposals=rejected_proposals or [],
            changes_summary=changes_summary,
            tags=tags or [],
        )

        self.records.append(record)
        self._save_lineage()
        return record

    def get_latest(self) -> Optional[CheckpointRecord]:
        """Get the most recent checkpoint."""
        return self.records[-1] if self.records else None

    def get_by_name(self, name: str) -> Optional[CheckpointRecord]:
        """Find a checkpoint by name."""
        for r in self.records:
            if r.name == name:
                return r
        return None

    def get_by_tag(self, tag: str) -> List[CheckpointRecord]:
        """Find checkpoints with a specific tag."""
        return [r for r in self.records if tag in r.tags]

    def get_lineage(self, name: str) -> List[CheckpointRecord]:
        """Get the full lineage chain from a checkpoint back to the root."""
        chain = []
        current = self.get_by_name(name)
        while current:
            chain.append(current)
            current = self.get_by_name(current.parent) if current.parent else None
        return list(reversed(chain))

    def print_history(self, last_n: int = 10):
        """Print recent checkpoint history."""
        print("\n  Checkpoint History (most recent first):")
        print("  " + "-" * 56)

        for record in reversed(self.records[-last_n:]):
            tags_str = f" [{', '.join(record.tags)}]" if record.tags else ""
            applied = len(record.applied_proposals)
            rejected = len(record.rejected_proposals)
            nsu_info = f" | NSU: {applied}✓ {rejected}✗" if (applied + rejected) > 0 else ""

            print(f"  {record.name:20s} step={record.step:>6,} "
                  f"loss={record.val_loss:.4f}{nsu_info}{tags_str}")

            if record.changes_summary:
                print(f"    └─ {record.changes_summary}")

        print("  " + "-" * 56)
