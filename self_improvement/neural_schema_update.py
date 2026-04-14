"""
Neural Schema Update — Interactive CLI Review Interface.

The user-facing interface for reviewing and approving/rejecting
self-improvement proposals. This is the core interaction loop where
the human stays in control of model evolution.

Usage:
  python main.py nsu              # Analyze + generate + review proposals
  python main.py nsu --analyze    # Just run analysis
  python main.py nsu --pending    # Review only pending proposals
  python main.py nsu --history    # Show checkpoint lineage
"""

import os
import sys
import json
from typing import List, Optional

from .analyzer import Analyzer, AnalysisReport
from .proposer import Proposer, Proposal
from .applicator import Applicator
from .versioning import VersionManager


# ── Terminal Colors ─────────────────────────────────────────────────────────

class Colors:
    HEADER = "\033[95m"
    BLUE = "\033[94m"
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RESET = "\033[0m"


def c(text, color):
    return f"{color}{text}{Colors.RESET}"


# ── Risk Level Formatting ──────────────────────────────────────────────────

RISK_COLORS = {
    "low": Colors.GREEN,
    "medium": Colors.YELLOW,
    "high": Colors.RED,
}

TIER_LABELS = {
    1: "HYPERPARAMETER",
    2: "DATA/TRAINING",
    3: "ARCHITECTURE",
}

TIER_ICONS = {
    1: "⚙",
    2: "📊",
    3: "🧠",
}


# ── Main NSU Interface ─────────────────────────────────────────────────────

class NeuralSchemaUpdate:
    """
    Interactive CLI for reviewing and applying self-improvement proposals.
    """

    def __init__(
        self,
        log_dir: str = "logs",
        checkpoint_dir: str = "checkpoints",
        proposals_dir: str = "self_improvement/proposals",
    ):
        self.analyzer = Analyzer(log_dir=log_dir, checkpoint_dir=checkpoint_dir)
        self.proposer = Proposer(proposals_dir=proposals_dir)
        self.applicator = Applicator(checkpoint_dir=checkpoint_dir)
        self.version_manager = VersionManager(checkpoint_dir=checkpoint_dir)

    def run_full_cycle(self, model=None, config=None):
        """
        Run the complete NSU cycle:
        1. Analyze current model performance
        2. Generate improvement proposals
        3. Present to user for review
        4. Apply approved changes
        """
        self._print_header()

        # Step 1: Analyze
        print(c("\n  ◆ Phase 1: Analyzing model performance...\n", Colors.CYAN))
        report = self.analyzer.analyze()
        self.analyzer.print_summary(report)

        # Step 2: Generate proposals
        print(c("\n  ◆ Phase 2: Generating improvement proposals...\n", Colors.CYAN))
        proposals = self.proposer.generate_proposals(report)

        if not proposals:
            print(c("  ✓ No improvements needed at this time.", Colors.GREEN))
            print(c("    The model is performing well within expected parameters.", Colors.DIM))
            return

        # Save proposals
        proposals_path = self.proposer.save_proposals(proposals)
        print(f"  Generated {len(proposals)} proposal(s). Saved to {proposals_path}")

        # Step 3: Review
        print(c(f"\n  ◆ Phase 3: Review ({len(proposals)} proposals)\n", Colors.CYAN))
        approved, rejected = self._review_proposals(proposals)

        # Step 4: Apply
        if approved:
            print(c(f"\n  ◆ Phase 4: Applying {len(approved)} approved change(s)...\n", Colors.CYAN))

            # Create safety checkpoint
            if model:
                pre_name = self.applicator.create_pre_modification_checkpoint(model, config)
                print(f"  Safety checkpoint saved: {pre_name}")

            results = self.applicator.apply_proposals(approved, model=model, config=config)

            # Print results
            for prop_id, result in results.items():
                if result.get("success"):
                    print(c(f"  ✓ {result['message']}", Colors.GREEN))
                else:
                    print(c(f"  ✗ Failed: {result.get('error', 'Unknown error')}", Colors.RED))

            # Update proposal statuses on disk
            self._update_proposal_statuses(proposals, proposals_path)
        else:
            print(c("\n  No proposals approved. No changes made.", Colors.DIM))

        self._print_footer(approved, rejected)

    def review_pending(self):
        """Review only pending proposals (from previous runs)."""
        self._print_header()
        pending = self.proposer.load_pending_proposals()

        if not pending:
            print(c("  No pending proposals found.", Colors.DIM))
            return

        print(f"  Found {len(pending)} pending proposal(s).\n")
        approved, rejected = self._review_proposals(pending)
        self._print_footer(approved, rejected)

    def show_history(self, last_n: int = 10):
        """Show checkpoint version history."""
        self._print_header()
        self.version_manager.print_history(last_n)

    def analyze_only(self):
        """Run analysis without generating proposals."""
        self._print_header()
        report = self.analyzer.analyze()
        self.analyzer.print_summary(report)

        # Save report
        report_path = os.path.join("logs", "analysis_report.json")
        report.save(report_path)
        print(f"\n  Report saved to {report_path}")

    # ── Interactive Review Loop ─────────────────────────────────────────

    def _review_proposals(self, proposals: List[Proposal]):
        """
        Present proposals one by one and collect user decisions.
        
        Returns:
            (approved_list, rejected_list)
        """
        approved = []
        rejected = []
        total = len(proposals)

        for i, proposal in enumerate(proposals):
            self._print_proposal(proposal, i + 1, total)

            while True:
                choice = input(c(
                    "  [A]pprove  [R]eject  [D]etails  [S]kip  [Q]uit  > ",
                    Colors.BOLD
                )).strip().lower()

                if choice in ("a", "approve"):
                    proposal.status = "approved"
                    approved.append(proposal)
                    print(c("  ✓ Approved\n", Colors.GREEN))
                    break

                elif choice in ("r", "reject"):
                    proposal.status = "rejected"
                    rejected.append(proposal)
                    print(c("  ✗ Rejected\n", Colors.RED))
                    break

                elif choice in ("d", "details"):
                    self._print_details(proposal)
                    continue

                elif choice in ("s", "skip"):
                    print(c("  ⏭ Skipped (remains pending)\n", Colors.DIM))
                    break

                elif choice in ("q", "quit"):
                    print(c("\n  Exiting review. Remaining proposals stay pending.", Colors.DIM))
                    return approved, rejected

                else:
                    print(c("  Invalid choice. Use A/R/D/S/Q.", Colors.YELLOW))

        return approved, rejected

    # ── Display Functions ───────────────────────────────────────────────

    def _print_header(self):
        print()
        print(c("  ╔══════════════════════════════════════════════════╗", Colors.CYAN))
        print(c("  ║         NEURAL SCHEMA UPDATE                    ║", Colors.CYAN))
        print(c("  ║         Self-Improvement Review System          ║", Colors.CYAN))
        print(c("  ╚══════════════════════════════════════════════════╝", Colors.CYAN))

    def _print_footer(self, approved: List, rejected: List):
        print(c("\n  ─────────────────────────────────────────────────", Colors.DIM))
        print(f"  Summary: {c(str(len(approved)), Colors.GREEN)} approved, "
              f"{c(str(len(rejected)), Colors.RED)} rejected")
        print(c("  ─────────────────────────────────────────────────\n", Colors.DIM))

    def _print_proposal(self, proposal: Proposal, idx: int, total: int):
        """Print a single proposal card."""
        tier = proposal.tier
        risk_color = RISK_COLORS.get(proposal.risk_level, Colors.RESET)
        icon = TIER_ICONS.get(tier, "•")
        label = TIER_LABELS.get(tier, "UNKNOWN")

        print(c(f"  ┌──────────────────────────────────────────────────", Colors.DIM))
        print(f"  │ {c(f'[{idx}/{total}]', Colors.BOLD)} "
              f"{icon} {c(f'TIER {tier}', Colors.BOLD)} — {label}")
        print(f"  │")
        print(f"  │  {c(proposal.title, Colors.BOLD)}")
        print(f"  │  {proposal.description}")
        print(f"  │")
        print(f"  │  Risk: {c(proposal.risk_level.upper(), risk_color)}"
              f"  │  Impact: {proposal.estimated_impact}")
        print(c(f"  └──────────────────────────────────────────────────", Colors.DIM))

    def _print_details(self, proposal: Proposal):
        """Print detailed information about a proposal."""
        print(c("\n  ── Detailed Analysis ──", Colors.CYAN))
        print(f"\n  Reasoning:")

        # Word-wrap reasoning
        words = proposal.reasoning.split()
        line = "    "
        for word in words:
            if len(line) + len(word) > 70:
                print(line)
                line = "    " + word + " "
            else:
                line += word + " "
        if line.strip():
            print(line)

        print(f"\n  Current: {json.dumps(proposal.current_value, indent=2)}")
        print(f"  Proposed: {json.dumps(proposal.proposed_value, indent=2)}")
        print(f"\n  Rollback: {proposal.rollback_plan}")
        print(c("  ── End Details ──\n", Colors.CYAN))

    def _update_proposal_statuses(self, proposals: List[Proposal], filepath: str):
        """Update proposal statuses in the saved file."""
        try:
            with open(filepath, "r") as f:
                data = json.load(f)

            status_map = {p.id: p.status for p in proposals}
            for p_data in data.get("proposals", []):
                if p_data["id"] in status_map:
                    p_data["status"] = status_map[p_data["id"]]

            with open(filepath, "w") as f:
                json.dump(data, f, indent=2)
        except Exception:
            pass  # Non-critical
