"""Training callbacks for early stopping and checkpointing."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class EarlyStoppingCallback:
    """Stop training when monitored metric stops improving."""

    monitor: str = "val_sam"
    patience: int = 15
    mode: str = "min"
    best_score: float | None = None
    wait_count: int = 0

    def step(self, score: float) -> bool:
        """Return True if training should stop."""
        if self.best_score is None:
            self.best_score = score
            return False
        improved = score < self.best_score if self.mode == "min" else score > self.best_score
        if improved:
            self.best_score = score
            self.wait_count = 0
            return False
        self.wait_count += 1
        return self.wait_count >= self.patience


@dataclass
class CheckpointCallback:
    """Save top-k checkpoints monitored on val_sam."""

    dir: str = "models/checkpoints"
    save_top_k: int = 3
    monitor: str = "val_sam"
    checkpoints: list[str] = field(default_factory=list)
