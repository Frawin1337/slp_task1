"""Evaluation metrics and confusion matrix generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)


class Evaluator:
    """Computes and saves evaluation metrics."""

    def __init__(self, num_classes: int, class_names: Optional[List[str]] = None):
        """
        Args:
            num_classes: Number of classes
            class_names: Optional class names for display
        """
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class_{i}" for i in range(num_classes)]

    def compute_metrics(
        self, y_true: np.ndarray, y_pred: np.ndarray, y_proba: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """Compute all evaluation metrics."""
        metrics = {}

        # Accuracy
        metrics["accuracy"] = float(accuracy_score(y_true, y_pred))

        # F1 scores
        metrics["f1_macro"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        metrics["f1_micro"] = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
        metrics["f1_weighted"] = float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        )

        # Per-class F1
        f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
        for i, f1 in enumerate(f1_per_class):
            metrics[f"f1_class_{i}"] = float(f1)

        # Precision
        metrics["precision_macro"] = float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        )
        metrics["precision_micro"] = float(
            precision_score(y_true, y_pred, average="micro", zero_division=0)
        )
        metrics["precision_weighted"] = float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        )

        # Recall
        metrics["recall_macro"] = float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        )
        metrics["recall_micro"] = float(
            recall_score(y_true, y_pred, average="micro", zero_division=0)
        )
        metrics["recall_weighted"] = float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        )

        return metrics

    def compute_confusion_matrix(
        self, y_true: np.ndarray, y_pred: np.ndarray, normalize: bool = False
    ) -> np.ndarray:
        """Compute confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            normalize: If True, normalize by row (probabilities). If False, return absolute counts.
        
        Returns:
            Confusion matrix (absolute counts by default)
        """
        cm = confusion_matrix(y_true, y_pred, labels=list(range(self.num_classes)))
        if normalize:
            cm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)
        return cm

    def plot_confusion_matrix(
        self,
        cm: np.ndarray,
        save_path: Optional[Path] = None,
        title: str = "Confusion Matrix",
    ) -> None:
        """Plot and save confusion matrix."""
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm,
            annot=True,
            fmt=".2f" if cm.max() <= 1.0 else "d",
            cmap="Blues",
            xticklabels=self.class_names,
            yticklabels=self.class_names,
        )
        plt.title(title)
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            plt.close()
        else:
            plt.show()

    def save_confusion_matrix_csv(
        self, cm: np.ndarray, save_path: Path, normalize: bool = False
    ) -> None:
        """Save confusion matrix as CSV.
        
        Args:
            cm: Confusion matrix (should be absolute counts)
            save_path: Path to save CSV
            normalize: If True, normalize before saving. If False, save absolute counts.
        """
        # Normalize if requested
        if normalize:
            cm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)
        
        df = pd.DataFrame(
            cm,
            index=[f"True_{name}" for name in self.class_names],
            columns=[f"Pred_{name}" for name in self.class_names],
        )
        df.to_csv(save_path)

    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        save_dir: Optional[Path] = None,
        split_name: str = "val",
    ) -> Dict[str, float]:
        """Run full evaluation and return metrics (no file saving for rapid prototyping)."""
        # Compute metrics
        metrics = self.compute_metrics(y_true, y_pred, y_proba)
        # No file saving - just return metrics
        return metrics

