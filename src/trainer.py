"""Training loop, checkpointing, and early stopping."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import SMOTE, ADASYN, RandomOverSampler


class Trainer:
    """Handles model training, validation, checkpointing, and early stopping."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: optim.Optimizer,
        criterion: nn.Module,
        device: str = "cuda",
        run_dir: Optional[Path] = None,
        early_stopping_patience: int = 10,
        early_stopping_min_delta: float = 0.0,
        save_every_n_epochs: int = 5,
        early_stopping_metric: str = "loss",  # "loss" or "f1_macro"
        evaluator: Optional[Any] = None,  # Evaluator for F1 computation
    ):
        """
        Args:
            model: PyTorch model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            optimizer: Optimizer
            criterion: Loss function
            device: Device to train on
            run_dir: Directory to save checkpoints and logs
            early_stopping_patience: Patience for early stopping
            early_stopping_min_delta: Minimum change to qualify as improvement
            save_every_n_epochs: Save checkpoint every N epochs
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.run_dir = Path(run_dir) if run_dir else None
        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_min_delta = early_stopping_min_delta
        self.save_every_n_epochs = save_every_n_epochs
        self.early_stopping_metric = early_stopping_metric
        self.evaluator = evaluator

        # Training history
        self.history = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
            "val_f1_macro": [],
        }

        # Early stopping state
        self.best_val_loss = float("inf")
        self.best_val_acc = 0.0
        self.best_val_f1_macro = 0.0
        self.patience_counter = 0
        self.best_model_state = None

        # Create model directory if needed
        if self.run_dir:
            (self.run_dir / "model").mkdir(parents=True, exist_ok=True)

    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc="Training")
        for batch in pbar:
            labels = batch["label"].to(self.device)

            # Forward pass - handle models that need separate features (e.g., DDKWavLMHead)
            self.optimizer.zero_grad()
            if "wavlm_features" in batch and "ddk_features" in batch:
                # Model needs separate WavLM and DDK features
                wavlm_features = batch["wavlm_features"].to(self.device)
                ddk_features = batch["ddk_features"].to(self.device)
                logits = self.model(wavlm_features, ddk_features)
            else:
                # Standard model with concatenated features
                features = batch["features"].to(self.device)
                logits = self.model(features)
            loss = self.criterion(logits, labels)

            # Backward pass
            loss.backward()
            self.optimizer.step()

            # Metrics
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            pbar.set_postfix({"loss": loss.item(), "acc": correct / total})

        avg_loss = total_loss / len(self.train_loader)
        accuracy = correct / total

        return {"loss": avg_loss, "accuracy": accuracy}

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []

        for batch in tqdm(self.val_loader, desc="Validation"):
            labels = batch["label"].to(self.device)

            # Forward pass - handle models that need separate features (e.g., DDKWavLMHead)
            if "wavlm_features" in batch and "ddk_features" in batch:
                # Model needs separate WavLM and DDK features
                wavlm_features = batch["wavlm_features"].to(self.device)
                ddk_features = batch["ddk_features"].to(self.device)
                logits = self.model(wavlm_features, ddk_features)
            else:
                # Standard model with concatenated features
                features = batch["features"].to(self.device)
                logits = self.model(features)
            loss = self.criterion(logits, labels)

            total_loss += loss.item()
            preds = torch.argmax(logits, dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        avg_loss = total_loss / len(self.val_loader)
        accuracy = correct / total
        
        result = {"loss": avg_loss, "accuracy": accuracy}
        
        # Compute F1 macro if evaluator is provided
        if self.evaluator is not None:
            f1_macro = self.evaluator.compute_metrics(
                y_true=np.array(all_labels),
                y_pred=np.array(all_preds),
            )["f1_macro"]
            result["f1_macro"] = f1_macro

        return result

    def save_checkpoint(self, epoch: int, is_best: bool = False) -> None:
        """Save model checkpoint (disabled for rapid prototyping - keep in memory only)."""
        # No file saving - just track best model state in memory
        if is_best:
            self.best_model_state = self.model.state_dict().copy()

    def save_training_log(self) -> None:
        """Save training history (disabled for rapid prototyping)."""
        # No file saving - history kept in memory only
        pass

    def train(self, num_epochs: int) -> Dict[str, List[float]]:
        """Train the model for multiple epochs."""
        print(f"Starting training for {num_epochs} epochs...")

        for epoch in range(1, num_epochs + 1):
            print(f"\nEpoch {epoch}/{num_epochs}")

            # Train
            train_metrics = self.train_epoch()
            self.history["train_loss"].append(train_metrics["loss"])
            self.history["train_acc"].append(train_metrics["accuracy"])

            # Validate
            val_metrics = self.validate()
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["val_acc"].append(val_metrics["accuracy"])
            if "f1_macro" in val_metrics:
                self.history["val_f1_macro"].append(val_metrics["f1_macro"])

            # Check for improvement
            is_best = False
            if self.early_stopping_metric == "f1_macro" and "f1_macro" in val_metrics:
                # Early stopping on F1 macro (higher is better)
                if val_metrics["f1_macro"] > (self.best_val_f1_macro + self.early_stopping_min_delta):
                    self.best_val_f1_macro = val_metrics["f1_macro"]
                    self.best_val_loss = val_metrics["loss"]
                    self.best_val_acc = val_metrics["accuracy"]
                    self.patience_counter = 0
                    is_best = True
                else:
                    self.patience_counter += 1
            else:
                # Early stopping on loss (lower is better)
                if val_metrics["loss"] < (self.best_val_loss - self.early_stopping_min_delta):
                    self.best_val_loss = val_metrics["loss"]
                    self.best_val_acc = val_metrics["accuracy"]
                    if "f1_macro" in val_metrics:
                        self.best_val_f1_macro = val_metrics["f1_macro"]
                    self.patience_counter = 0
                    is_best = True
                else:
                    self.patience_counter += 1

            # Print metrics
            print(
                f"Train Loss: {train_metrics['loss']:.4f}, Train Acc: {train_metrics['accuracy']:.4f}"
            )
            f1_str = f", Val F1: {val_metrics['f1_macro']:.4f}" if "f1_macro" in val_metrics else ""
            print(
                f"Val Loss: {val_metrics['loss']:.4f}, Val Acc: {val_metrics['accuracy']:.4f}{f1_str}"
            )

            # Save checkpoint
            if epoch % self.save_every_n_epochs == 0 or is_best:
                self.save_checkpoint(epoch, is_best=is_best)

            # Early stopping
            if self.patience_counter >= self.early_stopping_patience:
                print(f"Early stopping triggered after {epoch} epochs")
                break

        # Save final training log
        self.save_training_log()

        # Load best model
        if self.best_model_state:
            self.model.load_state_dict(self.best_model_state)

        return self.history


def create_optimizer(
    model: nn.Module,
    optimizer_name: str,
    learning_rate: float,
    weight_decay: float = 0.0,
    **kwargs,
) -> optim.Optimizer:
    """Create optimizer from config."""
    if optimizer_name.lower() == "adam":
        return optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay, **kwargs)
    elif optimizer_name.lower() == "adamw":
        return optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay, **kwargs)
    elif optimizer_name.lower() == "sgd":
        momentum = kwargs.get("momentum", 0.9)
        return optim.SGD(
            model.parameters(), lr=learning_rate, momentum=momentum, weight_decay=weight_decay, **kwargs
        )
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")


def create_criterion(
    loss_name: str,
    num_classes: int,
    class_weights: Optional[torch.Tensor] = None,
    **kwargs,
) -> nn.Module:
    """Create loss function from config."""
    if loss_name.lower() == "ce" or loss_name.lower() == "crossentropy":
        if class_weights is not None:
            return nn.CrossEntropyLoss(weight=class_weights, **kwargs)
        return nn.CrossEntropyLoss(**kwargs)
    elif loss_name.lower() == "focal":
        # Focal loss implementation (simplified)
        gamma = kwargs.get("gamma", 2.0)
        alpha = kwargs.get("alpha", None)
        if class_weights is not None and alpha is None:
            alpha = class_weights

        class FocalLoss(nn.Module):
            def __init__(self, gamma, alpha):
                super().__init__()
                self.gamma = gamma
                self.alpha = alpha

            def forward(self, inputs, targets):
                ce_loss = nn.CrossEntropyLoss(reduction="none")(inputs, targets)
                pt = torch.exp(-ce_loss)
                focal_loss = ((1 - pt) ** self.gamma) * ce_loss
                if self.alpha is not None:
                    alpha_t = self.alpha[targets]
                    focal_loss = alpha_t * focal_loss
                return focal_loss.mean()

        return FocalLoss(gamma, alpha)
    else:
        raise ValueError(f"Unknown loss function: {loss_name}")


def compute_class_weights_from_labels(labels: np.ndarray, method: str = "balanced") -> torch.Tensor:
    """Compute class weights from labels."""
    unique_classes = np.unique(labels)
    class_weights = compute_class_weight(
        class_weight=method, classes=unique_classes, y=labels
    )
    weight_dict = dict(zip(unique_classes, class_weights))
    # Create tensor in same order as class indices
    max_class = int(labels.max()) + 1
    weights = torch.zeros(max_class)
    for cls, weight in weight_dict.items():
        weights[int(cls)] = weight
    return weights


def apply_oversampling(
    X: np.ndarray,
    y: np.ndarray,
    method: str = "smote",
    random_state: Optional[int] = None,
    **kwargs,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply oversampling to balance classes."""
    if method.lower() == "smote":
        sampler = SMOTE(random_state=random_state, **kwargs)
    elif method.lower() == "adasyn":
        sampler = ADASYN(random_state=random_state, **kwargs)
    elif method.lower() == "random":
        sampler = RandomOverSampler(random_state=random_state, **kwargs)
    else:
        raise ValueError(f"Unknown oversampling method: {method}")

    X_resampled, y_resampled = sampler.fit_resample(X, y)
    return X_resampled, y_resampled

