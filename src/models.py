"""Model architectures for SLP classification."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.base import BaseEstimator, ClassifierMixin
import xgboost as xgb
import lightgbm as lgb


class WavLMMLPHead(nn.Module):
    """MLP classifier head on top of WavLM embeddings."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dims: Sequence[int] = (512, 256),
        dropout: float = 0.5,
        activation: str = "relu",
    ):
        """
        Args:
            input_dim: Dimension of WavLM embedding
            num_classes: Number of output classes
            hidden_dims: Hidden layer dimensions
            dropout: Dropout probability
            activation: Activation function ("relu", "gelu", "tanh")
        """
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes

        # Build MLP layers
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if activation == "relu":
                layers.append(nn.ReLU())
            elif activation == "gelu":
                layers.append(nn.GELU())
            elif activation == "tanh":
                layers.append(nn.Tanh())
            else:
                raise ValueError(f"Unknown activation: {activation}")
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        # Output layer
        layers.append(nn.Linear(prev_dim, num_classes))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self.mlp(x)


class DDKWavLMHead(nn.Module):
    """Combines DDK features with WavLM embeddings, then applies MLP."""

    def __init__(
        self,
        wavlm_dim: int,
        ddk_dim: int,
        num_classes: int,
        hidden_dims: Sequence[int] = (512, 256),
        dropout: float = 0.5,
        activation: str = "relu",
        fusion_method: str = "concat",
    ):
        """
        Args:
            wavlm_dim: Dimension of WavLM embedding
            ddk_dim: Dimension of DDK features
            num_classes: Number of output classes
            hidden_dims: Hidden layer dimensions
            dropout: Dropout probability
            activation: Activation function
            fusion_method: How to combine features ("concat", "add", "learned")
        """
        super().__init__()
        self.wavlm_dim = wavlm_dim
        self.ddk_dim = ddk_dim
        self.fusion_method = fusion_method

        if fusion_method == "concat":
            input_dim = wavlm_dim + ddk_dim
        elif fusion_method == "add":
            if wavlm_dim != ddk_dim:
                raise ValueError("For 'add' fusion, wavlm_dim must equal ddk_dim")
            input_dim = wavlm_dim
            self.wavlm_proj = nn.Linear(wavlm_dim, input_dim)
            self.ddk_proj = nn.Linear(ddk_dim, input_dim)
        elif fusion_method == "learned":
            input_dim = wavlm_dim + ddk_dim
            self.fusion_weight = nn.Parameter(torch.tensor(0.5))
        else:
            raise ValueError(f"Unknown fusion method: {fusion_method}")

        # Build MLP
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if activation == "relu":
                layers.append(nn.ReLU())
            elif activation == "gelu":
                layers.append(nn.GELU())
            elif activation == "tanh":
                layers.append(nn.Tanh())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, num_classes))
        self.mlp = nn.Sequential(*layers)

    def forward(self, wavlm_features: torch.Tensor, ddk_features: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        if self.fusion_method == "concat":
            combined = torch.cat([wavlm_features, ddk_features], dim=-1)
        elif self.fusion_method == "add":
            wavlm_proj = self.wavlm_proj(wavlm_features)
            ddk_proj = self.ddk_proj(ddk_features)
            combined = wavlm_proj + ddk_proj
        elif self.fusion_method == "learned":
            combined = torch.cat([wavlm_features, ddk_features], dim=-1)
            # Could apply learned weighting here if needed
        else:
            raise ValueError(f"Unknown fusion method: {self.fusion_method}")

        return self.mlp(combined)


class XGBoostClassifier(BaseEstimator, ClassifierMixin):
    """Wrapper for XGBoost classifier compatible with sklearn interface."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 0.0,
        reg_lambda: float = 1.0,
        random_state: Optional[int] = None,
        **kwargs,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.random_state = random_state
        self.kwargs = kwargs

        self.model = xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            random_state=random_state,
            **kwargs,
        )

    def fit(self, X, y):
        """Fit the XGBoost model."""
        self.model.fit(X, y)
        return self

    def predict(self, X):
        """Predict class labels."""
        return self.model.predict(X)

    def predict_proba(self, X):
        """Predict class probabilities."""
        return self.model.predict_proba(X)

    def score(self, X, y):
        """Score the model."""
        return self.model.score(X, y)


class LateFusion(nn.Module):
    """Late fusion module that combines predictions from multiple models."""

    def __init__(
        self,
        num_models: int,
        num_classes: int,
        fusion_method: str = "weighted_avg",
        learn_weights: bool = True,
    ):
        """
        Args:
            num_models: Number of models to fuse
            num_classes: Number of output classes
            fusion_method: "weighted_avg", "learned", or "stacking"
            learn_weights: Whether to learn fusion weights (for weighted_avg)
        """
        super().__init__()
        self.num_models = num_models
        self.num_classes = num_classes
        self.fusion_method = fusion_method

        if fusion_method == "weighted_avg":
            if learn_weights:
                self.weights = nn.Parameter(torch.ones(num_models) / num_models)
            else:
                self.register_buffer("weights", torch.ones(num_models) / num_models)
        elif fusion_method == "learned":
            # Learned linear combination
            self.fusion_layer = nn.Linear(num_models * num_classes, num_classes)
        elif fusion_method == "stacking":
            # Stacking: train a meta-learner
            self.meta_learner = nn.Sequential(
                nn.Linear(num_models * num_classes, 128),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(128, num_classes),
            )
        else:
            raise ValueError(f"Unknown fusion method: {fusion_method}")

    def forward(self, predictions: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            predictions: List of prediction tensors, each of shape (batch, num_classes)
        Returns:
            Fused predictions of shape (batch, num_classes)
        """
        if len(predictions) != self.num_models:
            raise ValueError(f"Expected {self.num_models} predictions, got {len(predictions)}")

        if self.fusion_method == "weighted_avg":
            # Normalize weights
            weights = F.softmax(self.weights, dim=0)
            # Stack predictions: (num_models, batch, num_classes)
            stacked = torch.stack(predictions, dim=0)
            # Weighted average: (batch, num_classes)
            fused = torch.sum(weights.view(-1, 1, 1) * stacked, dim=0)
            return fused

        elif self.fusion_method == "learned":
            # Concatenate all predictions
            concat = torch.cat(predictions, dim=-1)  # (batch, num_models * num_classes)
            return self.fusion_layer(concat)

        elif self.fusion_method == "stacking":
            # Concatenate and pass through meta-learner
            concat = torch.cat(predictions, dim=-1)  # (batch, num_models * num_classes)
            return self.meta_learner(concat)

        else:
            raise ValueError(f"Unknown fusion method: {self.fusion_method}")


class Ensemble:
    """Ensemble that aggregates predictions from multiple trained models."""

    def __init__(self, models: List, method: str = "average", weights: Optional[List[float]] = None, device: str = "cpu"):
        """
        Args:
            models: List of trained models
            method: "average", "weighted_avg", or "voting"
            weights: Optional weights for weighted averaging
            device: Device for PyTorch models (default: "cpu")
        """
        self.models = models
        self.method = method
        self.weights = weights
        self.device = device

        if weights is not None and len(weights) != len(models):
            raise ValueError("Number of weights must match number of models")

    def predict(self, X) -> np.ndarray:
        """Aggregate predictions from all models."""
        all_predictions = []
        for model in self.models:
            if hasattr(model, "predict_proba"):
                # XGBoost or sklearn-style model
                pred = model.predict_proba(X)
            else:
                # For PyTorch models, assume they return logits
                model.eval()
                with torch.no_grad():
                    if isinstance(X, np.ndarray):
                        X_tensor = torch.from_numpy(X).float()
                    else:
                        X_tensor = X
                    
                    # Handle batched inference
                    batch_size = 32
                    preds_list = []
                    for i in range(0, len(X_tensor), batch_size):
                        batch = X_tensor[i:i+batch_size]
                        # Move batch to device if model is on GPU
                        if next(model.parameters()).is_cuda:
                            batch = batch.to(self.device)
                        logits = model(batch)
                        probs = F.softmax(logits, dim=-1)
                        preds_list.append(probs.cpu().numpy())
                    
                    pred = np.concatenate(preds_list, axis=0)
            all_predictions.append(pred)

        # Stack: (num_models, batch, num_classes)
        stacked = np.stack(all_predictions, axis=0)

        if self.method == "average":
            fused = np.mean(stacked, axis=0)
        elif self.method == "weighted_avg":
            if self.weights is None:
                raise ValueError("Weights required for weighted_avg")
            weights = np.array(self.weights).reshape(-1, 1, 1)
            fused = np.sum(weights * stacked, axis=0)
            # Normalize
            fused = fused / np.sum(weights)
        elif self.method == "voting":
            # Hard voting: get class predictions and take mode
            class_preds = np.argmax(stacked, axis=-1)  # (num_models, batch)
            fused = np.apply_along_axis(lambda x: np.bincount(x).argmax(), axis=0, arr=class_preds)
            # Convert to one-hot
            num_classes = stacked.shape[-1]
            fused_onehot = np.eye(num_classes)[fused]
            return fused_onehot
        else:
            raise ValueError(f"Unknown ensemble method: {self.method}")

        return fused

    def predict_classes(self, X) -> np.ndarray:
        """Predict class labels."""
        probs = self.predict(X)
        return np.argmax(probs, axis=-1)


class TransformerClassifier(nn.Module):
    """Transformer classifier for sequence of task tokens (WavLM embeddings)."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        num_encoder_layers: int = 3,
        num_heads: int = 6,
        dropout: float = 0.1,
        feedforward_dim: Optional[int] = None,
        proj_dim: Optional[int] = None,
        wavlm_layer_dim: int = 768,
        num_wavlm_layers: int = 3,
    ):
        """
        Args:
            input_dim: Raw dimension of each task token (before projection, e.g., 3 * 768 = 2304)
            num_classes: Number of output classes
            num_encoder_layers: Number of transformer encoder layers
            num_heads: Number of attention heads
            dropout: Dropout probability
            feedforward_dim: Feedforward dimension (default: 2 * final_dim)
            proj_dim: Dimension to project each WavLM layer to (if None, no projection)
            wavlm_layer_dim: Dimension of each WavLM layer (default: 768)
            num_wavlm_layers: Number of WavLM layers concatenated (default: 3)
        """
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.num_encoder_layers = num_encoder_layers
        self.num_heads = num_heads
        self.proj_dim = proj_dim
        self.wavlm_layer_dim = wavlm_layer_dim
        self.num_wavlm_layers = num_wavlm_layers
        
        # Projection layer: reduce dimensionality from 3*768=2304 to 3*256=768
        if proj_dim is not None:
            # Create projection layers for each WavLM layer
            self.projection_layers = nn.ModuleList([
                nn.Linear(wavlm_layer_dim, proj_dim) for _ in range(num_wavlm_layers)
            ])
            self.final_dim = proj_dim * num_wavlm_layers  # 256 * 3 = 768
        else:
            self.projection_layers = None
            self.final_dim = input_dim
        
        # Sequence length: 8 tasks + 1 CLS token = 9
        self.seq_len = 9
        
        # Learned CLS token (uses final_dim after projection)
        self.cls_token = nn.Parameter(torch.randn(1, 1, self.final_dim))
        
        # Positional encoding (uses final_dim after projection)
        self.pos_embedding = nn.Parameter(torch.randn(1, self.seq_len, self.final_dim))
        
        # Transformer encoder (uses final_dim after projection)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.final_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim if feedforward_dim is not None else 2 * self.final_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        
        # Classification head (uses final_dim after projection)
        self.classifier = nn.Linear(self.final_dim, num_classes)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch_size, 8, input_dim) - 8 task tokens
               input_dim is raw dimension (e.g., 2304 = 3*768 if no projection)
        Returns:
            Logits of shape (batch_size, num_classes)
        """
        batch_size = x.shape[0]
        
        # Apply projection if enabled
        if self.projection_layers is not None:
            # x shape: (batch, 8, input_dim) where input_dim = num_wavlm_layers * wavlm_layer_dim
            # Split each token into num_wavlm_layers parts
            # Reshape: (batch, 8, num_wavlm_layers, wavlm_layer_dim)
            x_reshaped = x.view(batch_size, 8, self.num_wavlm_layers, self.wavlm_layer_dim)
            
            # Project each layer separately
            projected_parts = []
            for i, proj_layer in enumerate(self.projection_layers):
                # Project layer i: (batch, 8, wavlm_layer_dim) -> (batch, 8, proj_dim)
                part = x_reshaped[:, :, i, :]  # (batch, 8, wavlm_layer_dim)
                projected = proj_layer(part)  # (batch, 8, proj_dim)
                projected_parts.append(projected)
            
            # Concatenate projected layers: (batch, 8, proj_dim * num_wavlm_layers)
            x = torch.cat(projected_parts, dim=-1)  # (batch, 8, final_dim)
        
        # Add CLS token: (batch, 1, final_dim)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        
        # Concatenate CLS token with task tokens: (batch, 9, final_dim)
        x = torch.cat([cls_tokens, x], dim=1)
        
        # Add positional encoding
        x = x + self.pos_embedding
        
        # Apply transformer encoder
        x = self.transformer(x)
        
        # Extract CLS token (first token) - CLS pooling
        cls_output = x[:, 0, :]  # (batch, final_dim)
        
        # Classify
        logits = self.classifier(cls_output)  # (batch, num_classes)
        
        return logits


class LightGBMClassifier(BaseEstimator, ClassifierMixin):
    """Wrapper for LightGBM classifier compatible with sklearn interface."""

    def __init__(
        self,
        num_leaves: int = 31,
        learning_rate: float = 0.05,
        min_data_in_leaf: int = 20,
        feature_fraction: float = 0.8,
        random_state: Optional[int] = None,
        **kwargs,
    ):
        self.num_leaves = num_leaves
        self.learning_rate = learning_rate
        self.min_data_in_leaf = min_data_in_leaf
        self.feature_fraction = feature_fraction
        self.random_state = random_state
        self.kwargs = kwargs

        self.model = lgb.LGBMClassifier(
            num_leaves=num_leaves,
            learning_rate=learning_rate,
            min_data_in_leaf=min_data_in_leaf,
            feature_fraction=feature_fraction,
            random_state=random_state,
            verbose=-1,
            **kwargs,
        )

    def fit(self, X, y):
        """Fit the LightGBM model."""
        self.model.fit(X, y)
        return self

    def predict(self, X):
        """Predict class labels."""
        return self.model.predict(X)

    def predict_proba(self, X):
        """Predict class probabilities."""
        return self.model.predict_proba(X)

    def score(self, X, y):
        """Score the model."""
        return self.model.score(X, y)

