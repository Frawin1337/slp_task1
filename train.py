"""Main experiment runner for SLP classification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.datasets import (
    WavLMDataset,
    MultiTaskWavLMDataset,
    OpenSmileDataset,
    DDKDataset,
    CombinedDataset,
)
from src.models import (
    WavLMMLPHead,
    DDKWavLMHead,
    XGBoostClassifier,
    LateFusion,
    Ensemble,
)
from src.trainer import Trainer, create_optimizer, create_criterion, compute_class_weights_from_labels
from src.evaluator import Evaluator
from src.utils import set_seed, load_config


def load_manifest_data(manifest_path: Path) -> tuple[List[str], List[int], Dict[int, int]]:
    """Load IDs and labels from manifest CSV.
    
    Returns:
        ids: List of patient IDs
        labels: List of labels (mapped to 0-indexed)
        label_map: Dictionary mapping original labels to 0-indexed labels
    """
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")
    
    df = pd.read_csv(manifest_path)
    ids = df["ID"].tolist() if "ID" in df.columns else df["id"].tolist()
    original_labels = df["Class"].tolist() if "Class" in df.columns else df["class"].tolist()
    
    # Map labels to 0-indexed (e.g., [1,2,3,4,5] -> [0,1,2,3,4])
    # This handles any class distribution automatically
    unique_classes = sorted(set(original_labels))
    label_map = {orig: idx for idx, orig in enumerate(unique_classes)}
    labels = [label_map[label] for label in original_labels]
    
    return ids, labels, label_map


def create_dataset(config: Dict, split: str) -> torch.utils.data.Dataset:
    """Create dataset based on config."""
    data_cfg = config["data"]
    cache_root = Path(data_cfg["cache_root"])
    tasks = data_cfg["tasks"]
    manifest_path = Path(f"data/manifests/wide.{split}.csv")

    # Load IDs and labels (labels are already 0-indexed)
    ids, labels, _ = load_manifest_data(manifest_path)

    model_type = config["model"]["type"]

    if model_type == "wavlm_mlp":
        if data_cfg.get("multi_task", False):
            return MultiTaskWavLMDataset(
                cache_root=cache_root,
                split=split,
                tasks=tasks,
                ids=ids,
                labels=labels,
                layers=data_cfg.get("layers"),
                aggregation=data_cfg.get("task_aggregation", "concat"),
            )
        else:
            return WavLMDataset(
                cache_root=cache_root,
                split=split,
                tasks=tasks,
                ids=ids,
                labels=labels,
                layers=data_cfg.get("layers"),
                pooling=data_cfg.get("pooling", "mean"),
            )

    elif model_type == "ddk_wavlm":
        return CombinedDataset(
            cache_root=cache_root,
            split=split,
            tasks=tasks,
            ids=ids,
            labels=labels,
            feature_types=["wavlm", "ddk"],
            return_separate=True,  # Return separate features for DDKWavLMHead
        )

    elif model_type == "xgboost":
        # For XGBoost, combine OpenSmile and DDK
        feature_types = data_cfg.get("feature_types", ["opensmile", "ddk"])
        return CombinedDataset(
            cache_root=cache_root,
            split=split,
            tasks=tasks,
            ids=ids,
            labels=labels,
            feature_types=feature_types,
        )

    else:
        raise ValueError(f"Unknown model type: {model_type}")


def create_model(config: Dict, input_dim: Optional[int] = None) -> torch.nn.Module:
    """Create model based on config."""
    model_cfg = config["model"]
    model_type = model_cfg["type"]
    num_classes = model_cfg["num_classes"]

    if model_type == "wavlm_mlp":
        if input_dim is None:
            raise ValueError("input_dim required for wavlm_mlp")
        return WavLMMLPHead(
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_dims=model_cfg.get("hidden_dims", [512, 256]),
            dropout=model_cfg.get("dropout", 0.5),
            activation=model_cfg.get("activation", "relu"),
        )

    elif model_type == "ddk_wavlm":
        if input_dim is None:
            raise ValueError("input_dim required for ddk_wavlm")
        # Estimate dimensions (this is simplified - should be computed from actual data)
        # Assume WavLM is ~768 * num_layers, DDK is ~30 features
        wavlm_dim = input_dim - 30  # Rough estimate
        ddk_dim = 30
        return DDKWavLMHead(
            wavlm_dim=wavlm_dim,
            ddk_dim=ddk_dim,
            num_classes=num_classes,
            hidden_dims=model_cfg.get("hidden_dims", [512, 256, 128]),
            dropout=model_cfg.get("dropout", 0.5),
            activation=model_cfg.get("activation", "relu"),
            fusion_method=model_cfg.get("fusion_method", "concat"),
        )

    elif model_type == "xgboost":
        # XGBoost is not a PyTorch module, handled separately
        return XGBoostClassifier(
            n_estimators=model_cfg.get("n_estimators", 200),
            max_depth=model_cfg.get("max_depth", 6),
            learning_rate=model_cfg.get("learning_rate", 0.1),
            subsample=model_cfg.get("subsample", 0.8),
            colsample_bytree=model_cfg.get("colsample_bytree", 0.8),
            reg_alpha=model_cfg.get("reg_alpha", 0.0),
            reg_lambda=model_cfg.get("reg_lambda", 1.0),
            random_state=config.get("seed", 42),
        )

    elif model_type == "late_fusion":
        return LateFusion(
            num_models=model_cfg["num_models"],
            num_classes=num_classes,
            fusion_method=model_cfg.get("fusion_method", "weighted_avg"),
            learn_weights=model_cfg.get("learn_weights", True),
        )

    else:
        raise ValueError(f"Unknown model type: {model_type}")


def infer_input_dim(dataset: torch.utils.data.Dataset) -> int:
    """Infer input dimension from dataset."""
    sample = dataset[0]
    features = sample["features"]
    if isinstance(features, torch.Tensor):
        return features.shape[-1]
    else:
        return len(features)


def run_full_pipeline(config: Dict) -> None:
    """Run full pipeline: train all 3 models sequentially, then ensemble (no file saving)."""
    print("=" * 80)
    print("FULL PIPELINE MODE: Training all models, then ensembling")
    print("=" * 80)
    
    pipeline_cfg = config["pipeline"]
    models_cfg = config["models"]
    data_cfg = config["data"]
    
    device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        print("WARNING: CUDA requested but not available. Falling back to CPU.")
        device = "cpu"
    elif device == "cuda":
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    
    # Infer number of classes from data
    train_manifest_path = Path(f"data/manifests/wide.{data_cfg['train_split']}.csv")
    _, _, label_map = load_manifest_data(train_manifest_path)
    num_classes = len(label_map)
    print(f"Inferred number of classes: {num_classes} (from labels: {sorted(label_map.keys())})")
    
    # Train each model and keep in memory
    trained_models = []  # List of (model_type, model_object, model_config)
    model_weights = []
    
    # 1. Train WavLM-MLP
    if models_cfg.get("wavlm_mlp", {}).get("enabled", True):
        print("\n" + "=" * 80)
        print("TRAINING MODEL 1/3: WavLM-MLP")
        print("=" * 80)
        
        model_cfg = models_cfg["wavlm_mlp"]
        # Merge model config with shared data config
        full_model_config = {
            "model": {
                "type": "wavlm_mlp",
                "num_classes": num_classes,
                **{k: v for k, v in model_cfg.items() if k not in ["data", "training", "weight"]}
            },
            "data": {**data_cfg, **model_cfg.get("data", {})},
            "training": model_cfg.get("training", {}),
            "evaluation": config.get("evaluation", {}),
            "output": config.get("output", {}),
            "seed": config.get("seed", 42),
            "device": device,
        }
        
        # Train model (returns model object, not path)
        model = train_single_model(full_model_config, device)
        trained_models.append(("wavlm_mlp", model, full_model_config))
        model_weights.append(model_cfg.get("weight", 1.0 / 3))
    
    # 2. Train DDK-XGBoost
    if models_cfg.get("ddk_xgboost", {}).get("enabled", True):
        print("\n" + "=" * 80)
        print("TRAINING MODEL 2/3: DDK-XGBoost")
        print("=" * 80)
        
        model_cfg = models_cfg["ddk_xgboost"]
        full_model_config = {
            "model": {
                "type": "xgboost",  # ddk_xgboost uses xgboost type with DDK features
                "num_classes": num_classes,
                **{k: v for k, v in model_cfg.items() if k not in ["data", "training", "weight", "type"]}
            },
            "data": {**data_cfg, **model_cfg.get("data", {})},
            "training": model_cfg.get("training", {}),
            "evaluation": config.get("evaluation", {}),
            "output": config.get("output", {}),
            "seed": config.get("seed", 42),
            "device": device,
        }
        
        # Train model (returns model object, not path)
        model = train_single_model(full_model_config, device)
        trained_models.append(("ddk_xgboost", model, full_model_config))
        model_weights.append(model_cfg.get("weight", 1.0 / 3))
    
    # 3. Train XGBoost
    if models_cfg.get("xgboost", {}).get("enabled", True):
        print("\n" + "=" * 80)
        print("TRAINING MODEL 3/3: XGBoost")
        print("=" * 80)
        
        model_cfg = models_cfg["xgboost"]
        full_model_config = {
            "model": {
                "type": "xgboost",
                "num_classes": num_classes,
                **{k: v for k, v in model_cfg.items() if k not in ["data", "training", "weight"]}
            },
            "data": {**data_cfg, **model_cfg.get("data", {})},
            "training": model_cfg.get("training", {}),
            "evaluation": config.get("evaluation", {}),
            "output": config.get("output", {}),
            "seed": config.get("seed", 42),
            "device": device,
        }
        
        # Train model (returns model object, not path)
        model = train_single_model(full_model_config, device)
        trained_models.append(("xgboost", model, full_model_config))
        model_weights.append(model_cfg.get("weight", 1.0 / 3))
    
    # 4. Ensemble the trained models
    if pipeline_cfg.get("ensemble_after_training", True):
        print("\n" + "=" * 80)
        print("ENSEMBLING ALL TRAINED MODELS")
        print("=" * 80)
        
        ensemble_method = pipeline_cfg.get("ensemble_method", "weighted_avg")
        ensemble_weights = pipeline_cfg.get("ensemble_weights")
        if ensemble_weights is None:
            ensemble_weights = model_weights
        
        # Use trained models directly from memory
        ensemble_models = []
        for idx, (model_type, model, model_config) in enumerate(trained_models):
            print(f"Using {model_type} model (already trained in memory)")
            
            # Check actual model type from config, not the key name
            actual_model_type = model_config["model"]["type"]
            if actual_model_type != "xgboost":
                # PyTorch model - ensure it's in eval mode and on correct device
                model.eval()
                model.to(device)
            
            ensemble_models.append(model)
        
        # Evaluate ensemble
        print("Evaluating ensemble...")
        # Get predictions from each model with its required features
        # We need to align all predictions to participant level
        all_model_predictions = []
        participant_ids = None  # Will be set from first model (WavLM-MLP)
        
        for idx, (model_type, _, model_config) in enumerate(trained_models):
            print(f"Getting predictions from {model_type} model...")
            sub_model = ensemble_models[idx]
            
            # Get actual model type from config
            actual_model_type = model_config["model"]["type"]
            
            # Create appropriate dataset for this model
            model_dataset = create_dataset(model_config, data_cfg["val_split"])
            
            # Extract features and get predictions
            if actual_model_type == "xgboost":
                # Standard features
                model_features = []
                sample_ids = []
                sample_tasks = []
                for sample in model_dataset:
                    features = sample["features"]
                    if isinstance(features, torch.Tensor):
                        model_features.append(features.numpy())
                    else:
                        model_features.append(features)
                    sample_ids.append(sample["id"])
                    sample_tasks.append(sample.get("task", "unknown"))
                
                X_model = np.array(model_features)
                model_probs = sub_model.predict_proba(X_model)
                
                # Aggregate per participant (average across 8 tasks)
                participant_probs = {}
                for prob, pid, task in zip(model_probs, sample_ids, sample_tasks):
                    if pid not in participant_probs:
                        participant_probs[pid] = []
                    participant_probs[pid].append(prob)
                
                # Average probabilities per participant
                if participant_ids is None:
                    participant_ids = sorted(participant_probs.keys())
                else:
                    # Ensure same participant order
                    participant_ids = sorted(set(participant_ids) & set(participant_probs.keys()))
                
                model_probs = np.array([np.mean(participant_probs[pid], axis=0) for pid in participant_ids])
                print(f"  Aggregated {len(sample_ids)} task-level predictions to {len(participant_ids)} participant-level predictions")
                
            else:
                # WavLM-MLP (already per-participant)
                model_features = []
                sample_ids = []
                for sample in model_dataset:
                    features = sample["features"]
                    if isinstance(features, torch.Tensor):
                        model_features.append(features.numpy())
                    else:
                        model_features.append(features)
                    sample_ids.append(sample["id"])
                
                X_model = np.array(model_features)
                sub_model.eval()
                with torch.no_grad():
                    X_tensor = torch.from_numpy(X_model).float()
                    if next(sub_model.parameters()).is_cuda:
                        X_tensor = X_tensor.to(device)
                    
                    batch_size = 32
                    probs_list = []
                    for i in range(0, len(X_tensor), batch_size):
                        batch = X_tensor[i:i+batch_size]
                        logits = sub_model(batch)
                        probs = torch.softmax(logits, dim=-1)
                        probs_list.append(probs.cpu().numpy())
                    
                    model_probs = np.concatenate(probs_list, axis=0)
                
                # Set participant_ids from first model (WavLM-MLP)
                if participant_ids is None:
                    participant_ids = sample_ids
                else:
                    # Align to common participants
                    common_ids = sorted(set(participant_ids) & set(sample_ids))
                    if len(common_ids) != len(model_probs):
                        # Reorder model_probs to match common_ids
                        id_to_idx = {pid: idx for idx, pid in enumerate(sample_ids)}
                        model_probs = np.array([model_probs[id_to_idx[pid]] for pid in common_ids])
                    participant_ids = common_ids
                print(f"  Found {len(model_probs)} participant-level predictions")
            
            all_model_predictions.append(model_probs)
        
        # Aggregate predictions
        print("Aggregating ensemble predictions...")
        stacked = np.stack(all_model_predictions, axis=0)
        
        if ensemble_method == "average":
            y_proba = np.mean(stacked, axis=0)
        elif ensemble_method == "weighted_avg":
            weights = np.array(ensemble_weights).reshape(-1, 1, 1)
            y_proba = np.sum(weights * stacked, axis=0)
            y_proba = y_proba / np.sum(weights)
        elif ensemble_method == "voting":
            class_preds = np.argmax(stacked, axis=-1)
            y_pred_vote = np.apply_along_axis(
                lambda x: np.bincount(x, minlength=num_classes).argmax(),
                axis=0,
                arr=class_preds
            )
            y_proba = np.eye(num_classes)[y_pred_vote]
        else:
            raise ValueError(f"Unknown ensemble method: {ensemble_method}")
        
        y_pred = np.argmax(y_proba, axis=-1)
        
        # Get labels aligned to participant_ids
        manifest_path = Path(f"data/manifests/wide.{data_cfg['val_split']}.csv")
        manifest_ids, labels, _ = load_manifest_data(manifest_path)
        # Create mapping from ID to label
        id_to_label = {pid: label for pid, label in zip(manifest_ids, labels)}
        # Get labels for participants in same order as predictions
        y_eval = np.array([id_to_label[pid] for pid in participant_ids])
        
        # Evaluate ensemble
        evaluator = Evaluator(
            num_classes=num_classes,
            class_names=[f"Class_{i}" for i in range(num_classes)],
        )
        
        metrics = evaluator.evaluate(
            y_true=y_eval,
            y_pred=y_pred,
            y_proba=y_proba,
            save_dir=None,  # No file saving
            split_name="val",
        )
        
        # Print final ensemble results
        print("\n" + "=" * 80)
        print("FINAL ENSEMBLE RESULTS")
        print("=" * 80)
        print(f"Ensemble Method: {ensemble_method}")
        print(f"Model Weights: {ensemble_weights}")
        print(f"\nMetrics:")
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  F1 (macro): {metrics['f1_macro']:.4f}")
        print(f"  F1 (weighted): {metrics['f1_weighted']:.4f}")
        print(f"  Precision (macro): {metrics['precision_macro']:.4f}")
        print(f"  Recall (macro): {metrics['recall_macro']:.4f}")
        print(f"\nPer-class F1:")
        for i in range(num_classes):
            print(f"  Class {i}: {metrics.get(f'f1_class_{i}', 0.0):.4f}")
        print("=" * 80)
    
    else:
        print("Ensemble disabled.")


def train_single_model(config: Dict, device: str):
    """Train a single model and return trained model object (in memory)."""
    # Create datasets
    train_dataset = create_dataset(config, config["data"]["train_split"])
    val_dataset = create_dataset(config, config["data"]["val_split"])
    
    # Infer input dimension
    input_dim = infer_input_dim(train_dataset)
    
    # Infer number of classes
    train_manifest_path = Path(f"data/manifests/wide.{config['data']['train_split']}.csv")
    _, _, label_map = load_manifest_data(train_manifest_path)
    num_classes = len(label_map)
    
    # Update config
    if config["model"].get("input_dim") is None:
        config["model"]["input_dim"] = input_dim
    config["model"]["num_classes"] = num_classes
    
    # Create model
    model = create_model(config, input_dim=input_dim)
    model_type = config["model"]["type"]
    
    # Handle XGBoost separately
    if model_type == "xgboost":
        evaluator = Evaluator(
            num_classes=num_classes,
            class_names=[f"Class_{i}" for i in range(num_classes)],
        )
        train_xgboost(model, train_dataset, val_dataset, config, evaluator)
        return model
    
    # PyTorch training
    train_cfg = config["training"]
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        num_workers=0,
    )
    
    # Compute class weights
    class_weights = None
    if train_cfg.get("class_weighting") and train_cfg["class_weighting"] != "none":
        all_labels = []
        for sample in train_dataset:
            all_labels.append(sample["label"].item())
        all_labels = np.array(all_labels)
        
        if train_cfg["class_weighting"] == "balanced":
            class_weights = compute_class_weights_from_labels(all_labels, method="balanced")
            class_weights = class_weights.to(device)
    
    # Create optimizer and criterion
    optimizer = create_optimizer(
        model,
        optimizer_name=train_cfg["optimizer"],
        learning_rate=train_cfg["learning_rate"],
        weight_decay=train_cfg.get("weight_decay", 0.0),
    )
    
    criterion = create_criterion(
        loss_name=train_cfg["loss"],
        num_classes=num_classes,
        class_weights=class_weights,
        **train_cfg.get("loss_kwargs", {}),
    )
    
    # Create trainer (no run_dir - no file saving)
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        run_dir=None,  # No file saving
        early_stopping_patience=train_cfg.get("early_stopping_patience", 10),
        early_stopping_min_delta=train_cfg.get("early_stopping_min_delta", 0.0),
        save_every_n_epochs=train_cfg.get("save_every_n_epochs", 5),
    )
    
    # Train
    trainer.train(num_epochs=train_cfg["num_epochs"])
    
    # Final evaluation
    evaluator = Evaluator(
        num_classes=num_classes,
        class_names=[f"Class_{i}" for i in range(num_classes)],
    )
    
    model.eval()
    all_preds = []
    all_labels = []
    all_probas = []
    
    with torch.no_grad():
        for batch in val_loader:
            labels = batch["label"].to(device)
            
            # Handle models that need separate features
            if "wavlm_features" in batch and "ddk_features" in batch:
                wavlm_features = batch["wavlm_features"].to(device)
                ddk_features = batch["ddk_features"].to(device)
                logits = model(wavlm_features, ddk_features)
            else:
                features = batch["features"].to(device)
                logits = model(features)
            
            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(logits, dim=-1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probas.extend(probs.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probas = np.array(all_probas)
    
    # Evaluate and print metrics (no file saving)
    metrics = evaluator.evaluate(
        y_true=all_labels,
        y_pred=all_preds,
        y_proba=all_probas,
        save_dir=None,  # No file saving
        split_name="val",
    )
    
    # Print evaluation results
    print(f"\n{'='*60}")
    print(f"Validation Results:")
    print(f"{'='*60}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"F1 (macro): {metrics['f1_macro']:.4f}")
    print(f"F1 (weighted): {metrics['f1_weighted']:.4f}")
    print(f"Precision (macro): {metrics['precision_macro']:.4f}")
    print(f"Recall (macro): {metrics['recall_macro']:.4f}")
    print(f"{'='*60}\n")
    
    # Return trained model (in memory)
    return model


def train_xgboost(
    model: XGBoostClassifier,
    train_dataset: torch.utils.data.Dataset,
    val_dataset: torch.utils.data.Dataset,
    config: Dict,
    evaluator: Evaluator,
) -> None:
    """Train XGBoost model (separate from PyTorch training)."""
    print("Training XGBoost model...")

    # Extract features and labels
    train_features = []
    train_labels = []
    for sample in train_dataset:
        train_features.append(sample["features"].numpy())
        train_labels.append(sample["label"].item())

    val_features = []
    val_labels = []
    for sample in val_dataset:
        val_features.append(sample["features"].numpy())
        val_labels.append(sample["label"].item())

    X_train = np.array(train_features)
    y_train = np.array(train_labels)
    X_val = np.array(val_features)
    y_val = np.array(val_labels)

    # Apply oversampling if specified
    train_cfg = config.get("training", {})
    if train_cfg.get("oversampling"):
        from src.trainer import apply_oversampling
        X_train, y_train = apply_oversampling(
            X_train, y_train, method=train_cfg["oversampling"], random_state=config.get("seed", 42)
        )

    # Train
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_val)
    y_proba = model.predict_proba(X_val)

    metrics = evaluator.evaluate(
        y_true=y_val,
        y_pred=y_pred,
        y_proba=y_proba,
        save_dir=None,  # No file saving
        split_name="val",
    )

    # Print evaluation results
    print(f"\n{'='*60}")
    print(f"XGBoost Validation Results:")
    print(f"{'='*60}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"F1 (macro): {metrics['f1_macro']:.4f}")
    print(f"F1 (weighted): {metrics['f1_weighted']:.4f}")
    print(f"Precision (macro): {metrics['precision_macro']:.4f}")
    print(f"Recall (macro): {metrics['recall_macro']:.4f}")
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description="Train SLP classification model")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file")
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    print(f"Loaded config from {args.config}")

    # Validate cache and manifest paths
    cache_root = Path(config["data"]["cache_root"])
    if not cache_root.exists():
        raise FileNotFoundError(f"Cache root not found: {cache_root}")
    
    train_manifest = Path(f"data/manifests/wide.{config['data']['train_split']}.csv")
    val_manifest = Path(f"data/manifests/wide.{config['data']['val_split']}.csv")
    if not train_manifest.exists():
        raise FileNotFoundError(f"Training manifest not found: {train_manifest}")
    if not val_manifest.exists():
        raise FileNotFoundError(f"Validation manifest not found: {val_manifest}")

    # Set random seed
    seed = config.get("seed", 42)
    set_seed(seed)
    print(f"Set random seed to {seed}")

    # Check if this is a full pipeline run
    if "pipeline" in config and config["pipeline"].get("train_all_models", False):
        run_full_pipeline(config)
        return

    # Single model training (existing behavior)
    # Create datasets
    print("Loading datasets...")
    train_dataset = create_dataset(config, config["data"]["train_split"])
    val_dataset = create_dataset(config, config["data"]["val_split"])

    # Infer input dimension
    input_dim = infer_input_dim(train_dataset)
    print(f"Inferred input dimension: {input_dim}")

    # Infer number of classes from data
    train_manifest_path = Path(f"data/manifests/wide.{config['data']['train_split']}.csv")
    _, _, label_map = load_manifest_data(train_manifest_path)
    num_classes_inferred = len(label_map)
    print(f"Inferred number of classes: {num_classes_inferred} (from labels: {sorted(label_map.keys())})")
    
    # Update config if needed
    if config["model"].get("input_dim") is None:
        config["model"]["input_dim"] = input_dim
    if config["model"].get("num_classes") != num_classes_inferred:
        print(f"WARNING: Config specifies {config['model'].get('num_classes')} classes, but data has {num_classes_inferred} classes. Using {num_classes_inferred}.")
        config["model"]["num_classes"] = num_classes_inferred

    # Create model
    print("Creating model...")
    model = create_model(config, input_dim=input_dim)
    print(f"Model type: {config['model']['type']}")

    # Handle XGBoost separately (not a PyTorch model)
    if config["model"]["type"] == "xgboost":
        evaluator = Evaluator(
            num_classes=config["model"]["num_classes"],
            class_names=[f"Class_{i}" for i in range(config["model"]["num_classes"])],
        )
        train_xgboost(model, train_dataset, val_dataset, config, evaluator)
        return

    # Handle Ensemble (loads pre-trained models, no training)
    if config["model"]["type"] == "ensemble":
        import pickle
        import yaml as yaml_loader
        
        print("Loading ensemble models from checkpoints...")
        device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        
        # Verify and report device
        if device == "cuda":
            if not torch.cuda.is_available():
                print("WARNING: CUDA requested but not available. Falling back to CPU.")
                device = "cpu"
            else:
                print(f"Using GPU: {torch.cuda.get_device_name(0)}")
                print(f"CUDA version: {torch.version.cuda}")
        else:
            print(f"Using device: {device}")
        
        ensemble_models = []
        ensemble_weights = []
        
        model_cfg = config["model"]
        
        for model_info in model_cfg["models"]:
            checkpoint_path = Path(model_info["checkpoint"])
            model_type_sub = model_info["type"]
            
            if not checkpoint_path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
            
            print(f"Loading {model_type_sub} model from {checkpoint_path}")
            
            # Load the sub-model's config to get architecture details
            sub_config_path = Path(model_info["config"])
            if not sub_config_path.exists():
                raise FileNotFoundError(f"Config not found: {sub_config_path}")
            
            with open(sub_config_path, "r") as f:
                sub_config = yaml_loader.safe_load(f)
            
            # Load the model based on type
            if model_type_sub == "xgboost":
                with open(checkpoint_path, "rb") as f:
                    sub_model = pickle.load(f)
            else:
                # PyTorch model - need to create model architecture first
                # Create a temporary dataset to infer input_dim
                temp_dataset = create_dataset(sub_config, sub_config["data"]["val_split"])
                temp_input_dim = infer_input_dim(temp_dataset)
                
                # Create model with same architecture
                sub_model = create_model(sub_config, input_dim=temp_input_dim)
                
                # Load checkpoint
                checkpoint = torch.load(checkpoint_path, map_location=device)
                if "model_state_dict" in checkpoint:
                    sub_model.load_state_dict(checkpoint["model_state_dict"])
                else:
                    # If checkpoint is just the state dict
                    sub_model.load_state_dict(checkpoint)
                
                sub_model.to(device)
                sub_model.eval()
            
            ensemble_models.append(sub_model)
            
            # Collect weights if specified
            if "weight" in model_info:
                ensemble_weights.append(model_info["weight"])
        
        # Get ensemble method and weights from config
        ensemble_method = model_cfg.get("method", "average")
        if model_cfg.get("weights") is not None:
            ensemble_weights = model_cfg["weights"]
        elif not ensemble_weights:
            ensemble_weights = None
        
        print(f"Creating ensemble with method: {ensemble_method}")
        if ensemble_weights:
            print(f"Using weights: {ensemble_weights}")
        
        # Create ensemble
        ensemble = Ensemble(
            models=ensemble_models,
            method=ensemble_method,
            weights=ensemble_weights,
            device=device,
        )
        
        # For ensemble, we need to get predictions from each model with its specific features
        # So we'll create datasets for each model type and collect predictions separately
        print("Extracting features for ensemble evaluation...")
        
        # Get IDs and labels from manifest
        manifest_path = Path(f"data/manifests/wide.{config['data']['val_split']}.csv")
        ids, labels, _ = load_manifest_data(manifest_path)
        y_eval = np.array(labels)
        
        # Collect predictions from each model with its required features
        all_model_predictions = []
        
        for idx, model_info in enumerate(model_cfg["models"]):
            model_type_sub = model_info["type"]
            sub_model = ensemble_models[idx]
            
            print(f"Getting predictions from {model_type_sub} model...")
            
            # Create appropriate dataset for this model type
            sub_config_path = Path(model_info["config"])
            with open(sub_config_path, "r") as f:
                sub_config = yaml_loader.safe_load(f)
            
            # Create dataset with model-specific features
            model_dataset = create_dataset(sub_config, config["data"]["val_split"])
            
            # Extract features and get predictions
            model_features = []
            for sample in model_dataset:
                features = sample["features"]
                if isinstance(features, torch.Tensor):
                    model_features.append(features.numpy())
                else:
                    model_features.append(features)
            
            X_model = np.array(model_features)
            
            # Get predictions from this model
            if model_type_sub == "xgboost":
                model_probs = sub_model.predict_proba(X_model)
            else:
                # PyTorch model
                sub_model.eval()
                with torch.no_grad():
                    X_tensor = torch.from_numpy(X_model).float()
                    if next(sub_model.parameters()).is_cuda:
                        X_tensor = X_tensor.to(device)
                    
                    # Batched inference
                    batch_size = 32
                    probs_list = []
                    for i in range(0, len(X_tensor), batch_size):
                        batch = X_tensor[i:i+batch_size]
                        logits = sub_model(batch)
                        probs = torch.softmax(logits, dim=-1)
                        probs_list.append(probs.cpu().numpy())
                    
                    model_probs = np.concatenate(probs_list, axis=0)
            
            all_model_predictions.append(model_probs)
        
        # Aggregate predictions using ensemble method
        print("Aggregating ensemble predictions...")
        stacked = np.stack(all_model_predictions, axis=0)  # (num_models, batch, num_classes)
        
        if ensemble_method == "average":
            y_proba = np.mean(stacked, axis=0)
        elif ensemble_method == "weighted_avg":
            if ensemble_weights is None:
                ensemble_weights = [1.0 / len(ensemble_models)] * len(ensemble_models)
            weights = np.array(ensemble_weights).reshape(-1, 1, 1)
            y_proba = np.sum(weights * stacked, axis=0)
            y_proba = y_proba / np.sum(weights)
        elif ensemble_method == "voting":
            # Hard voting: get class predictions and take mode
            class_preds = np.argmax(stacked, axis=-1)  # (num_models, batch)
            y_pred_vote = np.apply_along_axis(
                lambda x: np.bincount(x, minlength=config["model"]["num_classes"]).argmax(),
                axis=0,
                arr=class_preds
            )
            # Convert to probabilities (one-hot)
            y_proba = np.eye(config["model"]["num_classes"])[y_pred_vote]
        else:
            raise ValueError(f"Unknown ensemble method: {ensemble_method}")
        
        y_pred = np.argmax(y_proba, axis=-1)
        
        # Evaluate
        evaluator = Evaluator(
            num_classes=config["model"]["num_classes"],
            class_names=[f"Class_{i}" for i in range(config["model"]["num_classes"])],
        )
        
        metrics = evaluator.evaluate(
            y_true=y_eval,
            y_pred=y_pred,
            y_proba=y_proba,
            save_dir=None,  # No file saving
            split_name="val",
        )
        
        # Print ensemble results
        print("\n" + "=" * 80)
        print("ENSEMBLE EVALUATION RESULTS")
        print("=" * 80)
        print(f"Ensemble Method: {ensemble_method}")
        if ensemble_weights:
            print(f"Model Weights: {ensemble_weights}")
        print(f"\nMetrics:")
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  F1 (macro): {metrics['f1_macro']:.4f}")
        print(f"  F1 (weighted): {metrics['f1_weighted']:.4f}")
        print(f"  Precision (macro): {metrics['precision_macro']:.4f}")
        print(f"  Recall (macro): {metrics['recall_macro']:.4f}")
        print("=" * 80)
        return

    # PyTorch training setup
    device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    
    # Verify and report device
    if device == "cuda":
        if not torch.cuda.is_available():
            print("WARNING: CUDA requested but not available. Falling back to CPU.")
            device = "cpu"
        else:
            print(f"Using GPU: {torch.cuda.get_device_name(0)}")
            print(f"CUDA version: {torch.version.cuda}")
    else:
        print(f"Using device: {device}")

    # Create data loaders
    train_cfg = config["training"]
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=0,  # Set to 0 for Windows compatibility
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        num_workers=0,
    )

    # Compute class weights if needed
    class_weights = None
    if train_cfg.get("class_weighting") and train_cfg["class_weighting"] != "none":
        # Extract all labels from training set
        all_labels = []
        for sample in train_dataset:
            all_labels.append(sample["label"].item())
        all_labels = np.array(all_labels)

        if train_cfg["class_weighting"] == "balanced":
            class_weights = compute_class_weights_from_labels(all_labels, method="balanced")
            class_weights = class_weights.to(device)
        # Could add other weighting schemes here

    # Create optimizer
    optimizer = create_optimizer(
        model,
        optimizer_name=train_cfg["optimizer"],
        learning_rate=train_cfg["learning_rate"],
        weight_decay=train_cfg.get("weight_decay", 0.0),
    )

    # Create loss function
    criterion = create_criterion(
        loss_name=train_cfg["loss"],
        num_classes=config["model"]["num_classes"],
        class_weights=class_weights,
        **train_cfg.get("loss_kwargs", {}),
    )

    # Create trainer (no file saving)
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        run_dir=None,  # No file saving
        early_stopping_patience=train_cfg.get("early_stopping_patience", 10),
        early_stopping_min_delta=train_cfg.get("early_stopping_min_delta", 0.0),
        save_every_n_epochs=train_cfg.get("save_every_n_epochs", 5),
    )

    # Train
    history = trainer.train(num_epochs=train_cfg["num_epochs"])

    # Final evaluation
    print("\nRunning final evaluation...")
    evaluator = Evaluator(
        num_classes=config["model"]["num_classes"],
        class_names=[f"Class_{i}" for i in range(config["model"]["num_classes"])],
    )

    # Collect predictions
    model.eval()
    all_preds = []
    all_labels = []
    all_probas = []

    with torch.no_grad():
        for batch in val_loader:
            features = batch["features"].to(device)
            labels = batch["label"].to(device)

            logits = model(features)
            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(logits, dim=-1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probas.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probas = np.array(all_probas)

    # Evaluate
    metrics = evaluator.evaluate(
        y_true=all_labels,
        y_pred=all_preds,
        y_proba=all_probas,
        save_dir=None,  # No file saving
        split_name="val",
    )

    # Print final results
    print("\n" + "=" * 80)
    print("FINAL EVALUATION RESULTS")
    print("=" * 80)
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"F1 (macro): {metrics['f1_macro']:.4f}")
    print(f"F1 (weighted): {metrics['f1_weighted']:.4f}")
    print(f"Precision (macro): {metrics['precision_macro']:.4f}")
    print(f"Recall (macro): {metrics['recall_macro']:.4f}")
    print("=" * 80)


if __name__ == "__main__":
    main()

