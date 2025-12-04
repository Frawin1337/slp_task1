"""New training pipeline for Transformer, XGBoost-DDK, and LightGBM-eGeMAPS models with ensemble."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from itertools import product

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.datasets import (
    TransformerDataset,
    DDKOnlyDataset,
    eGeMAPSDataset,
)
from src.models import (
    TransformerClassifier,
    XGBoostClassifier,
    LightGBMClassifier,
)
from src.trainer import Trainer, create_optimizer, create_criterion, compute_class_weights_from_labels
from src.evaluator import Evaluator
from src.utils import set_seed, load_config


def load_manifest_data(manifest_path: Path) -> tuple[List[str], List[int], Dict[int, int]]:
    """Load IDs and labels from manifest CSV."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")
    
    df = pd.read_csv(manifest_path)
    ids = df["ID"].tolist() if "ID" in df.columns else df["id"].tolist()
    original_labels = df["Class"].tolist() if "Class" in df.columns else df["class"].tolist()
    
    # Map labels to 0-indexed
    unique_classes = sorted(set(original_labels))
    label_map = {orig: idx for idx, orig in enumerate(unique_classes)}
    labels = [label_map[label] for label in original_labels]
    
    return ids, labels, label_map


def create_dataset(config: Dict, split: str, model_type: str) -> torch.utils.data.Dataset:
    """Create dataset based on model type."""
    data_cfg = config["data"]
    cache_root = Path(data_cfg["cache_root"])
    tasks = data_cfg["tasks"]
    manifest_path = Path(f"data/manifests/wide.{split}.csv")

    # Load IDs and labels
    ids, labels, _ = load_manifest_data(manifest_path)

    if model_type == "transformer":
        model_cfg = config["models"]["transformer"]
        wavlm_layers = model_cfg.get("data", {}).get("wavlm_layers", [10, 11, 12])
        return TransformerDataset(
            cache_root=cache_root,
            split=split,
            tasks=tasks,
            ids=ids,
            labels=labels,
            wavlm_layers=wavlm_layers,
        )
    
    elif model_type == "xgboost_ddk":
        # DDK tasks only
        ddk_tasks = ["rhythmKA", "rhythmPA", "rhythmTA"]
        return DDKOnlyDataset(
            cache_root=cache_root,
            split=split,
            tasks=ddk_tasks,
            ids=ids,
            labels=labels,
        )
    
    elif model_type == "lightgbm_egemaps":
        return eGeMAPSDataset(
            cache_root=cache_root,
            split=split,
            tasks=tasks,
            ids=ids,
            labels=labels,
        )
    
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def create_model(config: Dict, model_type: str, input_dim: Optional[int] = None) -> torch.nn.Module:
    """Create model based on type."""
    models_cfg = config["models"]
    num_classes = config.get("num_classes", 5)
    
    if model_type == "transformer":
        model_cfg = models_cfg["transformer"]
        if input_dim is None:
            raise ValueError("input_dim required for transformer")
        
        # Get projection parameters
        proj_dim = model_cfg.get("proj_dim")
        wavlm_layer_dim = model_cfg.get("input_dim", 768)  # Per WavLM layer
        num_wavlm_layers = len(model_cfg.get("data", {}).get("wavlm_layers", [10, 11, 12]))
        
        return TransformerClassifier(
            input_dim=input_dim,  # Raw input dim (e.g., 2304 = 3 * 768)
            num_classes=num_classes,
            num_encoder_layers=model_cfg.get("num_encoder_layers", 1),
            num_heads=model_cfg.get("num_heads", 4),
            dropout=model_cfg.get("dropout", 0.1),
            feedforward_dim=model_cfg.get("feedforward_dim"),
            proj_dim=proj_dim,
            wavlm_layer_dim=wavlm_layer_dim,
            num_wavlm_layers=num_wavlm_layers,
        )
    
    elif model_type == "xgboost_ddk":
        model_cfg = models_cfg["xgboost_ddk"]
        return XGBoostClassifier(
            n_estimators=model_cfg.get("n_estimators", 300),
            max_depth=model_cfg.get("max_depth", 6),
            learning_rate=model_cfg.get("learning_rate", 0.1),
            subsample=model_cfg.get("subsample", 0.8),
            colsample_bytree=model_cfg.get("colsample_bytree", 0.8),
            random_state=config.get("seed", 42),
        )
    
    elif model_type == "lightgbm_egemaps":
        model_cfg = models_cfg["lightgbm_egemaps"]
        return LightGBMClassifier(
            num_leaves=model_cfg.get("num_leaves", 31),
            learning_rate=model_cfg.get("learning_rate", 0.05),
            min_data_in_leaf=model_cfg.get("min_data_in_leaf", 20),
            feature_fraction=model_cfg.get("feature_fraction", 0.8),
            random_state=config.get("seed", 42),
        )
    
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def infer_input_dim(dataset: torch.utils.data.Dataset, model_type: str) -> int:
    """Infer input dimension from dataset."""
    sample = dataset[0]
    features = sample["features"]
    
    if model_type == "transformer":
        # Features are (8, D) sequence
        return features.shape[-1]
    else:
        # Features are 1D
        if isinstance(features, torch.Tensor):
            return features.shape[-1] if len(features.shape) > 0 else len(features)
        else:
            return len(features)


def train_transformer(config: Dict, device: str, output_dir: Path) -> Tuple[torch.nn.Module, Dict]:
    """Train transformer model."""
    print("\n" + "=" * 80)
    print("TRAINING TRANSFORMER MODEL")
    print("=" * 80)
    
    # Create datasets
    train_dataset = create_dataset(config, config["data"]["train_split"], "transformer")
    val_dataset = create_dataset(config, config["data"]["val_split"], "transformer")
    
    # Infer input dimension
    input_dim = infer_input_dim(train_dataset, "transformer")
    print(f"Inferred input dimension: {input_dim}")
    
    # Infer number of classes
    train_manifest_path = Path(f"data/manifests/wide.{config['data']['train_split']}.csv")
    _, _, label_map = load_manifest_data(train_manifest_path)
    num_classes = len(label_map)
    config["num_classes"] = num_classes
    
    # Create model
    model = create_model(config, "transformer", input_dim=input_dim)
    model.to(device)
    
    # Training config
    train_cfg = config["models"]["transformer"]["training"]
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
    if train_cfg.get("class_weighting") == "balanced":
        all_labels = []
        for sample in train_dataset:
            all_labels.append(sample["label"].item())
        all_labels = np.array(all_labels)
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
    
    # Create evaluator for F1 early stopping
    evaluator = Evaluator(
        num_classes=num_classes,
        class_names=[f"Class_{i}" for i in range(num_classes)],
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        run_dir=None,
        early_stopping_patience=train_cfg.get("early_stopping_patience", 10),
        early_stopping_min_delta=train_cfg.get("early_stopping_min_delta", 0.0),
        save_every_n_epochs=train_cfg.get("save_every_n_epochs", 5),
        early_stopping_metric="f1_macro",
        evaluator=evaluator,
    )
    
    # Train
    history = trainer.train(num_epochs=train_cfg["num_epochs"])
    
    # Save model
    model_dir = output_dir / "transformer"
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_dir / "best.pt")
    print(f"Saved transformer model to {model_dir / 'best.pt'}")
    
    # Evaluate
    metrics, y_true, y_pred = evaluate_model(model, val_dataset, evaluator, device, "transformer")
    
    # Save confusion matrix (absolute counts)
    eval_dir = output_dir / "transformer" / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    cm = evaluator.compute_confusion_matrix(y_true, y_pred, normalize=False)
    evaluator.plot_confusion_matrix(cm, save_path=eval_dir / "confusion_matrix.png", title="Transformer - Confusion Matrix")
    evaluator.save_confusion_matrix_csv(cm, save_path=eval_dir / "confusion_matrix.csv", normalize=False)
    print(f"Saved confusion matrix to {eval_dir}")
    
    return model, metrics


def train_xgboost_ddk(config: Dict, output_dir: Path) -> Tuple[XGBoostClassifier, Dict]:
    """Train XGBoost-DDK model."""
    print("\n" + "=" * 80)
    print("TRAINING XGBOOST-DDK MODEL")
    print("=" * 80)
    
    # Create datasets
    train_dataset = create_dataset(config, config["data"]["train_split"], "xgboost_ddk")
    val_dataset = create_dataset(config, config["data"]["val_split"], "xgboost_ddk")
    
    # Infer number of classes
    train_manifest_path = Path(f"data/manifests/wide.{config['data']['train_split']}.csv")
    _, _, label_map = load_manifest_data(train_manifest_path)
    num_classes = len(label_map)
    config["num_classes"] = num_classes
    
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
    
    # Create model
    model = create_model(config, "xgboost_ddk")
    
    # Apply class weights if needed
    train_cfg = config["models"]["xgboost_ddk"].get("training", {})
    if train_cfg.get("class_weighting") == "balanced":
        from sklearn.utils.class_weight import compute_class_weight
        class_weights = compute_class_weight(
            "balanced", classes=np.unique(y_train), y=y_train
        )
        weight_dict = dict(zip(np.unique(y_train), class_weights))
        sample_weights = np.array([weight_dict[y] for y in y_train])
        model.model.fit(X_train, y_train, sample_weight=sample_weights)
    else:
        model.fit(X_train, y_train)
    
    # Save model
    model_dir = output_dir / "xgboost_ddk"
    model_dir.mkdir(parents=True, exist_ok=True)
    with open(model_dir / "model.json", "wb") as f:
        pickle.dump(model, f)
    print(f"Saved XGBoost-DDK model to {model_dir / 'model.json'}")
    
    # Evaluate
    evaluator = Evaluator(
        num_classes=num_classes,
        class_names=[f"Class_{i}" for i in range(num_classes)],
    )
    y_pred = model.predict(X_val)
    y_proba = model.predict_proba(X_val)
    metrics = evaluator.evaluate(y_true=y_val, y_pred=y_pred, y_proba=y_proba, save_dir=None, split_name="val")
    
    # Save confusion matrix (absolute counts)
    eval_dir = output_dir / "xgboost_ddk" / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    cm = evaluator.compute_confusion_matrix(y_val, y_pred, normalize=False)
    evaluator.plot_confusion_matrix(cm, save_path=eval_dir / "confusion_matrix.png", title="XGBoost-DDK - Confusion Matrix")
    evaluator.save_confusion_matrix_csv(cm, save_path=eval_dir / "confusion_matrix.csv", normalize=False)
    print(f"Saved confusion matrix to {eval_dir}")
    
    return model, metrics


def train_lightgbm_egemaps(config: Dict, output_dir: Path) -> Tuple[LightGBMClassifier, Dict]:
    """Train LightGBM-eGeMAPS model."""
    print("\n" + "=" * 80)
    print("TRAINING LIGHTGBM-EGEMAPS MODEL")
    print("=" * 80)
    
    # Create datasets
    train_dataset = create_dataset(config, config["data"]["train_split"], "lightgbm_egemaps")
    val_dataset = create_dataset(config, config["data"]["val_split"], "lightgbm_egemaps")
    
    # Infer number of classes
    train_manifest_path = Path(f"data/manifests/wide.{config['data']['train_split']}.csv")
    _, _, label_map = load_manifest_data(train_manifest_path)
    num_classes = len(label_map)
    config["num_classes"] = num_classes
    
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
    
    # Create model
    model = create_model(config, "lightgbm_egemaps")
    
    # Apply class weights if needed
    train_cfg = config["models"]["lightgbm_egemaps"].get("training", {})
    if train_cfg.get("class_weighting") == "balanced":
        from sklearn.utils.class_weight import compute_class_weight
        class_weights = compute_class_weight(
            "balanced", classes=np.unique(y_train), y=y_train
        )
        weight_dict = dict(zip(np.unique(y_train), class_weights))
        sample_weights = np.array([weight_dict[y] for y in y_train])
        model.model.fit(X_train, y_train, sample_weight=sample_weights)
    else:
        model.fit(X_train, y_train)
    
    # Save model
    model_dir = output_dir / "lightgbm_egemaps"
    model_dir.mkdir(parents=True, exist_ok=True)
    with open(model_dir / "model.json", "wb") as f:
        pickle.dump(model, f)
    print(f"Saved LightGBM-eGeMAPS model to {model_dir / 'model.json'}")
    
    # Evaluate
    evaluator = Evaluator(
        num_classes=num_classes,
        class_names=[f"Class_{i}" for i in range(num_classes)],
    )
    y_pred = model.predict(X_val)
    y_proba = model.predict_proba(X_val)
    metrics = evaluator.evaluate(y_true=y_val, y_pred=y_pred, y_proba=y_proba, save_dir=None, split_name="val")
    
    # Save confusion matrix (absolute counts)
    eval_dir = output_dir / "lightgbm_egemaps" / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    cm = evaluator.compute_confusion_matrix(y_val, y_pred, normalize=False)
    evaluator.plot_confusion_matrix(cm, save_path=eval_dir / "confusion_matrix.png", title="LightGBM-eGeMAPS - Confusion Matrix")
    evaluator.save_confusion_matrix_csv(cm, save_path=eval_dir / "confusion_matrix.csv", normalize=False)
    print(f"Saved confusion matrix to {eval_dir}")
    
    return model, metrics


def evaluate_model(
    model: torch.nn.Module,
    dataset: torch.utils.data.Dataset,
    evaluator: Evaluator,
    device: str,
    model_type: str,
) -> Tuple[Dict, np.ndarray, np.ndarray]:
    """Evaluate a PyTorch model."""
    model.eval()
    all_preds = []
    all_labels = []
    all_probas = []
    
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    
    with torch.no_grad():
        for batch in loader:
            labels = batch["label"].to(device)
            features = batch["features"].to(device)
            
            if model_type == "transformer":
                # Features are (batch, 8, D)
                logits = model(features)
            else:
                logits = model(features)
            
            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(logits, dim=-1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probas.extend(probs.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probas = np.array(all_probas)
    
    metrics = evaluator.evaluate(
        y_true=all_labels,
        y_pred=all_preds,
        y_proba=all_probas,
        save_dir=None,
        split_name="val",
    )
    
    return metrics, all_labels, all_preds


def grid_search_ensemble_weights(
    models: List,
    model_types: List[str],
    config: Dict,
    device: str,
) -> Tuple[List[float], float, np.ndarray, np.ndarray, np.ndarray]:
    """Grid search for optimal ensemble weights."""
    print("\n" + "=" * 80)
    print("GRID SEARCH FOR ENSEMBLE WEIGHTS")
    print("=" * 80)
    
    # Create validation dataset (use transformer dataset for IDs)
    val_dataset = create_dataset(config, config["data"]["val_split"], "transformer")
    
    # Get predictions from each model
    all_predictions = []
    participant_ids = None
    
    for model, model_type in zip(models, model_types):
        print(f"Getting predictions from {model_type}...")
        
        if model_type == "transformer":
            # PyTorch model
            model.eval()
            loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)
            probs_list = []
            ids_list = []
            
            with torch.no_grad():
                for batch in loader:
                    features = batch["features"].to(device)
                    logits = model(features)
                    probs = torch.softmax(logits, dim=-1)
                    probs_list.append(probs.cpu().numpy())
                    ids_list.extend(batch["id"])
            
            model_probs = np.concatenate(probs_list, axis=0)
            if participant_ids is None:
                participant_ids = ids_list
        
        elif model_type == "xgboost_ddk":
            # XGBoost model
            ddk_dataset = create_dataset(config, config["data"]["val_split"], "xgboost_ddk")
            features = []
            ids_list = []
            for sample in ddk_dataset:
                features.append(sample["features"].numpy())
                ids_list.append(sample["id"])
            
            X = np.array(features)
            model_probs = model.predict_proba(X)
            
            # Aggregate per participant (average if multiple samples per ID)
            participant_probs = {}
            for prob, pid in zip(model_probs, ids_list):
                if pid not in participant_probs:
                    participant_probs[pid] = []
                participant_probs[pid].append(prob)
            
            if participant_ids is None:
                participant_ids = sorted(participant_probs.keys())
            else:
                participant_ids = sorted(set(participant_ids) & set(participant_probs.keys()))
            
            model_probs = np.array([np.mean(participant_probs[pid], axis=0) for pid in participant_ids])
        
        elif model_type == "lightgbm_egemaps":
            # LightGBM model
            egemaps_dataset = create_dataset(config, config["data"]["val_split"], "lightgbm_egemaps")
            features = []
            ids_list = []
            for sample in egemaps_dataset:
                features.append(sample["features"].numpy())
                ids_list.append(sample["id"])
            
            X = np.array(features)
            model_probs = model.predict_proba(X)
            
            # Aggregate per participant
            participant_probs = {}
            for prob, pid in zip(model_probs, ids_list):
                if pid not in participant_probs:
                    participant_probs[pid] = []
                participant_probs[pid].append(prob)
            
            if participant_ids is None:
                participant_ids = sorted(participant_probs.keys())
            else:
                participant_ids = sorted(set(participant_ids) & set(participant_probs.keys()))
            
            model_probs = np.array([np.mean(participant_probs[pid], axis=0) for pid in participant_ids])
        
        all_predictions.append(model_probs)
    
    # Get labels
    manifest_path = Path(f"data/manifests/wide.{config['data']['val_split']}.csv")
    manifest_ids, labels, _ = load_manifest_data(manifest_path)
    id_to_label = {pid: label for pid, label in zip(manifest_ids, labels)}
    y_true = np.array([id_to_label[pid] for pid in participant_ids])
    
    # Grid search
    weight_candidates = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    best_weights = None
    best_f1 = 0.0
    best_y_pred = None
    best_y_proba = None
    
    evaluator = Evaluator(
        num_classes=config["num_classes"],
        class_names=[f"Class_{i}" for i in range(config["num_classes"])],
    )
    
    print("Searching weight combinations...")
    for weights in product(weight_candidates, repeat=len(models)):
        # Normalize weights to sum to 1.0
        weights = np.array(weights)
        weights = weights / weights.sum()
        
        # Weighted average
        stacked = np.stack(all_predictions, axis=0)
        weights_expanded = weights.reshape(-1, 1, 1)
        y_proba = np.sum(weights_expanded * stacked, axis=0)
        
        y_pred = np.argmax(y_proba, axis=-1)
        
        # Evaluate
        metrics = evaluator.compute_metrics(y_true=y_true, y_pred=y_pred, y_proba=y_proba)
        f1_macro = metrics["f1_macro"]
        
        if f1_macro > best_f1:
            best_f1 = f1_macro
            best_weights = weights.tolist()
            # Store best predictions for confusion matrix
            best_y_pred = y_pred
            best_y_proba = y_proba
    
    print(f"Best weights: {best_weights}")
    print(f"Best F1 macro: {best_f1:.4f}")
    
    return best_weights, best_f1, y_true, best_y_pred, best_y_proba


def print_metrics(model_name: str, metrics: Dict):
    """Print evaluation metrics."""
    print(f"\n{model_name} Validation Metrics:")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  F1 (macro): {metrics['f1_macro']:.4f}")
    print(f"  F1 (weighted): {metrics['f1_weighted']:.4f}")
    print(f"  Precision (macro): {metrics['precision_macro']:.4f}")
    print(f"  Recall (macro): {metrics['recall_macro']:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Train new classification pipeline")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file")
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    print(f"Loaded config from {args.config}")

    # Validate paths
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

    # Device
    device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        print("WARNING: CUDA requested but not available. Falling back to CPU.")
        device = "cpu"
    elif device == "cuda":
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print(f"Using device: {device}")

    # Output directory
    output_dir = Path(config.get("output", {}).get("model_dir", "models"))
    output_dir.mkdir(parents=True, exist_ok=True)

    # Train all models
    trained_models = []
    model_types = []
    all_metrics = {}

    # 1. Transformer
    if config["models"]["transformer"].get("enabled", True):
        transformer_model, transformer_metrics = train_transformer(config, device, output_dir)
        trained_models.append(transformer_model)
        model_types.append("transformer")
        all_metrics["transformer"] = transformer_metrics
        print_metrics("Transformer", transformer_metrics)

    # 2. XGBoost-DDK
    if config["models"]["xgboost_ddk"].get("enabled", True):
        xgb_model, xgb_metrics = train_xgboost_ddk(config, output_dir)
        trained_models.append(xgb_model)
        model_types.append("xgboost_ddk")
        all_metrics["xgboost_ddk"] = xgb_metrics
        print_metrics("XGBoost-DDK", xgb_metrics)

    # 3. LightGBM-eGeMAPS
    if config["models"]["lightgbm_egemaps"].get("enabled", True):
        lgb_model, lgb_metrics = train_lightgbm_egemaps(config, output_dir)
        trained_models.append(lgb_model)
        model_types.append("lightgbm_egemaps")
        all_metrics["lightgbm_egemaps"] = lgb_metrics
        print_metrics("LightGBM-eGeMAPS", lgb_metrics)

    # 4. Ensemble grid search
    if config.get("ensemble", {}).get("enabled", True):
        best_weights, best_f1, y_true_ensemble, y_pred_ensemble, y_proba_ensemble = grid_search_ensemble_weights(trained_models, model_types, config, device)
        
        print("\n" + "=" * 80)
        print("ENSEMBLE RESULTS")
        print("=" * 80)
        print(f"Best weights: {best_weights}")
        print(f"Best F1 macro: {best_f1:.4f}")
        
        # Save ensemble weights
        ensemble_config = {
            "weights": best_weights,
            "model_types": model_types,
            "f1_macro": float(best_f1),
        }
        with open(output_dir / "ensemble_config.json", "w") as f:
            json.dump(ensemble_config, f, indent=2)
        
        # Save ensemble confusion matrix
        ensemble_evaluator = Evaluator(
            num_classes=config["num_classes"],
            class_names=[f"Class_{i}" for i in range(config["num_classes"])],
        )
        eval_dir = output_dir / "ensemble" / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        cm = ensemble_evaluator.compute_confusion_matrix(y_true_ensemble, y_pred_ensemble, normalize=False)
        ensemble_evaluator.plot_confusion_matrix(cm, save_path=eval_dir / "confusion_matrix.png", title="Ensemble - Confusion Matrix")
        ensemble_evaluator.save_confusion_matrix_csv(cm, save_path=eval_dir / "confusion_matrix.csv", normalize=False)
        print(f"Saved ensemble confusion matrix to {eval_dir}")


if __name__ == "__main__":
    main()

