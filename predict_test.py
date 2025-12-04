"""Predict classes for test data using trained models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import xgboost as xgb
import lightgbm as lgb

from src.datasets_test import (
    TestWavLMDataset,
    TestMultiTaskWavLMDataset,
    TestCombinedDataset,
    TestTransformerDataset,
    TesteGeMAPSDataset,
    TestDDKOnlyDataset,
)
from src.models import (
    WavLMMLPHead,
    TransformerClassifier,
    XGBoostClassifier,
    LightGBMClassifier,
)


def load_manifest_ids(manifest_path: Path) -> List[str]:
    """Load IDs from test manifest."""
    df = pd.read_csv(manifest_path)
    ids = df["ID"].tolist() if "ID" in df.columns else df["id"].tolist()
    return ids


def load_pytorch_model(model_path: Path, model_type: str, config: Optional[Dict] = None) -> torch.nn.Module:
    """Load PyTorch model from checkpoint."""
    print(f"Loading PyTorch model from {model_path}")
    
    checkpoint = torch.load(model_path, map_location="cpu")
    
    # Extract state dict
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        # Try to get config from checkpoint if available
        if "config" in checkpoint:
            config = checkpoint["config"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
        if "config" in checkpoint:
            config = checkpoint["config"]
    else:
        state_dict = checkpoint
    
    if model_type == "transformer":
        # Infer architecture from state dict if config not provided
        if config is None:
            # Infer num_encoder_layers from state dict keys
            layer_keys = [k for k in state_dict.keys() if "transformer.layers." in k]
            if layer_keys:
                # Get max layer index
                max_layer = max([int(k.split("transformer.layers.")[1].split(".")[0]) for k in layer_keys])
                num_encoder_layers = max_layer + 1
            else:
                num_encoder_layers = 1  # Default to 1 if can't infer
            
            # Infer feedforward_dim from linear1 weight shape
            linear1_key = f"transformer.layers.0.linear1.weight"
            if linear1_key in state_dict:
                feedforward_dim = state_dict[linear1_key].shape[0]
            else:
                feedforward_dim = 512  # Default
            
            # Infer final_dim from cls_token (most reliable) or classifier weight
            if "cls_token" in state_dict:
                final_dim = state_dict["cls_token"].shape[2]  # [1, 1, final_dim]
            elif "classifier.weight" in state_dict:
                final_dim = state_dict["classifier.weight"].shape[1]
            else:
                final_dim = 768  # Default
            
            # Infer num_heads from in_proj_weight (should be 3 * d_model for q, k, v)
            in_proj_key = f"transformer.layers.0.self_attn.in_proj_weight"
            if in_proj_key in state_dict:
                in_proj_dim = state_dict[in_proj_key].shape[0]
                d_model = in_proj_dim // 3
                # Try to infer num_heads (d_model should be divisible by num_heads)
                # Common values: 6, 8, 12
                for num_heads in [6, 8, 12]:
                    if d_model % num_heads == 0:
                        break
                else:
                    num_heads = 6  # Default
            else:
                d_model = final_dim
                num_heads = 6  # Default
            
            # Infer proj_dim and num_wavlm_layers from projection layers
            proj_keys = [k for k in state_dict.keys() if "projection_layers" in k and "weight" in k]
            if proj_keys:
                # Get unique layer indices
                layer_indices = set()
                for k in proj_keys:
                    # Extract layer index from key like "projection_layers.0.weight"
                    parts = k.split(".")
                    if len(parts) >= 2 and parts[1].isdigit():
                        layer_indices.add(int(parts[1]))
                num_wavlm_layers = len(layer_indices) if layer_indices else 3
                
                if num_wavlm_layers > 0:
                    proj_key = f"projection_layers.{min(layer_indices)}.weight"
                    if proj_key in state_dict:
                        # Linear layer: weight shape is [out_features, in_features]
                        # So [256, 768] means Linear(768, 256) - input=768, output=256
                        proj_dim = state_dict[proj_key].shape[0]  # output dimension
                        wavlm_layer_dim = state_dict[proj_key].shape[1]  # input dimension
                    else:
                        wavlm_layer_dim = 768
                        proj_dim = 256
                else:
                    num_wavlm_layers = 3
                    wavlm_layer_dim = 768
                    proj_dim = 256
            else:
                num_wavlm_layers = 3
                wavlm_layer_dim = 768
                proj_dim = 256
            
            # Infer input_dim (before projection)
            input_dim = num_wavlm_layers * wavlm_layer_dim  # e.g., 3 * 768 = 2304
            
            # Infer final_dim (after projection) from cls_token or classifier
            if "cls_token" in state_dict:
                final_dim = state_dict["cls_token"].shape[2]  # [1, 1, final_dim]
            elif "classifier.weight" in state_dict:
                final_dim = state_dict["classifier.weight"].shape[1]
            else:
                # If projection exists, final_dim = proj_dim * num_wavlm_layers
                final_dim = proj_dim * num_wavlm_layers if proj_keys else final_dim
            
            # Infer num_classes from classifier
            if "classifier.weight" in state_dict:
                num_classes = state_dict["classifier.weight"].shape[0]
            else:
                num_classes = 5  # Default
            
            config = {
                "input_dim": input_dim,
                "num_classes": num_classes,
                "num_encoder_layers": num_encoder_layers,
                "num_heads": num_heads,
                "dropout": 0.1,  # Default, can't infer easily
                "feedforward_dim": feedforward_dim,
                "wavlm_layer_dim": wavlm_layer_dim,
                "num_wavlm_layers": num_wavlm_layers,
                "proj_dim": proj_dim,
            }
            print(f"Inferred model config from checkpoint:")
            print(f"  num_encoder_layers: {num_encoder_layers}")
            print(f"  feedforward_dim: {feedforward_dim}")
            print(f"  num_heads: {num_heads}")
            print(f"  proj_dim: {proj_dim}")
            print(f"  num_classes: {num_classes}")
        
        model = TransformerClassifier(
            input_dim=config["input_dim"],
            num_classes=config["num_classes"],
            num_encoder_layers=config.get("num_encoder_layers", 1),
            num_heads=config.get("num_heads", 6),
            dropout=config.get("dropout", 0.1),
            feedforward_dim=config.get("feedforward_dim", 512),
            proj_dim=config.get("proj_dim", 256),
            wavlm_layer_dim=config.get("wavlm_layer_dim", 768),
            num_wavlm_layers=config.get("num_wavlm_layers", 3),
        )
        
        # Load state dict
        model.load_state_dict(state_dict, strict=False)
    
    elif model_type == "wavlm_mlp":
        # Load WavLM MLP model
        if config is None:
            config = {
                "input_dim": 6144,  # 8 tasks * 768 (default)
                "num_classes": 5,
                "hidden_dims": [1024, 512, 256],
                "dropout": 0.2,
                "activation": "gelu",
            }
        
        model = WavLMMLPHead(
            input_dim=config["input_dim"],
            num_classes=config["num_classes"],
            hidden_dims=config.get("hidden_dims", [1024, 512, 256]),
            dropout=config.get("dropout", 0.2),
            activation=config.get("activation", "gelu"),
        )
        
        # Load state dict
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            model.load_state_dict(checkpoint["state_dict"])
        else:
            model.load_state_dict(checkpoint)
    
    else:
        raise ValueError(f"Unknown PyTorch model type: {model_type}")
    
    model.eval()
    return model


def load_xgboost_model(model_path: Path) -> XGBoostClassifier:
    """Load XGBoost model.
    
    Models are typically saved as pickle files, so we try pickle first.
    Falls back to native XGBoost formats (JSON, binary) if pickle fails.
    """
    print(f"Loading XGBoost model from {model_path}")
    
    if not model_path.exists():
        raise FileNotFoundError(f"XGBoost model file not found: {model_path}")
    
    # Try pickle first (since models are saved as pickle in train_new.py)
    try:
        import pickle
        with open(model_path, 'rb') as f:
            # Check if it's a pickle file by reading first bytes
            first_bytes = f.read(2)
            f.seek(0)
            if first_bytes in (b'\x80\x02', b'\x80\x03', b'\x80\x04', b'\x80\x05'):
                model = pickle.load(f)
                if isinstance(model, (xgb.XGBClassifier, XGBoostClassifier)):
                    print("  Loaded XGBoost model from pickle format")
                    return model
                # If it's a wrapped model, try to extract it
                if hasattr(model, 'model'):
                    return model
    except Exception as pickle_err:
        # Not a pickle file or pickle loading failed, try native formats
        pass
    
    # Try native XGBoost formats (JSON, binary, UBJSON)
    try:
        booster = xgb.Booster()
        booster.load_model(str(model_path))
        
        # Wrap in XGBoostClassifier for compatibility
        model = XGBoostClassifier()
        model.model = booster
        print("  Loaded XGBoost model from native format (JSON/binary)")
        return model
    except Exception as e:
        error_type = type(e).__name__
        error_msg = str(e)
        file_size = model_path.stat().st_size
        
        raise ValueError(
            f"Failed to load XGBoost model from {model_path}.\n"
            f"Tried both pickle and native formats.\n"
            f"Error type: {error_type}\n"
            f"Error message: {error_msg}\n"
            f"The file might be corrupted, in an unsupported format, or saved with a different XGBoost version.\n"
            f"File size: {file_size} bytes"
        )


def load_lightgbm_model(model_path: Path) -> LightGBMClassifier:
    """Load LightGBM model.
    
    Models are typically saved as pickle files, so we try pickle first.
    Falls back to native LightGBM formats (JSON, text) if pickle fails.
    """
    print(f"Loading LightGBM model from {model_path}")
    
    if not model_path.exists():
        raise FileNotFoundError(f"LightGBM model file not found: {model_path}")
    
    # Try pickle first (since models are saved as pickle in train_new.py)
    try:
        import pickle
        with open(model_path, 'rb') as f:
            # Check if it's a pickle file by reading first bytes
            first_bytes = f.read(2)
            f.seek(0)
            if first_bytes in (b'\x80\x02', b'\x80\x03', b'\x80\x04', b'\x80\x05'):
                model = pickle.load(f)
                if isinstance(model, (lgb.LGBMClassifier, LightGBMClassifier)):
                    print("  Loaded LightGBM model from pickle format")
                    return model
                # If it's a Booster wrapped in something, extract it
                if hasattr(model, 'model') and isinstance(model.model, lgb.Booster):
                    return model
    except Exception as pickle_err:
        # Not a pickle file or pickle loading failed, try native formats
        pass
    
    # Try native LightGBM formats (JSON, text)
    try:
        booster = lgb.Booster(model_file=str(model_path))
        # Wrap in LightGBMClassifier for compatibility
        model = LightGBMClassifier()
        model.model = booster
        print("  Loaded LightGBM model from native format (JSON/text)")
        return model
    except Exception as e:
        error_type = type(e).__name__
        error_msg = str(e)
        file_size = model_path.stat().st_size
        
        raise ValueError(
            f"Failed to load LightGBM model from {model_path}.\n"
            f"Tried both pickle and native formats.\n"
            f"Error type: {error_type}\n"
            f"Error message: {error_msg}\n"
            f"The file might be corrupted, in an unsupported format, or saved with a different LightGBM version.\n"
            f"File size: {file_size} bytes"
        )


def predict_with_pytorch(
    model: torch.nn.Module,
    dataset: torch.utils.data.Dataset,
    device: str,
    batch_size: int = 32,
) -> tuple[np.ndarray, List[str]]:
    """Run inference with PyTorch model."""
    model.to(device)
    model.eval()
    
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    all_preds = []
    all_ids = []
    
    with torch.no_grad():
        for batch in dataloader:
            ids = batch["id"]
            
            # Handle different input formats
            if "features" in batch:
                features = batch["features"].to(device)
                logits = model(features)
            elif "wavlm_features" in batch and "ddk_features" in batch:
                wavlm_features = batch["wavlm_features"].to(device)
                ddk_features = batch["ddk_features"].to(device)
                logits = model(wavlm_features, ddk_features)
            else:
                raise ValueError("Unknown batch format")
            
            preds = torch.argmax(logits, dim=-1)
            
            # Debug: Check logits shape to verify num_classes
            if len(all_preds) == 0:  # Only print once
                print(f"  Model logits shape: {logits.shape}")
                print(f"  Expected num_classes: {logits.shape[-1]}")
                if logits.shape[-1] != 5:
                    print(f"  ⚠️  WARNING: Model has {logits.shape[-1]} classes, expected 5!")
                
                # Show sample logits to understand class probabilities
                sample_logits = logits[0].cpu().numpy()
                probs = torch.softmax(logits[0], dim=-1).cpu().numpy()
                print(f"  Sample logits (first sample): {sample_logits}")
                print(f"  Sample probabilities (first sample): {probs}")
                print(f"  Predicted class: {preds[0].item()}")
            
            # Convert to numpy and ensure integer type in valid range [0, 4]
            preds_np = preds.cpu().numpy().astype(np.int32)
            
            # Validate predictions: check for NaN and out-of-range values
            if np.any(np.isnan(preds_np)):
                nan_count = np.sum(np.isnan(preds_np))
                raise ValueError(f"PyTorch model produced {nan_count} NaN predictions! Check model and input data.")
            
            if np.any(preds_np < 0) or np.any(preds_np >= 5):
                invalid = preds_np[(preds_np < 0) | (preds_np >= 5)]
                raise ValueError(f"PyTorch model produced out-of-range predictions: {invalid}. Expected range [0, 4].")
            
            all_preds.extend(preds_np)
            all_ids.extend(ids)
    
    # Ensure final array is integer type
    all_preds_array = np.array(all_preds, dtype=np.int32)
    return all_preds_array, all_ids


def predict_with_xgboost(
    model: XGBoostClassifier,
    dataset: torch.utils.data.Dataset,
) -> tuple[np.ndarray, List[str]]:
    """Run inference with XGBoost model."""
    # Extract features
    features = []
    ids = []
    
    for sample in dataset:
        feat = sample["features"]
        if isinstance(feat, torch.Tensor):
            feat = feat.numpy()
        features.append(feat)
        ids.append(sample["id"])
    
    X = np.array(features)
    
    # Predict
    proba = None
    if hasattr(model.model, "predict"):
        # XGBClassifier interface
        preds = model.model.predict(X)
        # Debug: Check if we get probabilities
        if hasattr(model.model, "predict_proba"):
            proba = model.model.predict_proba(X)
            if len(preds) > 0:
                print(f"  XGBoost predict_proba shape: {proba.shape}")
                print(f"  Expected num_classes: {proba.shape[-1]}")
                if proba.shape[-1] != 5:
                    print(f"  ⚠️  WARNING: XGBoost has {proba.shape[-1]} classes, expected 5!")
                else:
                    # Show sample probabilities
                    print(f"  Sample probabilities (first sample): {proba[0]}")
                    print(f"  Predicted class: {preds[0]}")
                    # Show average probabilities per class
                    avg_probs = proba.mean(axis=0)
                    print(f"  Average probabilities per class: {avg_probs}")
    else:
        # Booster interface
        dmat = xgb.DMatrix(X)
        preds_proba = model.model.predict(dmat)
        proba = preds_proba
        if len(preds_proba.shape) > 1:
            print(f"  XGBoost Booster predict shape: {preds_proba.shape}")
            print(f"  Expected num_classes: {preds_proba.shape[-1]}")
            if preds_proba.shape[-1] != 5:
                print(f"  ⚠️  WARNING: XGBoost Booster has {preds_proba.shape[-1]} classes, expected 5!")
            else:
                # Show sample probabilities
                print(f"  Sample probabilities (first sample): {preds_proba[0]}")
                # Show average probabilities per class
                avg_probs = preds_proba.mean(axis=0)
                print(f"  Average probabilities per class: {avg_probs}")
        preds = np.argmax(preds_proba, axis=1)
    
    # Convert to integer type and validate
    preds = preds.astype(np.int32)
    
    # Validate predictions: check for NaN and out-of-range values
    if np.any(np.isnan(preds)):
        nan_count = np.sum(np.isnan(preds))
        raise ValueError(f"XGBoost model produced {nan_count} NaN predictions! Check model and input data.")
    
    if np.any(preds < 0) or np.any(preds >= 5):
        invalid = preds[(preds < 0) | (preds >= 5)]
        raise ValueError(f"XGBoost model produced out-of-range predictions: {invalid}. Expected range [0, 4].")
    
    return preds, ids


def predict_with_lightgbm(
    model: LightGBMClassifier,
    dataset: torch.utils.data.Dataset,
) -> tuple[np.ndarray, List[str]]:
    """Run inference with LightGBM model."""
    # Extract features
    features = []
    ids = []
    
    for sample in dataset:
        feat = sample["features"]
        if isinstance(feat, torch.Tensor):
            feat = feat.numpy()
        features.append(feat)
        ids.append(sample["id"])
    
    X = np.array(features)
    
    # Convert to DataFrame with feature names to avoid warnings
    # Try to get feature names from model if available
    feature_names = None
    if hasattr(model.model, "feature_name_"):
        feature_names = model.model.feature_name_
    elif hasattr(model.model, "feature_name"):
        feature_names = model.model.feature_name
    
    # If we have feature names and they match the number of features, use DataFrame
    if feature_names is not None and len(feature_names) == X.shape[1]:
        X_df = pd.DataFrame(X, columns=feature_names)
    else:
        # Use generic feature names or numpy array
        # LightGBM will work with numpy array but may show warnings
        X_df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
    
    # Predict
    proba = None
    if hasattr(model.model, "predict"):
        # LGBMClassifier interface
        preds = model.model.predict(X_df)
        # Debug: Check if we get probabilities
        if hasattr(model.model, "predict_proba"):
            proba = model.model.predict_proba(X_df)
            if len(preds) > 0:
                print(f"  LightGBM predict_proba shape: {proba.shape}")
                print(f"  Expected num_classes: {proba.shape[-1]}")
                if proba.shape[-1] != 5:
                    print(f"  ⚠️  WARNING: LightGBM has {proba.shape[-1]} classes, expected 5!")
                else:
                    # Show sample probabilities
                    print(f"  Sample probabilities (first sample): {proba[0]}")
                    print(f"  Predicted class: {preds[0]}")
                    # Show average probabilities per class
                    avg_probs = proba.mean(axis=0)
                    print(f"  Average probabilities per class: {avg_probs}")
    else:
        # Booster interface - use numpy array directly
        preds_proba = model.model.predict(X)
        proba = preds_proba
        if len(preds_proba.shape) > 1:
            print(f"  LightGBM Booster predict shape: {preds_proba.shape}")
            print(f"  Expected num_classes: {preds_proba.shape[-1]}")
            if preds_proba.shape[-1] != 5:
                print(f"  ⚠️  WARNING: LightGBM Booster has {preds_proba.shape[-1]} classes, expected 5!")
            else:
                # Show sample probabilities
                print(f"  Sample probabilities (first sample): {preds_proba[0]}")
                # Show average probabilities per class
                avg_probs = preds_proba.mean(axis=0)
                print(f"  Average probabilities per class: {avg_probs}")
        preds = np.argmax(preds_proba, axis=1)
    
    # Convert to integer type and validate
    preds = preds.astype(np.int32)
    
    # Validate predictions: check for NaN and out-of-range values
    if np.any(np.isnan(preds)):
        nan_count = np.sum(np.isnan(preds))
        raise ValueError(f"LightGBM model produced {nan_count} NaN predictions! Check model and input data.")
    
    if np.any(preds < 0) or np.any(preds >= 5):
        invalid = preds[(preds < 0) | (preds >= 5)]
        raise ValueError(f"LightGBM model produced out-of-range predictions: {invalid}. Expected range [0, 4].")
    
    return preds, ids


def load_label_map(train_manifest_path: Path) -> Dict[int, int]:
    """Load the label map from training data and create inverse mapping.
    
    Args:
        train_manifest_path: Path to training manifest CSV
        
    Returns:
        inverse_map: Dictionary mapping model class (0-4) to original class (1-5)
    """
    # Import the function from train.py
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from train import load_manifest_data
    
    _, _, label_map = load_manifest_data(train_manifest_path)
    
    # Create inverse: {model_class: original_class}
    # label_map is {original_class: model_class}
    # inverse_map is {model_class: original_class}
    inverse_map = {idx: orig for orig, idx in label_map.items()}
    
    print(f"\nLoaded label map from training data:")
    print(f"  Original classes in training: {sorted(label_map.keys())}")
    print(f"  Model classes (0-indexed): {sorted(inverse_map.keys())}")
    print(f"  Mapping (Model → Original):")
    for model_cls in sorted(inverse_map.keys()):
        orig_cls = inverse_map[model_cls]
        print(f"    {model_cls} → {orig_cls}")
    
    # Verify we have all 5 classes
    expected_model_classes = set(range(len(label_map)))
    actual_model_classes = set(inverse_map.keys())
    if expected_model_classes != actual_model_classes:
        print(f"\n⚠️  WARNING: Missing model classes in inverse map!")
        print(f"  Expected: {sorted(expected_model_classes)}")
        print(f"  Actual: {sorted(actual_model_classes)}")
        missing = sorted(expected_model_classes - actual_model_classes)
        print(f"  Missing: {missing}")
        # Add missing mappings with fallback
        for cls in missing:
            # Try to infer from label_map
            if cls < len(label_map):
                # Find original class that maps to this model class
                for orig, model_cls_val in label_map.items():
                    if model_cls_val == cls:
                        inverse_map[cls] = orig
                        print(f"  Added fallback: {cls} → {orig}")
                        break
                else:
                    # If not found, use simple +1
                    inverse_map[cls] = cls + 1
                    print(f"  Added fallback: {cls} → {cls + 1} (simple +1)")
    
    # Verify we have all original classes 1-5
    expected_orig_classes = set(range(1, 6))
    actual_orig_classes = set(inverse_map.values())
    if expected_orig_classes != actual_orig_classes:
        print(f"\n⚠️  WARNING: Not all original classes (1-5) are in the mapping!")
        print(f"  Expected: {sorted(expected_orig_classes)}")
        print(f"  Actual: {sorted(actual_orig_classes)}")
        missing_orig = sorted(expected_orig_classes - actual_orig_classes)
        print(f"  Missing: {missing_orig}")
        # This is more serious - we need to ensure all 5 classes are mappable
        # Check if we can infer from existing mappings
        if len(inverse_map) < 5:
            print(f"  Attempting to complete mapping...")
            # Fill in gaps
            for model_cls in range(5):
                if model_cls not in inverse_map:
                    # Use simple +1 as fallback
                    inverse_map[model_cls] = model_cls + 1
                    print(f"    Added: {model_cls} → {model_cls + 1} (fallback)")
    else:
        print(f"\n✓ All 5 original classes (1-5) are in the mapping")
    
    # Final verification: ensure we have exactly 5 mappings
    if len(inverse_map) != 5:
        print(f"\n⚠️  WARNING: Inverse map has {len(inverse_map)} entries, expected 5!")
        # Ensure we have at least mappings for 0-4
        for model_cls in range(5):
            if model_cls not in inverse_map:
                inverse_map[model_cls] = model_cls + 1
                print(f"  Added missing mapping: {model_cls} → {model_cls + 1}")
    
    print(f"\n✓ Final inverse map has {len(inverse_map)} entries covering classes 0-4")
    print()
    
    return inverse_map


def remap_classes(predictions: np.ndarray, inverse_label_map: Optional[Dict[int, int]] = None) -> np.ndarray:
    """Remap classes from model classes (0-4) to original classes using the training label map.
    
    Args:
        predictions: Model predictions (0-indexed)
        inverse_label_map: Optional inverse label map. If None, uses simple +1 mapping.
    
    Returns:
        Remapped predictions to original class labels
    """
    # Convert to integer type and validate
    predictions = predictions.astype(np.int32)
    
    # Validate predictions: check for NaN and out-of-range values
    if np.any(np.isnan(predictions)):
        nan_count = np.sum(np.isnan(predictions))
        raise ValueError(f"remap_classes: Found {nan_count} NaN values in predictions! Check previous steps.")
    
    if np.any(predictions < 0) or np.any(predictions >= 5):
        invalid = predictions[(predictions < 0) | (predictions >= 5)]
        raise ValueError(f"remap_classes: Found out-of-range predictions: {invalid}. Expected range [0, 4].")
    
    if inverse_label_map is None:
        # Fallback to simple +1 mapping if no label map provided
        remapped = predictions + 1
    else:
        # Use inverse label map to convert model classes back to original classes
        # Ensure all predictions are valid keys in the map
        remapped = np.array([
            inverse_label_map.get(int(pred), pred + 1) 
            for pred in predictions
        ], dtype=np.int32)
    
    # Validate remapped predictions: should be in range [1, 5]
    if np.any(np.isnan(remapped)):
        nan_count = np.sum(np.isnan(remapped))
        raise ValueError(f"remap_classes: Remapping produced {nan_count} NaN values! Check inverse_label_map.")
    
    if np.any(remapped < 1) or np.any(remapped > 5):
        invalid = remapped[(remapped < 1) | (remapped > 5)]
        raise ValueError(f"remap_classes: Remapping produced out-of-range values: {invalid}. Expected range [1, 5].")
    
    return remapped


def verify_class_distribution(manifest_path: Path):
    """Verify that class distribution matches expectations (class 5 >> class 1).
    
    For test data, classes may be NaN (empty), which is expected and handled gracefully.
    """
    from collections import Counter
    
    df = pd.read_csv(manifest_path)
    
    # Check if Class column exists
    if "Class" not in df.columns and "class" not in df.columns:
        print("\n" + "="*50)
        print("CLASS DISTRIBUTION VERIFICATION")
        print("="*50)
        print("No 'Class' column found in manifest - skipping verification (expected for test data)")
        print("="*50 + "\n")
        return {}
    
    classes = df["Class"].tolist() if "Class" in df.columns else df["class"].tolist()
    
    # Filter out NaN values (test data may have empty class column)
    valid_classes = [c for c in classes if pd.notna(c)]
    nan_count = len(classes) - len(valid_classes)
    
    if len(valid_classes) == 0:
        print("\n" + "="*50)
        print("CLASS DISTRIBUTION VERIFICATION")
        print("="*50)
        print(f"Total samples: {len(classes)}")
        print(f"All classes are NaN/empty - this is expected for test data")
        print("Skipping class distribution verification")
        print("="*50 + "\n")
        return {}
    
    class_counts = Counter(valid_classes)
    
    print("\n" + "="*50)
    print("CLASS DISTRIBUTION VERIFICATION")
    print("="*50)
    print(f"Total samples: {len(classes)}")
    if nan_count > 0:
        print(f"Samples with NaN/empty class: {nan_count} (expected for test data)")
    print(f"Valid samples with classes: {len(valid_classes)}")
    print("\nClass counts:")
    for cls in sorted(class_counts.keys()):
        count = class_counts[cls]
        pct = (count / len(valid_classes)) * 100
        severity = "Most Severe" if cls == 1 else "Healthy" if cls == 5 else ""
        print(f"  Class {cls}: {count:3d} ({pct:5.1f}%) {severity}")
    
    print("\nExpected: Class 5 (healthy) should be most common")
    most_common = max(class_counts, key=class_counts.get)
    print(f"Actual: Class {most_common} is most common")
    
    if most_common != 5:
        print("⚠️  WARNING: Class 5 is not the most common class!")
    else:
        print("✓ Class distribution looks correct")
    print("="*50 + "\n")
    
    return class_counts


def aggregate_predictions(
    all_predictions: List[tuple[np.ndarray, List[str]]],
    weights: Optional[List[float]] = None,
    method: str = "weighted_avg",
) -> tuple[np.ndarray, List[str]]:
    """Aggregate predictions from multiple models."""
    if len(all_predictions) == 1:
        return all_predictions[0]
    
    # Get common IDs (intersection of all ID lists)
    all_id_sets = [set(ids) for _, ids in all_predictions]
    common_ids = set.intersection(*all_id_sets)
    common_ids = sorted(list(common_ids))
    
    print(f"Aggregating predictions for {len(common_ids)} common IDs")
    
    # Align predictions to common IDs
    aligned_preds = []
    for preds, ids in all_predictions:
        # Ensure predictions are integers
        preds = preds.astype(np.int32)
        
        # Validate predictions before alignment
        if np.any(np.isnan(preds)):
            nan_count = np.sum(np.isnan(preds))
            raise ValueError(f"Aggregation: Found {nan_count} NaN values in predictions from model. Check model outputs.")
        
        if np.any(preds < 0) or np.any(preds >= 5):
            invalid = preds[(preds < 0) | (preds >= 5)]
            raise ValueError(f"Aggregation: Found out-of-range predictions: {invalid}. Expected range [0, 4].")
        
        id_to_idx = {pid: idx for idx, pid in enumerate(ids)}
        aligned = np.array([preds[id_to_idx[pid]] for pid in common_ids], dtype=np.int32)
        aligned_preds.append(aligned)
    
    # Aggregate
    if method == "weighted_avg" or method == "average":
        if weights is None:
            weights = [1.0 / len(aligned_preds)] * len(aligned_preds)
        
        # For class predictions, use voting with weights
        # Convert to one-hot, weight, then take argmax
        # Find max class value across all predictions (should be 4 for 5 classes: 0-4)
        max_class = max([int(np.max(p)) for p in aligned_preds])
        num_classes = max_class + 1
        
        if num_classes > 5:
            raise ValueError(f"Aggregation: Found predictions with class >= 5. Max class: {max_class}. Expected range [0, 4].")
        
        weighted_votes = np.zeros((len(common_ids), num_classes))
        
        for preds, weight in zip(aligned_preds, weights):
            for i, pred in enumerate(preds):
                pred_int = int(pred)
                if pred_int < 0 or pred_int >= num_classes:
                    raise ValueError(f"Aggregation: Invalid prediction {pred_int} at index {i}. Expected range [0, {num_classes-1}].")
                weighted_votes[i, pred_int] += weight
        
        aggregated = np.argmax(weighted_votes, axis=1).astype(np.int32)
    
    elif method == "voting":
        # Hard voting
        stacked = np.stack(aligned_preds, axis=0)
        aggregated = np.apply_along_axis(
            lambda x: np.bincount(x.astype(int), minlength=5).argmax(),
            axis=0,
            arr=stacked
        ).astype(np.int32)
    
    else:
        raise ValueError(f"Unknown aggregation method: {method}")
    
    # Final validation of aggregated predictions
    if np.any(np.isnan(aggregated)):
        nan_count = np.sum(np.isnan(aggregated))
        raise ValueError(f"Aggregation: Final aggregated predictions contain {nan_count} NaN values!")
    
    if np.any(aggregated < 0) or np.any(aggregated >= 5):
        invalid = aggregated[(aggregated < 0) | (aggregated >= 5)]
        raise ValueError(f"Aggregation: Final aggregated predictions contain out-of-range values: {invalid}. Expected range [0, 4].")
    
    return aggregated, common_ids


def main():
    parser = argparse.ArgumentParser(description="Predict classes for test data")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/manifests/wide.test.csv"),
        help="Path to test manifest CSV",
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=Path("cache"),
        help="Cache root directory",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("models"),
        help="Directory containing trained models",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("predictions_test.csv"),
        help="Output CSV file path",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for PyTorch models",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for PyTorch inference",
    )
    parser.add_argument(
        "--use-ensemble",
        action="store_true",
        help="Use ensemble predictions (load from ensemble_config.json)",
    )
    args = parser.parse_args()
    
    # Load test IDs
    print(f"Loading test manifest from {args.manifest}")
    test_ids = load_manifest_ids(args.manifest)
    print(f"Found {len(test_ids)} test samples")
    
    # Verify class distribution in test data (if available)
    verify_class_distribution(args.manifest)
    
    # Load training label map for correct class remapping
    train_manifest_path = args.manifest.parent / "wide.train.csv"
    if not train_manifest_path.exists():
        # Try alternative path
        train_manifest_path = Path("data/manifests/wide.train.csv")
    
    if train_manifest_path.exists():
        print(f"Loading label map from training manifest: {train_manifest_path}")
        inverse_label_map = load_label_map(train_manifest_path)
    else:
        print(f"WARNING: Training manifest not found at {train_manifest_path}")
        print("Using simple +1 mapping (may be incorrect if classes are not [1,2,3,4,5])")
        inverse_label_map = None
    
    # Load ensemble config if using ensemble
    if args.use_ensemble:
        ensemble_config_path = args.models_dir / "ensemble_config.json"
        if ensemble_config_path.exists():
            with open(ensemble_config_path, "r") as f:
                ensemble_config = json.load(f)
            print(f"Loaded ensemble config: {ensemble_config}")
        else:
            print("WARNING: ensemble_config.json not found, using individual models")
            args.use_ensemble = False
    
    # Load models and get predictions
    all_predictions = []
    
    if args.use_ensemble and ensemble_config:
        # Load all models in ensemble
        model_types = ensemble_config["model_types"]
        weights = ensemble_config.get("weights", None)
        method = "weighted_avg" if weights else "average"
        
        for model_type in model_types:
            if model_type == "transformer":
                model_path = args.models_dir / "transformer" / "best.pt"
                if not model_path.exists():
                    print(f"WARNING: Model not found: {model_path}, skipping")
                    continue
                
                model = load_pytorch_model(model_path, "transformer")
                
                # Create transformer dataset (8 tasks, sequence format)
                tasks = ["phonationA", "phonationE", "phonationI", "phonationO", "phonationU", "rhythmKA", "rhythmPA", "rhythmTA"]
                dataset = TestTransformerDataset(
                    cache_root=args.cache_root,
                    split="test",
                    tasks=tasks,
                    ids=test_ids,
                    wavlm_layers=[10, 11, 12],  # Default: last 3 layers
                )
                
                preds, ids = predict_with_pytorch(model, dataset, args.device, args.batch_size)
                all_predictions.append((preds, ids))
            
            elif model_type == "xgboost_ddk":
                model_path = args.models_dir / "xgboost_ddk" / "model.json"
                if not model_path.exists():
                    print(f"WARNING: Model not found: {model_path}, skipping")
                    continue
                
                model = load_xgboost_model(model_path)
                
                # Create DDK dataset (rhythm tasks only) - aggregate all 3 tasks per ID
                tasks = ["rhythmKA", "rhythmPA", "rhythmTA"]
                dataset = TestDDKOnlyDataset(
                    cache_root=args.cache_root,
                    split="test",
                    tasks=tasks,
                    ids=test_ids,
                )
                
                preds, ids = predict_with_xgboost(model, dataset)
                all_predictions.append((preds, ids))
            
            elif model_type == "lightgbm_egemaps":
                model_path = args.models_dir / "lightgbm_egemaps" / "model.json"
                if not model_path.exists():
                    print(f"WARNING: Model not found: {model_path}, skipping")
                    continue
                
                model = load_lightgbm_model(model_path)
                
                # Create eGeMAPS dataset (all 8 tasks)
                tasks = ["phonationA", "phonationE", "phonationI", "phonationO", "phonationU", "rhythmKA", "rhythmPA", "rhythmTA"]
                dataset = TesteGeMAPSDataset(
                    cache_root=args.cache_root,
                    split="test",
                    tasks=tasks,
                    ids=test_ids,
                )
                
                preds, ids = predict_with_lightgbm(model, dataset)
                all_predictions.append((preds, ids))
        
        # Aggregate predictions
        if len(all_predictions) > 0:
            aggregated_preds, aggregated_ids = aggregate_predictions(
                all_predictions,
                weights=weights,
                method=method,
            )
        else:
            raise ValueError("No models loaded for ensemble prediction")
    
    else:
        # Use single model (default: transformer)
        model_path = args.models_dir / "transformer" / "best.pt"
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        model = load_pytorch_model(model_path, "transformer")
        
        # Create transformer dataset
        tasks = ["phonationA", "phonationE", "phonationI", "phonationO", "phonationU", "rhythmKA", "rhythmPA", "rhythmTA"]
        dataset = TestTransformerDataset(
            cache_root=args.cache_root,
            split="test",
            tasks=tasks,
            ids=test_ids,
            wavlm_layers=[10, 11, 12],
        )
        
        aggregated_preds, aggregated_ids = predict_with_pytorch(model, dataset, args.device, args.batch_size)
    
    # Debug: Show raw model predictions (0-4)
    print("\n" + "="*50)
    print("RAW MODEL PREDICTIONS (before remapping)")
    print("="*50)
    from collections import Counter
    raw_pred_counts = Counter(aggregated_preds)
    print(f"Total predictions: {len(aggregated_preds)}")
    print("Raw model class distribution (0-indexed):")
    for cls in sorted(raw_pred_counts.keys()):
        count = raw_pred_counts[cls]
        pct = (count / len(aggregated_preds)) * 100
        print(f"  Model Class {cls}: {count:3d} ({pct:5.1f}%)")
    
    # Check if all 5 classes are predicted
    predicted_classes = set(aggregated_preds)
    expected_classes = set(range(5))  # 0, 1, 2, 3, 4
    missing_classes = expected_classes - predicted_classes
    if missing_classes:
        print(f"\n⚠️  WARNING: Model did not predict classes: {sorted(missing_classes)}")
        print(f"  This suggests the models are too conservative and tend toward the most common training class.")
        print(f"  Possible causes:")
        print(f"    1. Class weighting not enabled during training")
        print(f"    2. Models not properly trained to distinguish all 5 classes")
        print(f"    3. Test data distribution differs significantly from training data")
        print(f"    4. Models need retraining with better class balancing")
    else:
        print(f"\n✓ Model predicted all 5 classes (0-4)")
    print("="*50 + "\n")
    
    # Verify inverse_label_map has all mappings
    if inverse_label_map is not None:
        print("Verifying inverse label map:")
        print(f"  Inverse map keys (model classes): {sorted(inverse_label_map.keys())}")
        print(f"  Inverse map values (original classes): {sorted(inverse_label_map.values())}")
        
        # Check if all predicted classes are in the map
        missing_in_map = predicted_classes - set(inverse_label_map.keys())
        if missing_in_map:
            print(f"  ⚠️  WARNING: Predicted classes {sorted(missing_in_map)} not in inverse map!")
            print(f"  Adding fallback mappings...")
            # Add fallback: if not in map, use simple +1
            for cls in missing_in_map:
                inverse_label_map[cls] = cls + 1
                print(f"    Model Class {cls} → Original Class {cls + 1} (fallback)")
        print()
    
    # Remap classes using training label map
    print("Remapping classes from model classes to original classes")
    remapped_preds = remap_classes(aggregated_preds, inverse_label_map)
    
    # Debug: Show remapped predictions (1-5)
    print("\n" + "="*50)
    print("REMAPPED PREDICTIONS (after remapping)")
    print("="*50)
    remapped_counts = Counter(remapped_preds)
    print(f"Total predictions: {len(remapped_preds)}")
    print("Remapped class distribution (1-indexed):")
    for cls in sorted(remapped_counts.keys()):
        count = remapped_counts[cls]
        pct = (count / len(remapped_preds)) * 100
        severity = "Most Severe" if cls == 1 else "Healthy" if cls == 5 else ""
        print(f"  Class {cls}: {count:3d} ({pct:5.1f}%) {severity}")
    
    # Check if all 5 classes are present after remapping
    remapped_classes = set(remapped_preds)
    expected_remapped = set(range(1, 6))  # 1, 2, 3, 4, 5
    missing_remapped = expected_remapped - remapped_classes
    if missing_remapped:
        print(f"\n⚠️  WARNING: After remapping, classes are missing: {sorted(missing_remapped)}")
        print(f"  This suggests the model is not predicting all 5 classes, or remapping is incorrect")
    else:
        print(f"\n✓ All 5 classes (1-5) present after remapping")
    print("="*50 + "\n")
    
    # Final validation before creating output DataFrame
    print("\n" + "="*50)
    print("FINAL VALIDATION")
    print("="*50)
    
    # Check for NaN in remapped predictions
    if np.any(np.isnan(remapped_preds)):
        nan_count = np.sum(np.isnan(remapped_preds))
        nan_indices = np.where(np.isnan(remapped_preds))[0]
        nan_ids = [aggregated_ids[i] for i in nan_indices]
        raise ValueError(
            f"FINAL VALIDATION FAILED: Found {nan_count} NaN values in remapped predictions!\n"
            f"  NaN indices: {nan_indices[:10]}... (showing first 10)\n"
            f"  NaN IDs: {nan_ids[:10]}... (showing first 10)\n"
            f"  This should not happen - check previous validation steps."
        )
    
    # Check for out-of-range values
    if np.any(remapped_preds < 1) or np.any(remapped_preds > 5):
        invalid_mask = (remapped_preds < 1) | (remapped_preds > 5)
        invalid_values = remapped_preds[invalid_mask]
        invalid_indices = np.where(invalid_mask)[0]
        invalid_ids = [aggregated_ids[i] for i in invalid_indices]
        raise ValueError(
            f"FINAL VALIDATION FAILED: Found out-of-range values in remapped predictions!\n"
            f"  Invalid values: {invalid_values}\n"
            f"  Invalid indices: {invalid_indices[:10]}... (showing first 10)\n"
            f"  Invalid IDs: {invalid_ids[:10]}... (showing first 10)\n"
            f"  Expected range: [1, 5]"
        )
    
    # Ensure integer type
    remapped_preds = remapped_preds.astype(np.int32)
    
    print("✓ No NaN values found")
    print("✓ All predictions in valid range [1, 5]")
    print("✓ Predictions are integers")
    print("="*50 + "\n")
    
    # Create output DataFrame
    output_df = pd.DataFrame({
        "ID": aggregated_ids,
        "Class": remapped_preds,
    })
    
    # Sort by ID for consistency
    output_df = output_df.sort_values("ID").reset_index(drop=True)
    
    # Final check on DataFrame
    if output_df["Class"].isna().any():
        nan_count = output_df["Class"].isna().sum()
        raise ValueError(f"DataFrame contains {nan_count} NaN values in 'Class' column!")
    
    # Save to CSV
    print(f"Saving predictions to {args.output}")
    output_df.to_csv(args.output, index=False)
    
    print(f"\nPrediction complete!")
    print(f"Total predictions: {len(output_df)}")
    print(f"Final class distribution:")
    print(output_df["Class"].value_counts().sort_index())


if __name__ == "__main__":
    main()

