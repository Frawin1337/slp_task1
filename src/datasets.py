"""Dataset loaders for cached WavLM, OpenSmile, and DDK features."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class WavLMDataset(Dataset):
    """Dataset for loading WavLM embeddings from cache."""

    def __init__(
        self,
        cache_root: Path,
        split: str,
        tasks: Sequence[str],
        ids: Sequence[str],
        labels: Optional[Sequence[int]] = None,
        layers: Optional[Sequence[int]] = None,
        pooling: str = "mean",
    ):
        """
        Args:
            cache_root: Root cache directory (e.g., Path("cache"))
            split: Split name ("train" or "val")
            tasks: List of tasks to include (e.g., ["phonationA", "rhythmKA"])
            ids: List of patient IDs
            labels: Optional labels (same length as ids)
            layers: Which WavLM layers to use (None = use all from cached file)
            pooling: How to pool multiple layers ("mean", "concat", or "select")
        """
        self.cache_root = Path(cache_root)
        self.split = split
        self.tasks = list(tasks)
        self.ids = list(ids)
        self.labels = list(labels) if labels is not None else None
        self.layers = layers
        self.pooling = pooling

        # Build list of valid (id, task) pairs that have features
        self.valid_samples = self._build_valid_samples()
        print(f"WavLMDataset: Found {len(self.valid_samples)} valid samples out of {len(self.ids) * len(self.tasks)} possible (IDs: {len(self.ids)}, Tasks: {len(self.tasks)})")

    def _build_valid_samples(self) -> List[Tuple[int, int]]:
        """Build list of valid (id_idx, task_idx) pairs that have features."""
        valid_samples = []
        missing_count = 0
        for id_idx, id_str in enumerate(self.ids):
            for task_idx, task in enumerate(self.tasks):
                # Check if features exist - try multiple path structures
                possible_paths = [
                    self.cache_root / self.split / "wavlm" / task / f"{id_str}.npy",  # cache/train/wavlm/task/id.npy
                    self.cache_root / "wavlm" / self.split / task / f"{id_str}.npy",  # cache/wavlm/train/task/id.npy (alternative)
                    self.cache_root / "wavlm" / task / f"{id_str}.npy",  # cache/wavlm/task/id.npy (no split)
                ]
                
                found = False
                for feat_path in possible_paths:
                    if feat_path.exists():
                        valid_samples.append((id_idx, task_idx))
                        found = True
                        break
                
                if not found:
                    missing_count += 1
                    if missing_count <= 5:  # Debug first few missing
                        print(f"DEBUG: Missing WavLM features for {id_str}/{task}. Tried: {[str(p) for p in possible_paths]}")
        
        if missing_count > 0:
            print(f"WARNING: {missing_count} ID-task pairs missing WavLM features out of {len(self.ids) * len(self.tasks)} total")
        
        return valid_samples

    def _load_wavlm_embedding(self, id_str: str, task: str) -> np.ndarray:
        """Load WavLM embedding for a single ID-task pair."""
        feat_path = self.cache_root / self.split / "wavlm" / task / f"{id_str}.npy"
        if not feat_path.exists():
            # Try without split in path
            feat_path = self.cache_root / "wavlm" / task / f"{id_str}.npy"
        if not feat_path.exists():
            raise FileNotFoundError(f"WavLM features not found for {id_str} {task} at {feat_path}")
        emb = np.load(feat_path).astype(np.float32)

        # Handle layer selection if specified
        if self.layers is not None:
            # Load metadata to understand layer structure
            meta_path = feat_path.parent / f"{id_str}.json"
            if meta_path.exists():
                with open(meta_path, "r") as f:
                    meta = json.load(f)
                cached_layers = meta.get("layers", list(range(13)))
                # For now, assume embeddings are concatenated layers
                # If specific layers requested, we'd need to reconstruct
                # For simplicity, return full embedding if layers don't match
                pass

        return emb

    def __len__(self) -> int:
        return len(self.valid_samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single sample."""
        id_idx, task_idx = self.valid_samples[idx]
        id_str = self.ids[id_idx]
        task = self.tasks[task_idx]

        # Load embedding
        emb = self._load_wavlm_embedding(id_str, task)
        emb_tensor = torch.from_numpy(emb)

        result = {
            "features": emb_tensor,
            "id": id_str,
            "task": task,
        }

        if self.labels is not None:
            result["label"] = torch.tensor(self.labels[id_idx], dtype=torch.long)

        return result


class MultiTaskWavLMDataset(Dataset):
    """Dataset that aggregates multiple tasks per patient into a single sample."""

    def __init__(
        self,
        cache_root: Path,
        split: str,
        tasks: Sequence[str],
        ids: Sequence[str],
        labels: Optional[Sequence[int]] = None,
        layers: Optional[Sequence[int]] = None,
        aggregation: str = "concat",
    ):
        """
        Args:
            cache_root: Root cache directory
            split: Split name ("train" or "val")
            tasks: List of tasks to aggregate
            ids: List of patient IDs
            labels: Optional labels
            layers: Which WavLM layers to use
            aggregation: How to aggregate tasks ("concat", "mean", "max")
        """
        self.cache_root = Path(cache_root)
        self.split = split
        self.tasks = list(tasks)
        self.ids = list(ids)
        self.labels = list(labels) if labels is not None else None
        self.layers = layers
        self.aggregation = aggregation

        # Build list of valid IDs that have all required task features
        self.valid_ids = self._build_valid_ids()
        print(f"MultiTaskWavLMDataset: Found {len(self.valid_ids)} valid participants out of {len(self.ids)} total (Tasks: {len(self.tasks)})")

    def _build_valid_ids(self) -> List[int]:
        """Build list of valid ID indices that have all required task features."""
        valid_ids = []
        missing_count = 0
        missing_details = {}  # Track which IDs are missing which tasks
        
        print(f"  Checking {len(self.ids)} participants for {len(self.tasks)} tasks...")
        
        for id_idx, id_str in enumerate(self.ids):
            all_tasks_present = True
            missing_tasks = []
            
            for task in self.tasks:
                # Check if features exist - try multiple path structures
                possible_paths = [
                    self.cache_root / self.split / "wavlm" / task / f"{id_str}.npy",  # cache/train/wavlm/task/id.npy
                    self.cache_root / "wavlm" / self.split / task / f"{id_str}.npy",  # cache/wavlm/train/task/id.npy (alternative)
                    self.cache_root / "wavlm" / task / f"{id_str}.npy",  # cache/wavlm/task/id.npy (no split)
                ]
                
                found = False
                for feat_path in possible_paths:
                    if feat_path.exists():
                        found = True
                        break
                
                if not found:
                    all_tasks_present = False
                    missing_tasks.append(task)
                    missing_count += 1
                    if missing_count <= 10:  # Debug first 10 missing
                        print(f"  DEBUG: Missing {id_str}/{task}. Tried: {possible_paths[0]}")
            
            if all_tasks_present:
                valid_ids.append(id_idx)
            else:
                missing_details[id_str] = missing_tasks
        
        if missing_count > 0:
            print(f"  WARNING: {missing_count} task features missing across {len(self.ids)} participants")
            if len(missing_details) > 0 and len(missing_details) <= 20:
                print(f"  Missing details (first 20): {dict(list(missing_details.items())[:20])}")
        
        # Print summary
        print(f"  Summary: {len(valid_ids)}/{len(self.ids)} participants have all {len(self.tasks)} task features")
        
        return valid_ids

    def _load_wavlm_embedding(self, id_str: str, task: str) -> np.ndarray:
        """Load WavLM embedding for a single ID-task pair."""
        # Try multiple path structures
        possible_paths = [
            self.cache_root / self.split / "wavlm" / task / f"{id_str}.npy",
            self.cache_root / "wavlm" / self.split / task / f"{id_str}.npy",
            self.cache_root / "wavlm" / task / f"{id_str}.npy",
        ]
        
        for feat_path in possible_paths:
            if feat_path.exists():
                return np.load(feat_path).astype(np.float32)
        
        raise FileNotFoundError(f"WavLM features not found for {id_str}/{task}. Tried: {[str(p) for p in possible_paths]}")

    def __len__(self) -> int:
        return len(self.valid_ids)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get aggregated features for a single patient across all tasks."""
        # Use valid_ids to map index to actual ID index
        id_idx = self.valid_ids[idx]
        id_str = self.ids[id_idx]

        # Load embeddings for all tasks
        task_embs = []
        for task in self.tasks:
            emb = self._load_wavlm_embedding(id_str, task)
            task_embs.append(emb)

        # Aggregate
        if self.aggregation == "concat":
            features = np.concatenate(task_embs, axis=-1)
        elif self.aggregation == "mean":
            # Stack and mean (assumes same dimension)
            features = np.mean(np.stack(task_embs, axis=0), axis=0)
        elif self.aggregation == "max":
            features = np.max(np.stack(task_embs, axis=0), axis=0)
        else:
            raise ValueError(f"Unknown aggregation: {self.aggregation}")

        result = {
            "features": torch.from_numpy(features.astype(np.float32)),
            "id": id_str,
        }

        if self.labels is not None:
            result["label"] = torch.tensor(self.labels[id_idx], dtype=torch.long)

        return result


class OpenSmileDataset(Dataset):
    """Dataset for loading OpenSmile eGeMAPS features from cache."""

    def __init__(
        self,
        cache_root: Path,
        split: str,
        tasks: Sequence[str],
        ids: Sequence[str],
        labels: Optional[Sequence[int]] = None,
    ):
        self.cache_root = Path(cache_root)
        self.split = split
        self.tasks = list(tasks)
        self.ids = list(ids)
        self.labels = list(labels) if labels is not None else None

    def _load_opensmile_features(self, id_str: str, task: str) -> np.ndarray:
        """Load OpenSmile features for a single ID-task pair."""
        feat_path = self.cache_root / self.split / "opensmile" / task / f"{id_str}.csv"
        df = pd.read_csv(feat_path)
        # Flatten to 1D array
        return df.values.flatten().astype(np.float32)

    def __len__(self) -> int:
        return len(self.ids) * len(self.tasks)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single sample."""
        id_idx = idx // len(self.tasks)
        task_idx = idx % len(self.tasks)

        id_str = self.ids[id_idx]
        task = self.tasks[task_idx]

        features = self._load_opensmile_features(id_str, task)

        result = {
            "features": torch.from_numpy(features),
            "id": id_str,
            "task": task,
        }

        if self.labels is not None:
            result["label"] = torch.tensor(self.labels[id_idx], dtype=torch.long)

        return result


class DDKDataset(Dataset):
    """Dataset for loading DDK features from cache (rhythm tasks only)."""

    def __init__(
        self,
        cache_root: Path,
        split: str,
        tasks: Sequence[str],
        ids: Sequence[str],
        labels: Optional[Sequence[int]] = None,
    ):
        """
        Args:
            cache_root: Root cache directory
            split: Split name ("train" or "val")
            tasks: List of rhythm tasks (rhythmKA, rhythmPA, rhythmTA)
            ids: List of patient IDs
            labels: Optional labels
        """
        self.cache_root = Path(cache_root)
        self.split = split
        self.tasks = list(tasks)
        self.ids = list(ids)
        self.labels = list(labels) if labels is not None else None

    def _load_ddk_features(self, id_str: str, task: str) -> np.ndarray:
        """Load DDK features for a single ID-task pair."""
        # Try multiple possible DDK cache structures
        possible_paths = [
            self.cache_root / "ddk" / self.split / task / f"{id_str}.csv",  # cache/ddk/train/task/id.csv
            self.cache_root / self.split / "ddk" / task / f"{id_str}.csv",  # cache/train/ddk/task/id.csv
            self.cache_root / "ddk" / task / f"{id_str}.csv",  # cache/ddk/task/id.csv (no split)
        ]
        
        for feat_path in possible_paths:
            if feat_path.exists():
                df = pd.read_csv(feat_path)
                # Flatten to 1D array
                return df.values.flatten().astype(np.float32)
        
        raise FileNotFoundError(f"DDK features not found for {id_str} {task}. Tried: {possible_paths}")

    def __len__(self) -> int:
        return len(self.ids) * len(self.tasks)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single sample."""
        id_idx = idx // len(self.tasks)
        task_idx = idx % len(self.tasks)

        id_str = self.ids[id_idx]
        task = self.tasks[task_idx]

        features = self._load_ddk_features(id_str, task)

        result = {
            "features": torch.from_numpy(features),
            "id": id_str,
            "task": task,
        }

        if self.labels is not None:
            result["label"] = torch.tensor(self.labels[id_idx], dtype=torch.long)

        return result


class CombinedDataset(Dataset):
    """Dataset that combines multiple feature types (e.g., WavLM + DDK)."""

    def __init__(
        self,
        cache_root: Path,
        split: str,
        tasks: Sequence[str],
        ids: Sequence[str],
        labels: Optional[Sequence[int]] = None,
        feature_types: Sequence[str] = ("wavlm", "ddk"),
        return_separate: bool = False,
    ):
        """
        Args:
            feature_types: Which feature types to combine ("wavlm", "opensmile", "ddk")
            return_separate: If True, return features as separate dict entries instead of concatenated
        """
        self.cache_root = Path(cache_root)
        self.split = split
        self.tasks = list(tasks)
        self.ids = list(ids)
        self.labels = list(labels) if labels is not None else None
        self.feature_types = list(feature_types)
        self.return_separate = return_separate
        
        # Build list of valid (id, task) pairs that have all required features
        self.valid_samples = self._build_valid_samples_combined()
        print(f"CombinedDataset: Found {len(self.valid_samples)} valid samples out of {len(self.ids) * len(self.tasks)} possible (IDs: {len(self.ids)}, Tasks: {len(self.tasks)})")

    def _load_features(self, id_str: str, task: str):
        """Load features from all specified types. Returns dict if return_separate, else concatenated array."""
        features_dict = {}

        if "wavlm" in self.feature_types:
            wavlm_path = self.cache_root / self.split / "wavlm" / task / f"{id_str}.npy"
            if not wavlm_path.exists():
                # Try without split in path
                wavlm_path = self.cache_root / "wavlm" / task / f"{id_str}.npy"
            if not wavlm_path.exists():
                raise FileNotFoundError(f"WavLM features not found for {id_str} {task} at {wavlm_path}")
            wavlm_emb = np.load(wavlm_path).astype(np.float32)
            features_dict["wavlm"] = wavlm_emb

        if "opensmile" in self.feature_types:
            os_path = self.cache_root / self.split / "opensmile" / task / f"{id_str}.csv"
            if not os_path.exists():
                os_path = self.cache_root / "opensmile" / task / f"{id_str}.csv"
            if not os_path.exists():
                raise FileNotFoundError(f"OpenSmile features not found for {id_str} {task} at {os_path}")
            os_df = pd.read_csv(os_path)
            os_features = os_df.values.flatten().astype(np.float32)
            features_dict["opensmile"] = os_features

        if "ddk" in self.feature_types:
            # DDK features only exist for rhythm tasks
            # For phonation tasks, skip DDK (it's not available)
            rhythm_tasks = ["rhythmKA", "rhythmPA", "rhythmTA"]
            if task in rhythm_tasks:
                # Try multiple possible DDK cache structures
                possible_ddk_paths = [
                    self.cache_root / "ddk" / self.split / task / f"{id_str}.csv",
                    self.cache_root / self.split / "ddk" / task / f"{id_str}.csv",
                    self.cache_root / "ddk" / task / f"{id_str}.csv",
                ]
                
                ddk_path = None
                for path in possible_ddk_paths:
                    if path.exists():
                        ddk_path = path
                        break
                
                if ddk_path is None:
                    raise FileNotFoundError(f"DDK features not found for {id_str} {task}. Tried: {possible_ddk_paths}")
                
                ddk_df = pd.read_csv(ddk_path)
                ddk_features = ddk_df.values.flatten().astype(np.float32)
                features_dict["ddk"] = ddk_features
            # For non-rhythm tasks, DDK is not available - skip it

        if self.return_separate:
            return features_dict
        else:
            # Concatenate all features that are available
            # Note: For XGBoost with DDK, phonation tasks won't have DDK, so feature size varies
            # We'll handle this by only including features that exist
            feature_parts = [features_dict[ft] for ft in self.feature_types if ft in features_dict]
            if not feature_parts:
                raise ValueError(f"No features loaded for {id_str} {task}. Requested: {self.feature_types}, Available: {list(features_dict.keys())}")
            return np.concatenate(feature_parts, axis=-1).astype(np.float32)

    def _build_valid_samples_combined(self) -> List[Tuple[int, int]]:
        """Build list of valid (id_idx, task_idx) pairs that have all required features."""
        valid_samples = []
        missing_count = 0
        missing_details = {"wavlm": 0, "opensmile": 0, "ddk": 0}
        
        for id_idx, id_str in enumerate(self.ids):
            for task_idx, task in enumerate(self.tasks):
                # Check if all required features exist
                all_exist = True
                missing_feat = None
                
                if "wavlm" in self.feature_types:
                    wavlm_paths = [
                        self.cache_root / self.split / "wavlm" / task / f"{id_str}.npy",
                        self.cache_root / "wavlm" / self.split / task / f"{id_str}.npy",
                        self.cache_root / "wavlm" / task / f"{id_str}.npy",
                    ]
                    wavlm_found = any(p.exists() for p in wavlm_paths)
                    if not wavlm_found:
                        all_exist = False
                        missing_feat = "wavlm"
                        missing_details["wavlm"] += 1
                
                if "opensmile" in self.feature_types:
                    os_paths = [
                        self.cache_root / self.split / "opensmile" / task / f"{id_str}.csv",
                        self.cache_root / "opensmile" / self.split / task / f"{id_str}.csv",
                        self.cache_root / "opensmile" / task / f"{id_str}.csv",
                    ]
                    os_found = any(p.exists() for p in os_paths)
                    if not os_found:
                        all_exist = False
                        missing_feat = "opensmile"
                        missing_details["opensmile"] += 1
                
                if "ddk" in self.feature_types:
                    rhythm_tasks = ["rhythmKA", "rhythmPA", "rhythmTA"]
                    if task in rhythm_tasks:
                        ddk_paths = [
                            self.cache_root / "ddk" / self.split / task / f"{id_str}.csv",  # cache/ddk/train/task/id.csv
                            self.cache_root / self.split / "ddk" / task / f"{id_str}.csv",  # cache/train/ddk/task/id.csv
                            self.cache_root / "ddk" / task / f"{id_str}.csv",  # cache/ddk/task/id.csv
                        ]
                        ddk_found = any(p.exists() for p in ddk_paths)
                        if not ddk_found:
                            all_exist = False
                            missing_feat = "ddk"
                            missing_details["ddk"] += 1
                            if missing_count < 5:  # Debug first few
                                print(f"DEBUG: Missing DDK for {id_str}/{task}. Tried: {[str(p) for p in ddk_paths]}")
                    # For non-rhythm tasks, DDK is optional (will be skipped)
                
                if all_exist:
                    valid_samples.append((id_idx, task_idx))
                else:
                    missing_count += 1
        
        if missing_count > 0:
            print(f"WARNING: {missing_count} ID-task pairs missing features (WavLM: {missing_details['wavlm']}, OpenSmile: {missing_details['opensmile']}, DDK: {missing_details['ddk']}) out of {len(self.ids) * len(self.tasks)} total")
        
        return valid_samples

    def __len__(self) -> int:
        return len(self.valid_samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single sample."""
        id_idx, task_idx = self.valid_samples[idx]
        id_str = self.ids[id_idx]
        task = self.tasks[task_idx]

        loaded_features = self._load_features(id_str, task)

        if self.return_separate:
            # Return separate features for models that need them (e.g., DDKWavLMHead)
            result = {
                "id": id_str,
                "task": task,
            }
            for feat_type, feat_array in loaded_features.items():
                result[f"{feat_type}_features"] = torch.from_numpy(feat_array)
            # Also provide concatenated features for compatibility
            feature_parts = [loaded_features[ft] for ft in self.feature_types if ft in loaded_features]
            if feature_parts:
                result["features"] = torch.from_numpy(np.concatenate(feature_parts, axis=-1).astype(np.float32))
        else:
            # Return concatenated features
            if isinstance(loaded_features, dict):
                # If we got a dict (shouldn't happen when return_separate=False, but handle it)
                feature_parts = [loaded_features[ft] for ft in self.feature_types if ft in loaded_features]
                if feature_parts:
                    loaded_features = np.concatenate(feature_parts, axis=-1).astype(np.float32)
                else:
                    raise ValueError(f"No features loaded for {id_str} {task}")
            result = {
                "features": torch.from_numpy(loaded_features),
                "id": id_str,
                "task": task,
            }

        if self.labels is not None:
            result["label"] = torch.tensor(self.labels[id_idx], dtype=torch.long)

        return result


class TransformerDataset(Dataset):
    """Dataset for transformer classifier: sequence of 8 task tokens (WavLM embeddings only)."""

    def __init__(
        self,
        cache_root: Path,
        split: str,
        tasks: Sequence[str],
        ids: Sequence[str],
        labels: Optional[Sequence[int]] = None,
        wavlm_layers: Optional[Sequence[int]] = None,
    ):
        """
        Args:
            cache_root: Root cache directory
            split: Split name ("train" or "val")
            tasks: List of 8 tasks in order: [A, E, I, O, U, KA, PA, TA]
            ids: List of patient IDs
            labels: Optional labels
            wavlm_layers: Which WavLM layers to use (e.g., [10, 11, 12] for 3 layers)
        """
        self.cache_root = Path(cache_root)
        self.split = split
        self.tasks = list(tasks)
        self.ids = list(ids)
        self.labels = list(labels) if labels is not None else None
        self.wavlm_layers = wavlm_layers
        
        # Expected: 8 tasks
        if len(self.tasks) != 8:
            raise ValueError(f"TransformerDataset expects 8 tasks, got {len(self.tasks)}")
        
        # Build list of valid IDs that have all 8 task features
        self.valid_ids = self._build_valid_ids()
        print(f"TransformerDataset: Found {len(self.valid_ids)} valid participants out of {len(self.ids)} total")

    def _build_valid_ids(self) -> List[int]:
        """Build list of valid ID indices that have all 8 task features."""
        valid_ids = []
        
        for id_idx, id_str in enumerate(self.ids):
            all_tasks_present = True
            
            for task in self.tasks:
                possible_paths = [
                    self.cache_root / self.split / "wavlm" / task / f"{id_str}.npy",
                    self.cache_root / "wavlm" / self.split / task / f"{id_str}.npy",
                    self.cache_root / "wavlm" / task / f"{id_str}.npy",
                ]
                
                found = any(p.exists() for p in possible_paths)
                if not found:
                    all_tasks_present = False
                    break
            
            if all_tasks_present:
                valid_ids.append(id_idx)
        
        return valid_ids

    def _load_wavlm_embedding(self, id_str: str, task: str) -> np.ndarray:
        """Load WavLM embedding for a single ID-task pair, selecting specified layers."""
        possible_paths = [
            self.cache_root / self.split / "wavlm" / task / f"{id_str}.npy",
            self.cache_root / "wavlm" / self.split / task / f"{id_str}.npy",
            self.cache_root / "wavlm" / task / f"{id_str}.npy",
        ]
        
        feat_path = None
        for path in possible_paths:
            if path.exists():
                feat_path = path
                break
        
        if feat_path is None:
            raise FileNotFoundError(f"WavLM features not found for {id_str}/{task}")
        
        emb = np.load(feat_path).astype(np.float32)
        
        # If layers are specified, we need to extract them from the concatenated embedding
        if self.wavlm_layers is not None:
            # Load metadata to understand layer structure
            meta_path = feat_path.parent / f"{id_str}.json"
            if meta_path.exists():
                with open(meta_path, "r") as f:
                    meta = json.load(f)
                cached_layers = meta.get("layers", list(range(13)))
                
                # WavLM Base+ has hidden_size=768
                hidden_size = 768
                
                # If cached layers match requested layers, extract them
                if set(self.wavlm_layers).issubset(set(cached_layers)):
                    # Extract specific layers from concatenated embedding
                    layer_indices = [cached_layers.index(li) for li in self.wavlm_layers]
                    selected_embs = []
                    for li in layer_indices:
                        start_idx = li * hidden_size
                        end_idx = (li + 1) * hidden_size
                        selected_embs.append(emb[start_idx:end_idx])
                    emb = np.concatenate(selected_embs, axis=-1)
                # Otherwise, use full embedding (fallback)
        
        return emb

    def __len__(self) -> int:
        return len(self.valid_ids)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get sequence of 8 task tokens for a single participant."""
        id_idx = self.valid_ids[idx]
        id_str = self.ids[id_idx]

        # Load embeddings for all 8 tasks
        task_embs = []
        for task in self.tasks:
            emb = self._load_wavlm_embedding(id_str, task)
            task_embs.append(emb)

        # Stack into sequence: (8, D) where D = hidden_size * num_layers
        sequence = np.stack(task_embs, axis=0).astype(np.float32)  # (8, D)

        result = {
            "features": torch.from_numpy(sequence),  # (8, D)
            "id": id_str,
        }

        if self.labels is not None:
            result["label"] = torch.tensor(self.labels[id_idx], dtype=torch.long)

        return result


class DDKOnlyDataset(Dataset):
    """Dataset for XGBoost-DDK: concatenate DDK features from KA, PA, TA per ID."""

    def __init__(
        self,
        cache_root: Path,
        split: str,
        tasks: Sequence[str],
        ids: Sequence[str],
        labels: Optional[Sequence[int]] = None,
    ):
        """
        Args:
            cache_root: Root cache directory
            split: Split name ("train" or "val")
            tasks: List of rhythm tasks (should be ["rhythmKA", "rhythmPA", "rhythmTA"])
            ids: List of patient IDs
            labels: Optional labels
        """
        self.cache_root = Path(cache_root)
        self.split = split
        self.tasks = list(tasks)
        self.ids = list(ids)
        self.labels = list(labels) if labels is not None else None

        # Build list of valid IDs that have all DDK features
        self.valid_ids = self._build_valid_ids()
        print(f"DDKOnlyDataset: Found {len(self.valid_ids)} valid participants out of {len(self.ids)} total")

    def _build_valid_ids(self) -> List[int]:
        """Build list of valid ID indices that have all DDK features."""
        valid_ids = []
        
        for id_idx, id_str in enumerate(self.ids):
            all_tasks_present = True
            
            for task in self.tasks:
                possible_paths = [
                    self.cache_root / "ddk" / self.split / task / f"{id_str}.csv",
                    self.cache_root / self.split / "ddk" / task / f"{id_str}.csv",
                    self.cache_root / "ddk" / task / f"{id_str}.csv",
                ]
                
                found = any(p.exists() for p in possible_paths)
                if not found:
                    all_tasks_present = False
                    break
            
            if all_tasks_present:
                valid_ids.append(id_idx)
        
        return valid_ids

    def _load_ddk_features(self, id_str: str, task: str) -> np.ndarray:
        """Load DDK features for a single ID-task pair."""
        possible_paths = [
            self.cache_root / "ddk" / self.split / task / f"{id_str}.csv",
            self.cache_root / self.split / "ddk" / task / f"{id_str}.csv",
            self.cache_root / "ddk" / task / f"{id_str}.csv",
        ]
        
        for feat_path in possible_paths:
            if feat_path.exists():
                df = pd.read_csv(feat_path)
                return df.values.flatten().astype(np.float32)
        
        raise FileNotFoundError(f"DDK features not found for {id_str} {task}")

    def __len__(self) -> int:
        return len(self.valid_ids)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get concatenated DDK features for a single participant."""
        id_idx = self.valid_ids[idx]
        id_str = self.ids[id_idx]

        # Load DDK features for all rhythm tasks
        ddk_features = []
        for task in self.tasks:
            feat = self._load_ddk_features(id_str, task)
            ddk_features.append(feat)

        # Concatenate: (total_features,)
        combined = np.concatenate(ddk_features, axis=-1).astype(np.float32)

        result = {
            "features": torch.from_numpy(combined),
            "id": id_str,
        }

        if self.labels is not None:
            result["label"] = torch.tensor(self.labels[id_idx], dtype=torch.long)

        return result


class eGeMAPSDataset(Dataset):
    """Dataset for LightGBM-eGeMAPS: concatenate OpenSmile features from all 8 tasks per ID."""

    def __init__(
        self,
        cache_root: Path,
        split: str,
        tasks: Sequence[str],
        ids: Sequence[str],
        labels: Optional[Sequence[int]] = None,
    ):
        """
        Args:
            cache_root: Root cache directory
            split: Split name ("train" or "val")
            tasks: List of all 8 tasks
            ids: List of patient IDs
            labels: Optional labels
        """
        self.cache_root = Path(cache_root)
        self.split = split
        self.tasks = list(tasks)
        self.ids = list(ids)
        self.labels = list(labels) if labels is not None else None

        # Build list of valid IDs that have all task features
        self.valid_ids = self._build_valid_ids()
        print(f"eGeMAPSDataset: Found {len(self.valid_ids)} valid participants out of {len(self.ids)} total")

    def _build_valid_ids(self) -> List[int]:
        """Build list of valid ID indices that have all task features."""
        valid_ids = []
        
        for id_idx, id_str in enumerate(self.ids):
            all_tasks_present = True
            
            for task in self.tasks:
                possible_paths = [
                    self.cache_root / self.split / "opensmile" / task / f"{id_str}.csv",
                    self.cache_root / "opensmile" / self.split / task / f"{id_str}.csv",
                    self.cache_root / "opensmile" / task / f"{id_str}.csv",
                ]
                
                found = any(p.exists() for p in possible_paths)
                if not found:
                    all_tasks_present = False
                    break
            
            if all_tasks_present:
                valid_ids.append(id_idx)
        
        return valid_ids

    def _load_opensmile_features(self, id_str: str, task: str) -> np.ndarray:
        """Load OpenSmile features for a single ID-task pair."""
        possible_paths = [
            self.cache_root / self.split / "opensmile" / task / f"{id_str}.csv",
            self.cache_root / "opensmile" / self.split / task / f"{id_str}.csv",
            self.cache_root / "opensmile" / task / f"{id_str}.csv",
        ]
        
        for feat_path in possible_paths:
            if feat_path.exists():
                df = pd.read_csv(feat_path)
                return df.values.flatten().astype(np.float32)
        
        raise FileNotFoundError(f"OpenSmile features not found for {id_str} {task}")

    def __len__(self) -> int:
        return len(self.valid_ids)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get concatenated eGeMAPS features for a single participant."""
        id_idx = self.valid_ids[idx]
        id_str = self.ids[id_idx]

        # Load OpenSmile features for all tasks
        os_features = []
        for task in self.tasks:
            feat = self._load_opensmile_features(id_str, task)
            os_features.append(feat)

        # Concatenate: (total_features,)
        combined = np.concatenate(os_features, axis=-1).astype(np.float32)

        result = {
            "features": torch.from_numpy(combined),
            "id": id_str,
        }

        if self.labels is not None:
            result["label"] = torch.tensor(self.labels[id_idx], dtype=torch.long)

        return result
