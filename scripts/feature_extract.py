from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import librosa
from tqdm import tqdm

import torch
from transformers import AutoFeatureExtractor, WavLMModel
from transformers.utils import logging as hf_logging

import opensmile
import os
import warnings


FILENAME_RE = re.compile(r"^(ID\d{3})_(phonation[AEIOU]|rhythm(?:KA|PA|TA))\.wav$", re.IGNORECASE)
ALL_TASKS = ("phonationA", "phonationE", "phonationI", "phonationO", "phonationU", "rhythmKA", "rhythmPA", "rhythmTA")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess audio and extract WavLM + eGeMAPS features (overwrite cache).")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to manifest CSV (wide or per-task).")
    parser.add_argument("--cache-root", type=Path, default=Path("cache"), help="Cache root to store features.")
    parser.add_argument("--tasks", nargs="*", default=None, help="Tasks to include when manifest is wide (e.g., phonationA rhythmKA).")
    parser.add_argument("--split-name", type=str, default=None, help="Optional split tag (e.g., train/val) to nest cache")
    parser.add_argument("--layers", nargs="*", type=int, default=list(range(0, 13)), help="WavLM layers to extract (0..12).")
    parser.add_argument("--sr", type=int, default=16000, help="Target sampling rate.")
    parser.add_argument("--top-db", type=float, default=30.0, help="Trim threshold in dB for silence.")
    parser.add_argument("--peak-dbfs", type=float, default=-1.0, help="Peak normalization target (dBFS).")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Torch device.")
    parser.add_argument("--overwrite", action="store_true", help="If set, clears cache root before extraction.")
    return parser.parse_args()


# Silence noisy warnings/logging (Windows symlinks, HF Xet, Torch deprecation)
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
hf_logging.set_verbosity_error()
warnings.filterwarnings("ignore", message=".*symlinks.*", category=UserWarning)
warnings.filterwarnings("ignore", message=".*Xet Storage is enabled.*", category=UserWarning)
warnings.filterwarnings(
    "ignore",
    message=".*mismatched key_padding_mask and attn_mask is deprecated.*",
    category=UserWarning,
    module="torch.nn.functional",
)


def _normalize_task(fragment: str) -> str:
    f = fragment.lower()
    if f.startswith("phonation"):
        return f"phonation{f[-1].upper()}"
    if f.startswith("rhythm"):
        return f"rhythm{f[-2:].upper()}"
    raise ValueError(fragment)


def _infer_task_from_path(path: Path) -> Optional[str]:
    m = FILENAME_RE.match(path.name)
    if not m:
        return None
    return _normalize_task(m.group(2))


def _infer_id_from_path(path: Path) -> Optional[str]:
    m = FILENAME_RE.match(path.name)
    if not m:
        return None
    return m.group(1)


def load_manifest_rows(manifest_path: Path, tasks_filter: Optional[Sequence[str]]) -> List[Tuple[str, str, Optional[str], Path]]:
    """
    Returns list of tuples: (id, task, label, path)
    Supports:
      - Per-task CSV: columns include 'file_path' and 'id' (from earlier manifests)
      - Wide CSV: columns like '<task>_path'
    """
    df = pd.read_csv(manifest_path)
    columns = set(df.columns.str.lower())
    rows: List[Tuple[str, str, Optional[str], Path]] = []

    if "file_path" in df.columns:
        for _, r in df.iterrows():
            p = Path(r["file_path"])
            if not isinstance(r.get("id", None), str):
                inferred_id = _infer_id_from_path(p)
                if inferred_id is None:
                    continue
                id_str = inferred_id
            else:
                id_str = str(r["id"])
            task = _infer_task_from_path(p)
            if task is None:
                continue
            label = None
            if "class" in df.columns:
                label = r["class"]
            rows.append((id_str, task, label, p))
        return rows

    # Wide CSV handling
    # Collect tasks columns like 'phonationA_path', etc.
    task_cols = [(t, f"{t}_path") for t in ALL_TASKS if f"{t}_path" in df.columns]
    if tasks_filter:
        task_cols = [(t, col) for (t, col) in task_cols if t in tasks_filter]
    for _, r in df.iterrows():
        id_str = str(r["ID"]) if "ID" in df.columns else str(r.get("id", ""))
        label = r.get("Class", None) if "Class" in df.columns else r.get("class", None)
        for task, col in task_cols:
            p = r.get(col, "")
            if not p or not isinstance(p, str):
                continue
            rows.append((id_str, task, label, Path(p)))
    return rows


def preprocess_audio(
    wav_path: Path,
    target_sr: int,
    top_db: float,
    peak_dbfs: float,
) -> np.ndarray:
    y, sr = librosa.load(str(wav_path), sr=None, mono=True)
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    # Trim silence (conservative)
    y_trim, _ = librosa.effects.trim(y, top_db=top_db)
    if y_trim.size == 0:
        y_trim = y
    # Peak normalize
    peak_target = 10.0 ** (peak_dbfs / 20.0)
    peak = np.max(np.abs(y_trim)) if y_trim.size > 0 else 0.0
    if peak > 0:
        y_trim = (y_trim / peak) * peak_target
    return y_trim.astype(np.float32, copy=False)


class WavLMExtractor:
    def __init__(self, device: str, layers: Sequence[int], sr: int = 16000) -> None:
        self.device = device
        self.layers = list(layers)
        self.feature_extractor = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")
        self.model = WavLMModel.from_pretrained("microsoft/wavlm-base-plus")
        self.model.to(self.device)
        self.model.eval()
        self.sr = sr

    @torch.no_grad()
    def extract(self, y: np.ndarray) -> np.ndarray:
        inputs = self.feature_extractor(y, sampling_rate=self.sr, return_tensors="pt", padding=False)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        outputs = self.model(**inputs, output_hidden_states=True)
        hidden_states = outputs.hidden_states  # tuple(layer) each (B, T, H)
        pooled: List[np.ndarray] = []
        for li in self.layers:
            if li < 0 or li >= len(hidden_states):
                continue
            h = hidden_states[li]  # (B, T, H)
            h_mean = h.mean(dim=1)  # (B, H)
            pooled.append(h_mean.squeeze(0).detach().cpu().numpy())
        if not pooled:
            return np.zeros((0,), dtype=np.float32)
        emb = np.concatenate(pooled, axis=-1).astype(np.float32, copy=False)
        return emb


class OpenSmileExtractor:
    def __init__(self, sr: int = 16000) -> None:
        # Functionals → utterance-level stats
        self.smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.Functionals,
        )
        self.sr = sr

    def extract(self, y: np.ndarray) -> pd.DataFrame:
        # Use correct signature: (signal, sampling_rate) or keywords
        df = self.smile.process_signal(y, self.sr)
        # Flatten potential multiindex columns
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = ["_".join([str(c) for c in col if str(c) != ""]) for col in df.columns]
        return df


def main() -> None:
    args = parse_args()
    manifest_path: Path = args.manifest.resolve()
    cache_root: Path = args.cache_root.resolve()

    # Split-specific cache root (keeps train/val separate)
    base_root: Path = cache_root if not args.split_name else (cache_root / args.split_name)

    # Overwrite cache: clear only when requested for this split
    if args.overwrite and base_root.exists():
        shutil.rmtree(base_root)
    (base_root / "wavlm").mkdir(parents=True, exist_ok=True)
    (base_root / "opensmile").mkdir(parents=True, exist_ok=True)

    rows = load_manifest_rows(manifest_path, tasks_filter=args.tasks)

    wavlm_extractor = WavLMExtractor(device=args.device, layers=args.layers, sr=args.sr)
    os_extractor = OpenSmileExtractor(sr=args.sr)

    for id_str, task, label, path in tqdm(rows, desc="Processing files"):
        # Preprocess
        y = preprocess_audio(path, target_sr=args.sr, top_db=args.top_db, peak_dbfs=args.peak_dbfs)

        # WavLM embeddings
        emb = wavlm_extractor.extract(y)
        wavlm_dir = base_root / "wavlm" / task
        wavlm_dir.mkdir(parents=True, exist_ok=True)
        np.save(wavlm_dir / f"{id_str}.npy", emb)
        meta = {"id": id_str, "task": task, "layers": args.layers, "sr": args.sr, "path": str(path)}
        (wavlm_dir / f"{id_str}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        # OpenSmile eGeMAPS
        df = os_extractor.extract(y)
        os_dir = base_root / "opensmile" / task
        os_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(os_dir / f"{id_str}.csv", index=False)


if __name__ == "__main__":
    main()


