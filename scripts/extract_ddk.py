from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import librosa
from tqdm import tqdm


RHYTHM_TASKS = ("rhythmKA", "rhythmPA", "rhythmTA")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Extract file-aggregated DDK features from rhythm tasks (KA/PA/TA).")
    ap.add_argument("--manifest", type=Path, required=True, help="Path to wide or per-task manifest CSV.")
    ap.add_argument("--out-root", type=Path, default=Path("cache/ddk"), help="Output root for DDK CSVs.")
    ap.add_argument("--tasks", nargs="*", default=list(RHYTHM_TASKS), help="Tasks to include (default: rhythmKA rhythmPA rhythmTA).")
    ap.add_argument("--sr", type=int, default=16000, help="Target sampling rate for preprocessing.")
    ap.add_argument("--top-db", type=float, default=30.0, help="Trim threshold in dB for silence.")
    ap.add_argument("--peak-dbfs", type=float, default=-1.0, help="Peak normalization target (dBFS).")
    return ap.parse_args()


def load_manifest_rows(manifest_path: Path, tasks_filter: Optional[Sequence[str]]) -> List[Tuple[str, str, Path]]:
    """
    Returns list of tuples: (id, task, path)
    Supports:
      - Per-task CSV: columns include 'file_path' and 'id'
      - Wide CSV: columns like '<task>_path'
    """
    df = pd.read_csv(manifest_path)
    rows: List[Tuple[str, str, Path]] = []

    if "file_path" in df.columns:
        # per-task manifest
        for _, r in df.iterrows():
            task_path = Path(str(r["file_path"]))
            id_str = str(r.get("id", ""))
            # try to infer task from filename suffix
            name = task_path.name.lower()
            task = None
            for t in RHYTHM_TASKS:
                if name.endswith(f"_{t.lower()}.wav"):
                    task = t
                    break
            if task is None:
                continue
            if tasks_filter and task not in tasks_filter:
                continue
            rows.append((id_str, task, task_path))
        return rows

    # wide manifest: ID, <task>_path columns
    task_cols = [(t, f"{t}_path") for t in RHYTHM_TASKS if f"{t}_path" in df.columns]
    if tasks_filter:
        task_cols = [(t, c) for (t, c) in task_cols if t in tasks_filter]
    for _, r in df.iterrows():
        id_str = str(r.get("ID", r.get("id", "")))
        for task, col in task_cols:
            p = r.get(col, "")
            if not p or not isinstance(p, str):
                continue
            rows.append((id_str, task, Path(p)))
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


def envelope_rms(y: np.ndarray, frame_length: int = 1024, hop_length: int = 256) -> tuple[np.ndarray, int]:
    env = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length, center=True).flatten()
    return env, hop_length


def segments_from_envelope(env: np.ndarray, hop: int, sr: int, thresh_rel: float = 0.3, min_duration_s: float = 0.04) -> list[tuple[int, int]]:
    # Adaptive threshold on RMS
    thr = np.median(env) + thresh_rel * (np.max(env) - np.median(env))
    active = env > thr
    segs: list[tuple[int, int]] = []
    in_seg = False
    start = 0
    for i, a in enumerate(active):
        if a and not in_seg:
            in_seg = True
            start = i
        elif not a and in_seg:
            in_seg = False
            segs.append((start, i))
    if in_seg:
        segs.append((start, len(active)))
    # Filter very short segments
    min_frames = int(np.ceil(min_duration_s * sr / hop))
    segs = [(s, e) for s, e in segs if (e - s) >= min_frames]
    return segs


def voicing_ratio(y_seg: np.ndarray, sr: int) -> float:
    try:
        f0, _, _ = librosa.pyin(y_seg, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"), sr=sr)
        voiced = np.isfinite(f0)
        if voiced.size == 0:
            return 0.0
        return float(np.mean(voiced))
    except Exception:
        return 0.0


def agg_stats(x: np.ndarray, prefix: str) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return {
            f"{prefix}_mean": np.nan,
            f"{prefix}_median": np.nan,
            f"{prefix}_std": np.nan,
            f"{prefix}_p10": np.nan,
            f"{prefix}_p90": np.nan,
        }
    return {
        f"{prefix}_mean": float(np.mean(x)),
        f"{prefix}_median": float(np.median(x)),
        f"{prefix}_std": float(np.std(x, ddof=1)) if x.size > 1 else 0.0,
        f"{prefix}_p10": float(np.percentile(x, 10)),
        f"{prefix}_p90": float(np.percentile(x, 90)),
    }


def extract_ddk_aggregates(y: np.ndarray, sr: int) -> pd.DataFrame:
    env, hop = envelope_rms(y)
    segs = segments_from_envelope(env, hop, sr)
    T = len(y) / sr if len(y) else 0.0

    # Burst durations, peaks, voicing ratios
    burst_durs: list[float] = []
    burst_peaks: list[float] = []
    voiced_ratios: list[float] = []
    for s, e in segs:
        t0 = (s * hop) / sr
        t1 = (e * hop) / sr
        burst_durs.append(t1 - t0)
        burst_peaks.append(float(np.max(env[s:e]) if e > s else 0.0))
        i0 = int(s * hop)
        i1 = int(e * hop)
        y_seg = y[i0:i1]
        voiced_ratios.append(voicing_ratio(y_seg, sr) if i1 > i0 else 0.0)

    # Inter-syllable intervals
    onsets_sec = [ (s * hop) / sr for s, _ in segs ]
    isi = np.diff(onsets_sec) if len(onsets_sec) >= 2 else np.array([], dtype=float)

    # Core timing
    syll_rate = (len(segs) / T) if T > 0 else 0.0
    silence_time = T - float(np.sum(burst_durs))
    sound_time = float(np.sum(burst_durs))
    sil_sound_ratio = (silence_time / sound_time) if sound_time > 0 else np.inf

    # Interval jitter (relative) and slope of ISI
    if len(isi) >= 2:
        jitter_rel = float(np.mean(np.abs(np.diff(isi))) / (np.mean(isi) + 1e-8))
        slope = float(np.polyfit(np.arange(len(isi)), isi, deg=1)[0])
    else:
        jitter_rel = np.nan
        slope = np.nan

    # Heuristic error counts
    merged = int(np.sum(isi < 0.10)) if isi.size else 0
    missed = int(np.sum(isi > (np.mean(isi) + 2*np.std(isi)))) if isi.size else 0

    out = {
        "syllable_rate_hz": float(syll_rate),
        "silence_to_sound_ratio": float(sil_sound_ratio),
        "interval_jitter_rel": float(jitter_rel),
        "isi_slope": float(slope),
        "missed_bursts": int(missed),
        "merged_bursts": int(merged),
    }
    out.update(agg_stats(isi, "isi"))
    out.update(agg_stats(np.asarray(burst_durs), "burst_dur"))
    out.update(agg_stats(np.asarray(burst_peaks), "burst_peak"))
    out.update(agg_stats(np.asarray(voiced_ratios), "voiced_ratio"))
    return pd.DataFrame([out])


def main() -> None:
    args = parse_args()
    manifest_path = args.manifest.resolve()
    out_root = args.out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    rows = load_manifest_rows(manifest_path, tasks_filter=args.tasks)

    for id_str, task, path in tqdm(rows, desc="DDK (rhythm)"):
        # Preprocess
        y = preprocess_audio(path, target_sr=args.sr, top_db=args.top_db, peak_dbfs=args.peak_dbfs)
        # Extract per-file aggregates
        ddk_df = extract_ddk_aggregates(y, sr=args.sr)
        # Save
        out_dir = out_root / task
        out_dir.mkdir(parents=True, exist_ok=True)
        ddk_df.to_csv(out_dir / f"{id_str}.csv", index=False)


if __name__ == "__main__":
    main()


