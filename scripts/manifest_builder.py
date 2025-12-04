from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Literal, Mapping, Optional, Tuple

import pandas as pd


TaskName = Literal[
    "phonationA",
    "phonationE",
    "phonationI",
    "phonationO",
    "phonationU",
    "rhythmKA",
    "rhythmPA",
    "rhythmTA",
]


ALL_TASKS: Tuple[TaskName, ...] = (
    "phonationA",
    "phonationE",
    "phonationI",
    "phonationO",
    "phonationU",
    "rhythmKA",
    "rhythmPA",
    "rhythmTA",
)


SPLIT_SHEET_MAP: Mapping[str, str] = {
    "train": "Training Baseline - Task 1",
    "val": "Validation Baseline - Task 1",
}


FILENAME_RE = re.compile(r"^(ID\d{3})_(phonation[AEIOU]|rhythm(?:KA|PA|TA))\.wav$", re.IGNORECASE)


@dataclass(frozen=True)
class SplitData:
    name: str
    dataframe: pd.DataFrame


def _normalize_task(task_fragment: str) -> TaskName:
    frag = task_fragment.lower()
    if frag.startswith("phonation"):
        return f"phonation{frag[-1].upper()}"  # type: ignore[return-value]
    if frag.startswith("rhythm"):
        return f"rhythm{frag[-2:].upper()}"  # type: ignore[return-value]
    raise ValueError(f"Unrecognized task fragment: {task_fragment}")


def scan_audio_paths(audio_root: Path) -> Dict[str, Dict[TaskName, Path]]:
    """
    Scan audio directories under audio_root and build a mapping:
      { 'ID000': { 'phonationA': Path(...), 'rhythmKA': Path(...), ... }, ... }
    """
    id_to_tasks: Dict[str, Dict[TaskName, Path]] = {}

    for wav_path in audio_root.rglob("*.wav"):
        match = FILENAME_RE.match(wav_path.name)
        if not match:
            continue
        id_str = match.group(1)
        task_fragment = match.group(2)
        task = _normalize_task(task_fragment)

        # store absolute paths for downstream tools
        id_to_tasks.setdefault(id_str, {})[task] = wav_path.resolve()

    return id_to_tasks


def read_excel_splits(excel_path: Path) -> Dict[str, SplitData]:
    """
    Read training/validation splits from the given Excel file using predefined sheet names.
    Returns {'train': SplitData, 'val': SplitData}
    """
    xl = pd.ExcelFile(excel_path, engine="openpyxl")
    splits: Dict[str, SplitData] = {}
    for split_name, sheet_name in SPLIT_SHEET_MAP.items():
        df = xl.parse(sheet_name)
        # Normalize column names
        df.columns = [str(c).strip() for c in df.columns]
        # Keep only the required columns; order them
        required_cols = ["ID", "Age", "Sex", "Class"]
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns in sheet '{sheet_name}': {missing}")
        df = df[required_cols].copy()
        # Ensure ID is string like 'ID000'
        df["ID"] = df["ID"].astype(str).str.strip()
        splits[split_name] = SplitData(name=split_name, dataframe=df)
    return splits


def build_wide_manifest(df_split: pd.DataFrame, id_to_tasks: Mapping[str, Mapping[TaskName, Path]]) -> pd.DataFrame:
    """
    Build a wide manifest DataFrame with one row per ID and columns for each task path.
    """
    wide = df_split.copy()
    for task in ALL_TASKS:
        col_name = f"{task}_path"
        wide[col_name] = wide["ID"].map(lambda i: str(id_to_tasks.get(i, {}).get(task, "")))
    return wide


def build_task_csv(df_split: pd.DataFrame, id_to_tasks: Mapping[str, Mapping[TaskName, Path]], task: TaskName) -> pd.DataFrame:
    """
    Build a narrow CSV for a specific task with columns: file_path, id, age, sex, class.
    """
    paths = df_split["ID"].map(lambda i: id_to_tasks.get(i, {}).get(task, None))
    task_df = pd.DataFrame(
        {
            "file_path": paths.map(lambda p: str(p) if p is not None else ""),
            "id": df_split["ID"].values,
            "age": df_split["Age"].values,
            "sex": df_split["Sex"].values,
            "class": df_split["Class"].values,
        }
    )
    return task_df


def write_outputs_for_split(
    out_dir: Path,
    split_name: str,
    df_split: pd.DataFrame,
    id_to_tasks: Mapping[str, Mapping[TaskName, Path]],
    formats: Iterable[str],
) -> None:
    """
    Write the requested output formats for a split:
      - wide: CSV with all task columns
      - json: JSON object keyed by ID
      - task_csv: per-task CSVs with file_path/id/age/sex/class
      - wavlm_jsonl: JSONL entries with path, id, label, task
      - opensmile_lists: raw file lists per task
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    formats_set = {f.lower() for f in formats}

    if "wide" in formats_set:
        wide_df = build_wide_manifest(df_split, id_to_tasks)
        wide_path = out_dir / f"wide.{split_name}.csv"
        wide_df.to_csv(wide_path, index=False)

    if "json" in formats_set:
        records = []
        for _, row in df_split.iterrows():
            id_str = row["ID"]
            entry = {
                "ID": id_str,
                "Age": row["Age"],
                "Sex": row["Sex"],
                "Class": row["Class"],
                "paths": {task: str(id_to_tasks.get(id_str, {}).get(task, "")) for task in ALL_TASKS},
            }
            records.append(entry)
        json_obj = {rec["ID"]: rec for rec in records}
        (out_dir / f"manifest.{split_name}.json").write_text(json.dumps(json_obj, indent=2), encoding="utf-8")

    if "task_csv" in formats_set or "wavlm_jsonl" in formats_set or "opensmile_lists" in formats_set:
        # Pre-compute per task dataframes
        per_task_dfs: Dict[TaskName, pd.DataFrame] = {
            task: build_task_csv(df_split, id_to_tasks, task) for task in ALL_TASKS
        }

        if "task_csv" in formats_set:
            for task, tdf in per_task_dfs.items():
                tdf.to_csv(out_dir / f"manifest_{task}.{split_name}.csv", index=False)

        if "wavlm_jsonl" in formats_set:
            jsonl_path = out_dir / f"wavlm.{split_name}.jsonl"
            with jsonl_path.open("w", encoding="utf-8") as f:
                for task, tdf in per_task_dfs.items():
                    for _, row in tdf.iterrows():
                        entry = {
                            "path": row["file_path"],
                            "id": row["id"],
                            "label": row["class"],
                            "task": task,
                        }
                        f.write(json.dumps(entry) + "\n")

        if "opensmile_lists" in formats_set:
            for task, tdf in per_task_dfs.items():
                filelist_path = out_dir / f"filelist_{task}.{split_name}.txt"
                with filelist_path.open("w", encoding="utf-8") as f:
                    for p in tdf["file_path"].tolist():
                        f.write(f"{p}\n")


def build_all_manifests(
    excel_path: Path,
    audio_root: Path,
    out_dir: Path,
    splits: Optional[Iterable[str]] = None,
    formats: Optional[Iterable[str]] = None,
) -> None:
    """
    High-level entrypoint: read splits from Excel, scan audio, and write manifests.
    """
    if formats is None:
        formats = ("wide", "json", "task_csv", "wavlm_jsonl", "opensmile_lists")
    if splits is None:
        splits = ("train", "val")

    excel_path = excel_path.resolve()
    audio_root = audio_root.resolve()
    out_dir = out_dir.resolve()

    id_to_tasks = scan_audio_paths(audio_root)
    split_map = read_excel_splits(excel_path)

    for split in splits:
        split = split.lower()
        if split not in split_map:
            raise ValueError(f"Unknown split '{split}'. Available: {list(split_map.keys())}")
        df_split = split_map[split].dataframe
        split_out = out_dir
        write_outputs_for_split(split_out, split, df_split, id_to_tasks, formats)


