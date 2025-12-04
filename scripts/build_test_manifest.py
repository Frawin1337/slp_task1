from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Mapping

import pandas as pd

from manifest_builder import (
    ALL_TASKS,
    TaskName,
    build_wide_manifest,
    scan_audio_paths,
)


def read_test_excel(excel_path: Path) -> pd.DataFrame:
    """
    Read test data from Excel file (single sheet).
    Returns DataFrame with columns: ID, Age, Sex, Class
    """
    xl = pd.ExcelFile(excel_path, engine="openpyxl")
    
    # Read first sheet (test data should be in first sheet)
    df = xl.parse(0)  # Parse first sheet
    
    # Normalize column names
    df.columns = [str(c).strip() for c in df.columns]
    
    # Check for ID column (might be "ID" or "ID000")
    id_col = None
    for col in ["ID", "ID000", "id", "id000"]:
        if col in df.columns:
            id_col = col
            break
    
    if id_col is None:
        raise ValueError(f"ID column not found. Available columns: {list(df.columns)}")
    
    # Rename to "ID" for consistency
    if id_col != "ID":
        df = df.rename(columns={id_col: "ID"})
    
    # Check for required columns (Class may be empty/NaN for test data)
    required_cols = ["Age", "Sex"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    
    # Ensure ID is string and normalize to ID### format (3 digits)
    df["ID"] = df["ID"].astype(str).str.strip()
    
    # Normalize IDs to ID### format (e.g., ID4 -> ID004, ID004 -> ID004)
    def normalize_id(id_str: str) -> str:
        """Normalize ID to ID### format with 3 digits."""
        id_str = str(id_str).strip()
        # Remove "ID" prefix if present
        if id_str.upper().startswith("ID"):
            num_part = id_str[2:].lstrip("0") or "0"  # Remove leading zeros, but keep at least one digit
            # Pad to 3 digits
            num_part = num_part.zfill(3)
            return f"ID{num_part}"
        else:
            # If no ID prefix, assume it's just the number
            num_part = id_str.lstrip("0") or "0"
            num_part = num_part.zfill(3)
            return f"ID{num_part}"
    
    df["ID"] = df["ID"].apply(normalize_id)
    
    # Add Class column if missing (will be empty/NaN for test)
    if "Class" not in df.columns:
        df["Class"] = None
    
    # Keep only the required columns; order them
    cols = ["ID", "Age", "Sex", "Class"]
    df = df[cols].copy()
    
    return df


def build_test_manifest(
    excel_path: Path,
    audio_root: Path,
    out_dir: Path,
    formats: tuple[str, ...] = ("wide",),
) -> None:
    """
    Build test manifest from Excel file and audio directory.
    """
    excel_path = excel_path.resolve()
    audio_root = audio_root.resolve()
    out_dir = out_dir.resolve()
    
    # Read test Excel
    print(f"Reading test Excel from: {excel_path}")
    df_test = read_test_excel(excel_path)
    print(f"Found {len(df_test)} test samples")
    print(f"Sample IDs from Excel: {df_test['ID'].head(10).tolist()}")
    
    # Scan audio files
    print(f"Scanning audio files in: {audio_root}")
    print(f"Audio root exists: {audio_root.exists()}")
    
    # Quick check: verify a few expected files exist
    sample_id = df_test['ID'].iloc[0] if len(df_test) > 0 else "ID004"
    sample_tasks = ["phonationA", "rhythmKA"]
    print(f"\nVerifying sample files for {sample_id}:")
    for task in sample_tasks:
        expected_file = audio_root / task / f"{sample_id}_{task}.wav"
        exists = expected_file.exists()
        print(f"  {expected_file.name}: {'✓' if exists else '✗'} ({expected_file})")
    
    id_to_tasks = scan_audio_paths(audio_root)
    print(f"\nFound audio files for {len(id_to_tasks)} IDs")
    print(f"Sample IDs from audio files: {list(id_to_tasks.keys())[:10]}")
    
    # Show task coverage for found IDs
    if id_to_tasks:
        sample_id_found = list(id_to_tasks.keys())[0]
        tasks_found = list(id_to_tasks[sample_id_found].keys())
        print(f"Sample ID {sample_id_found} has tasks: {tasks_found}")
    
    # Check for ID mismatches
    excel_ids = set(df_test['ID'].tolist())
    audio_ids = set(id_to_tasks.keys())
    missing_in_audio = excel_ids - audio_ids
    missing_in_excel = audio_ids - excel_ids
    
    if missing_in_audio:
        print(f"\nWARNING: {len(missing_in_audio)} IDs in Excel but not in audio files:")
        print(f"  Sample: {list(missing_in_audio)[:10]}")
    if missing_in_excel:
        print(f"\nINFO: {len(missing_in_excel)} IDs in audio files but not in Excel:")
        print(f"  Sample: {list(missing_in_excel)[:10]}")
    
    # Build wide manifest
    if "wide" in formats:
        wide_df = build_wide_manifest(df_test, id_to_tasks)
        wide_path = out_dir / "wide.test.csv"
        wide_df.to_csv(wide_path, index=False)
        print(f"\nSaved wide manifest to: {wide_path}")
        
        # Print summary
        task_cols = [f"{task}_path" for task in ALL_TASKS]
        missing_audio = (wide_df[task_cols].apply(
            lambda row: all(not p or p == "" for p in row), axis=1
        )).sum()
        print(f"IDs with missing audio files: {missing_audio}")
        
        # Show detailed breakdown
        if missing_audio > 0:
            missing_rows = wide_df[wide_df[task_cols].apply(
                lambda row: all(not p or p == "" for p in row), axis=1
            )]
            print(f"\nSample IDs with missing audio:")
            for idx, row in missing_rows.head(10).iterrows():
                print(f"  {row['ID']}: missing {sum(1 for col in task_cols if not row[col] or row[col] == '')} tasks")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build test manifest from Excel and audio files.")
    parser.add_argument(
        "--excel",
        type=Path,
        default=Path("data/sand_task1_test.xlsx"),
        help="Path to test Excel file.",
    )
    parser.add_argument(
        "--audio-root",
        type=Path,
        default=Path("data/test"),
        help="Root directory containing test audio subfolders (phonationA, etc.).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/manifests"),
        help="Output directory for manifests.",
    )
    parser.add_argument(
        "--formats",
        nargs="*",
        default=["wide"],
        help="Output formats: wide (default: wide only for test)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_test_manifest(
        excel_path=args.excel,
        audio_root=args.audio_root,
        out_dir=args.out_dir,
        formats=tuple(args.formats),
    )


if __name__ == "__main__":
    main()

