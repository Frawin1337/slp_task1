from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List, Optional

from manifest_builder import build_all_manifests


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build audio manifests for WavLM and OpenSmile.")
    parser.add_argument(
        "--excel",
        type=Path,
        default=Path("data/sand_task_1.xlsx"),
        help="Path to Excel file containing splits and metadata.",
    )
    parser.add_argument(
        "--audio-root",
        type=Path,
        default=Path("data/training"),
        help="Root directory containing phonation*/rhythm* subfolders.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/manifests"),
        help="Output directory for manifests.",
    )
    parser.add_argument(
        "--splits",
        nargs="*",
        default=["train", "val"],
        help="Which splits to export (default: train val).",
    )
    parser.add_argument(
        "--formats",
        nargs="*",
        default=["wide", "json", "task_csv", "wavlm_jsonl", "opensmile_lists"],
        help="Output formats: wide json task_csv wavlm_jsonl opensmile_lists",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_all_manifests(
        excel_path=args.excel,
        audio_root=args.audio_root,
        out_dir=args.out_dir,
        splits=args.splits,
        formats=args.formats,
    )


if __name__ == "__main__":
    main()


