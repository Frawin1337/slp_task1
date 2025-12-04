## Audio manifests for WavLM Base+ and OpenSmile

This project includes a small utility to link patient IDs from the Excel file to their corresponding `.wav` recordings and export manifests suitable for downstream feature extraction with WavLM Base+ and OpenSmile.

### Assumptions
- Excel file at `data/sand_task_1.xlsx` with sheets:
  - `Training Baseline - Task 1`
  - `Validation Baseline - Task 1`
- Columns: `ID, Age, Sex, Class` with IDs like `ID000, ID001, ...` (not contiguous).
- Audio directories under `data/training/`:
  - `phonationA`, `phonationE`, `phonationI`, `phonationO`, `phonationU`
  - `rhythmKA`, `rhythmPA`, `rhythmTA`
- Filenames follow: `ID000_phonationA.wav`, `ID000_rhythmKA.wav`, etc.

### Install deps (Python 3.12)

**IMPORTANT: CUDA Setup for GPU Training**

By default, `pip install -r requirements.txt` installs PyTorch without CUDA support (CPU-only). For GPU training, you need to install PyTorch with CUDA separately.

1. **Check your CUDA version:**
   ```bash
   nvidia-smi
   ```
   Look for "CUDA Version" in the output.

2. **Install PyTorch with CUDA support:**
   - For CUDA 11.8:
     ```bash
     pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
     ```
   - For CUDA 12.1:
     ```bash
     pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
     ```
   - For other CUDA versions, visit: https://pytorch.org/get-started/locally/

3. **Install remaining dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify CUDA is available:**
   ```bash
   python scripts/check_cuda.py
   ```
   This will show your PyTorch version, CUDA availability, and GPU information.

**Note:** If you don't have an NVIDIA GPU or CUDA drivers, training will use CPU (much slower but still works).

### Build manifests (default paths)
```bash
python scripts/build_manifest.py
```
Outputs are written to `data/manifests/`:
- `wide.train.csv`, `wide.val.csv` (one row per ID with 8 task paths)
- `manifest.train.json`, `manifest.val.json` (dict keyed by ID)
- `manifest_<task>.train.csv`, `manifest_<task>.val.csv` (per-task narrow CSVs)
- `wavlm.train.jsonl`, `wavlm.val.jsonl` (one record per ID×task)
- `filelist_<task>.train.txt`, `filelist_<task>.val.txt` (plain path lists for OpenSmile)

### Custom paths / formats
```bash
python scripts/build_manifest.py \
  --excel data/sand_task_1.xlsx \
  --audio-root data/training \
  --out-dir data/manifests \
  --splits train val \
  --formats wide json task_csv wavlm_jsonl opensmile_lists
```

### Notes for feature extraction
- WavLM: consume `wavlm.<split>.jsonl` or per-task CSVs; each record includes `path`, `id`, `label`, `task`.
- OpenSmile: use `filelist_<task>.<split>.txt` or `manifest_<task>.<split>.csv` for batch runs.

## End-to-end preprocessing + feature extraction (single script)

Run WavLM (layers 0–12) and OpenSmile eGeMAPS with conservative preprocessing (16 kHz, peak norm −1 dBFS, light trim). Cache is overwritten each run.

```bash
python scripts/feature_extract.py \
  --manifest data/manifests/manifest_phonationA.train.csv \
  --cache-root cache \
  --layers 0 1 2 3 4 5 6 7 8 9 10 11 12 \
  --overwrite
```

- For wide manifests (e.g., `wide.train.csv`), specify tasks:
```bash
python scripts/feature_extract.py \
  --manifest data/manifests/wide.train.csv \
  --tasks phonationA rhythmKA \
  --overwrite
```


