"""Generate the Google Colab training notebook (`colab/hoard_ai_triage_colab.ipynb`)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT = ROOT_DIR / "colab" / "hoard_ai_triage_colab.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


def main() -> None:
    cells = [
        md(
            "# Hoard AI: training and calibration in Google Colab\n\n"
            "Trains the three-way save-path triage stack (`TRACK` / `REVIEW` / `REJECT`) and exports "
            "`hoard_triage.bin` (< 100 KB in RAM, pure Rust inference):\n\n"
            "1. Layer A (8 KB): signed FNV-1a hashed char n-grams (3-5) + segment tokens, quantized to `i8`.\n"
            "2. Model 1 (~39 KB): compact LightGBM (80 trees, depth 5) on route + slug + OS.\n"
            "3. Model 2 (~35 KB): compact LightGBM (70 trees, depth 5) fusing `p_route` + catalog + disk features.\n"
            "4. Calibration: Platt scaling + class-conditional split conformal thresholds.\n"
        ),
        code(
            "!pip -q install lightgbm scikit-learn pandas pyarrow matplotlib\n"
            "import json, os\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "import lightgbm as lgb\n"
            "print('LightGBM:', lgb.__version__)"
        ),
        md(
            "## 1. Upload dataset bundle (`hoard_colab_bundle.zip`)\n"
            "Upload the bundle containing `python/features.py`, `python/train_and_export.py`, "
            "`data/route_dataset.parquet`, and `data/disk_dataset.parquet`."
        ),
        code(
            "from google.colab import files\n"
            "import zipfile\n\n"
            "uploaded = files.upload()\n"
            "for name in uploaded:\n"
            "    if name.endswith('.zip'):\n"
            "        with zipfile.ZipFile(name, 'r') as z:\n"
            "            z.extractall('/content/hoard_ai')\n"
            "print('Extracted:', sorted(os.listdir('/content/hoard_ai')))"
        ),
        md(
            "## 2. Optional: merge labeled local disk dumps (`windows_features.jsonl`)\n"
            "If you dumped real disk features with `hoard-triage dump-features` and labeled rows "
            "(`label: 0` or `1`), this cell merges them into `disk_dataset.parquet` before training."
        ),
        code(
            "EXTRA_JSONL = Path('/content/windows_features.jsonl')\n"
            "DISK_PQ = Path('/content/hoard_ai/data/disk_dataset.parquet')\n\n"
            "import sys\n"
            "sys.path.insert(0, '/content/hoard_ai/python')\n"
            "from features import DISK_FEATURE_NAMES\n\n"
            "if EXTRA_JSONL.exists():\n"
            "    df_disk = pd.read_parquet(DISK_PQ)\n"
            "    extra = []\n"
            "    for line in EXTRA_JSONL.read_text().splitlines():\n"
            "        if not line.strip(): continue\n"
            "        row = json.loads(line)\n"
            "        if row.get('label') not in (0, 1): continue\n"
            "        d_vals = row['disk_features']\n"
            "        item = {\n"
            "            'raw_path': row['canonical_path'],\n"
            "            'canonical_path': row['canonical_path'],\n"
            "            'slug': row['slug'],\n"
            "            'os_kind': int(row['os_kind']),\n"
            "            'label': int(row['label']),\n"
            "            'source': 'real_local_dump',\n"
            "            'because': None,\n"
            "            'weight': 3.0,\n"
            "            'num_users': 1,\n"
            "            'is_real': 1,\n"
            "            'catalog_confidence': np.nan if row.get('catalog_confidence') is None else float(row['catalog_confidence']),\n"
            "            'is_catalog_exact': np.nan if row.get('is_catalog_exact') is None else float(row['is_catalog_exact']),\n"
            "            'source_kind': np.nan,\n"
            "            'num_candidates': np.nan,\n"
            "            'candidate_rank': np.nan,\n"
            "        }\n"
            "        for name, val in zip(DISK_FEATURE_NAMES, d_vals):\n"
            "            item[name] = float(val)\n"
            "        extra.append(item)\n"
            "    if extra:\n"
            "        df_disk = pd.concat([df_disk, pd.DataFrame(extra)], ignore_index=True)\n"
            "        df_disk.to_parquet(DISK_PQ, index=False)\n"
            "        print(f'Merged {len(extra)} labeled rows into disk_dataset.parquet')\n"
            "else:\n"
            "    print('No extra JSONL uploaded; training with bundle datasets.')"
        ),
        md("## 3. Train, calibrate, and export `hoard_triage.bin`"),
        code(
            "import sys\n"
            "sys.path.insert(0, '/content/hoard_ai/python')\n"
            "import train_and_export as te\n\n"
            "te.DATA_DIR = Path('/content/hoard_ai/data')\n"
            "te.MODEL_DIR = Path('/content/hoard_ai/models')\n"
            "te.main()\n\n"
            "metrics = json.loads((te.MODEL_DIR / 'metrics.json').read_text())\n"
            "print(json.dumps(metrics, indent=2))"
        ),
        md("## 4. Plot feature gains and download `hoard_triage.bin`"),
        code(
            "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n"
            "for ax, key, title in [\n"
            "    (axes[0], 'top_features_model_1', 'Model 1 (route + slug) gain'),\n"
            "    (axes[1], 'top_features_model_2', 'Model 2 (route + disk) gain'),\n"
            "]:\n"
            "    items = metrics[key][::-1]\n"
            "    ax.barh([k for k, _ in items], [v for _, v in items])\n"
            "    ax.set_title(title)\n"
            "plt.tight_layout()\n"
            "plt.show()\n\n"
            "from google.colab import files\n"
            "files.download('/content/hoard_ai/models/hoard_triage.bin')"
        ),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "cells": cells,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, indent=2) + "\n")
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
