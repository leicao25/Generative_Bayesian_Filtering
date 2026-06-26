"""Load ECG dataset arrays from NPZ files."""

import kagglehub
from pathlib import Path

data_dir = Path(__file__).parent / "data"
data_dir.mkdir(parents=True, exist_ok=True)
path = kagglehub.dataset_download(
    "mondejar/mitbih-database",
    output_dir=str(data_dir),
)

print("Path to dataset files:", path)