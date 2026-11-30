# SIADS-699-Capstone---Nursing-Home-Quality-and-Recommendation-System
## Project Setup and Data Processing

### 1. Clone the Repository

Clone this repository using VS Code, GitHub Codespaces, or the terminal:

```bash
git clone https://github.com/mmkhan16/SIADS-699-Capstone---Nursing-Home-Quality-and-Recommendation-System.git
cd SIADS-699-Capstone---Nursing-Home-Quality-and-Recommendation-System
```

### 2. Set Up the Python Environment

Create a virtual environment:

```bash
python3 -m venv .venv
```

Activate the virtual environment (macOS/Linux):

```bash
source .venv/bin/activate
```

Install the required Python packages:

```bash
pip install -r requirements.txt
```

If using VS Code or GitHub Codespaces, ensure that the Python and Jupyter extensions are installed and select `.venv` as the notebook kernel.

### 3. Download and Process CMS Nursing Home Data

Open the following notebook:

```text
Notebooks/01_combine_provider_info_2023_2026.ipynb
```

Run all cells in sequential order.

The notebook automatically downloads the 2023–2026 annual nursing home data archives directly from the [CMS Nursing Home Data Archives](https://data.cms.gov/provider-data/archived-data/nursing-homes).

The original ZIP files are stored locally in the `Datasets/` directory. Due to their large file sizes, these files are excluded from GitHub through `.gitignore`.

The notebook extracts, combines, and validates the monthly provider information files and generates four yearly CSV files in:

```text
Working Data/Provider Info Yearly/
```
*Note: If you run into an SSL error when running the cell to download the CMS data, run this in your terminal to resolve the issue: brew install ca-certificates

### 4. Compress the Processed Data

Due to GitHub's individual file size limit of 100 MiB, the processed CSV files are compressed before being uploaded to the repository.

From the root of the repository, run:

```bash
gzip -k "Working Data/Provider Info Yearly/"*.csv
```

The `-k` argument preserves the original CSV files.

Check the compressed file sizes:

```bash
du -h "Working Data/Provider Info Yearly/"*.gz
```

The resulting compressed files are:

- `2023_provider_info_monthly_combined.csv.gz`
- `2024_provider_info_monthly_combined.csv.gz`
- `2025_provider_info_monthly_combined.csv.gz`
- `2026_provider_info_monthly_combined.csv.gz`

### 5. Access the Processed Data

The compressed CSV files can be read directly using Pandas without manually extracting them.

```python
from pathlib import Path
import pandas as pd

BASE = Path.cwd()

if BASE.name == "Notebooks":
    BASE = BASE.parent

DATA_DIR = BASE / "Working Data" / "Provider Info Yearly"

df = pd.read_csv(
    DATA_DIR / "2023_provider_info_monthly_combined.csv.gz"
)
```

Users who only need the processed provider information datasets can use the compressed files included in the repository and skip the initial data download and processing steps.

### 6. Version Control and Data Storage

The following files are excluded from GitHub to avoid storing large raw datasets, duplicate uncompressed files, and environment-specific files:

```gitignore
.venv/
Datasets/*.zip
Datasets/*.part
Working Data/Provider Info Yearly/*.csv
.ipynb_checkpoints/
__pycache__/
.DS_Store
```

Only the compressed processed datasets, notebooks, documentation, and configuration files should be committed.

To commit updated processed datasets:

```bash
git add "Working Data/Provider Info Yearly/"*.csv.gz
git commit -m "Update processed provider information datasets"
git push origin main
```

### 7. Running the Recommendation System

To run the recommendation application, run this in terminal within the virtual environment:

```bash
python -m streamlit run app.py
```

### Reproducibility

The original CMS datasets are downloaded directly from their source rather than stored in this repository. CMS may periodically update its annual archives, particularly for the current reporting year. As a result, rerunning the data processing notebook at a later date may produce different results. The compressed processed datasets included in this repository provide a consistent reference for subsequent analyses.
