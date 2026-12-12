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

### 8. ZIP Code Centre Points

The recommender (`app.py` and `Notebooks/05_recommender_with_decline_flags_2023_2026.ipynb`) centres each search on the searched ZIP code's centre point, read from:

```text
Working Data/zip_centroids.csv.gz
```

The file has one row per ZIP code with three columns: `zip5`, `lat` and `lon`. It is committed to the repository so searches give the same results for everyone. If a ZIP code is not in the file, the recommender falls back to the average location of the nursing homes in that ZIP code (or, failing that, in its 3-digit ZIP prefix).

**Source:** U.S. Census Bureau, 2025 Gazetteer Files, ZIP Code Tabulation Areas (`2025_Gaz_zcta_national.zip`), from the [Census Gazetteer Files page](https://www.census.gov/geographies/reference-files/time-series/geo/gazetteer-files.html). Each row's centre is the ZCTA's internal point (`INTPTLAT`, `INTPTLONG`). ZCTAs closely approximate, but do not exactly match, USPS ZIP codes.

To rebuild the file, download and unzip the gazetteer, then run from the repository root:

```python
import pandas as pd

z = pd.read_csv('2025_Gaz_zcta_national.txt', sep='|', dtype={'GEOID': str})
z.columns = z.columns.str.strip()
out = pd.DataFrame({'zip5': z['GEOID'].str.zfill(5),
                    'lat': z['INTPTLAT'].round(6),
                    'lon': z['INTPTLONG'].round(6)})
out = out.dropna().drop_duplicates('zip5').sort_values('zip5')
out.to_csv('Working Data/zip_centroids.csv.gz', index=False, compression='gzip')
```

### Notebook Pipeline

Run the notebooks in order. Each one reads the outputs of the ones before it.

| Notebook | Produces | Read by |
|---|---|---|
| `01_combine_provider_info_2023_2026` | `Working Data/Provider Info Yearly/*_provider_info_monthly_combined.csv` | 02, 04, 05, 06, `app.py` |
| `02_provider_info_features_2023_2026` | `Processed Data/nursing_home_provider_features_2023_2026.csv.gz` (facility-month panel of the 12 measures) | 03, 04 |
| `03_inspection_features_and_alt_labels_2023_2026` — **inspection features and alternative labels** | `Processed Data/nursing_home_target_labels_2023_2026.csv.gz`: inspection-timing features used by the 04 models, plus alternative event labels | 04 |
| | `Processed Data/nursing_home_decline_labels_2023_2026.csv.gz`: alternative percentile decline labels | 04 (only when `FAST_MODE = False`) |
| `04_target_labels_and_models_2023_2026` — **primary target labels and models** | Builds the four primary labels (`y_staffing`, `y_workforce`, `y_safety`, `y_quality`, section 4), trains and evaluates the models, and writes `Working Data/Report Models/` (`latest_homes_with_flags.csv`, `flag_models.csv`, `data_collection_intervals.csv`, `model_comparison.csv`, …) | 05, 06, `app.py` |
| `05_recommender_with_decline_flags_2023_2026` | Recommender walkthrough (no files written) | — |
| `06_report_figures_2023_2026` | `Working Data/Report Figures/` | report |

**Where labels are created:** the labels the models predict are defined in Notebook 04, section 4, not in Notebook 03. They stay in Notebook 04 because their thresholds are set on the training months only. Notebook 03's labels are alternative definitions used only in Notebook 04's label robustness check (section 12).

### Reproducibility

The original CMS datasets are downloaded directly from their source rather than stored in this repository. CMS may periodically update its annual archives, particularly for the current reporting year. As a result, rerunning the data processing notebook at a later date may produce different results. The compressed processed datasets included in this repository provide a consistent reference for subsequent analyses.

**Full mode and fast mode.** Notebook 04 runs in full mode (`FAST_MODE = False`), and the results and figures in the report come from that run (about 30 minutes on a 16 GB laptop). For a quicker run, set `FAST_MODE = True`. It trains the random forests with 40 trees instead of 200, uses 30 bootstrap draws instead of 100, and skips the extended analyses, including the label robustness check. The data, labels and train/validation/test split are the same in both modes, but model results differ slightly: for example, the staffing random forest's test lift is 2.10 in full mode and 2.06 in fast mode. After rerunning Notebook 04, rerun Notebook 06 so the report figures match.
