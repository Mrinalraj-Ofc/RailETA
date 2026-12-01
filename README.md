# RailETA — Gati-Setu

**Dynamic, data-driven railway delay and section-running-time prediction prototype**  
SIH 2026 · Problem Statement SIH26028 · Team STATUS-200

RailETA is the machine-learning prototype supplied for the Gati-Setu concept. It contains three Jupyter training workflows, historical Indian Railways datasets, saved model artifacts, and a small Streamlit demonstration using the trained XGBoost model.

> **Scope note:** This repository is a research/demo prototype, not a live Indian Railways ETA service. The supplied data is historical (September 2024 for the RSTGCN workflows). Live RTIS/GPS, signal/COA, weather, congestion, administrative-event feeds, Kalman filtering, SHAP explanations, confidence intervals, the full API/database stack, and a React live map are described in the proposal but are not implemented in the supplied code yet.

## What is included

| Component | What it does | Status |
|---|---|---|
| `XGBoost_Train_RailETA.ipynb` | Predicts **actual running time for the next route section**, in minutes | Implemented |
| `LSTM_Train_RailETA_NoTensorFlow.ipynb` | Uses five-station delay sequences to predict next-station arrival delay with scikit-learn `MLPRegressor` | Implemented as an MLP baseline; **not an LSTM** |
| `GNN_Train_RailETA.ipynb` | Station graph + lagged station delay features to predict current-day mean arrival delay | Implemented as a basic PyTorch GCN |
| `models/` | Saved models, scalers, metadata, and metric CSVs | Included |
| `app.py` | Streamlit form for the XGBoost section-running-time model | Demo app |
| `data/raw/` | Supplied historical datasets | Included; large, use Git LFS |

### Important model interpretation

The three models predict different targets at different levels of aggregation, so their MAE/RMSE/R² values must **not** be compared as if they were competing models on the same task:

- XGBoost: next-section actual running time (minutes).
- Sequence MLP: next-station arrival delay (minutes), based on the preceding five stations.
- GNN: current-day station-average arrival delay (minutes), using previous observed station-delay records and graph neighbours.

The notebook named `LSTM_Train_RailETA_NoTensorFlow.ipynb` explicitly trains an `MLPRegressor`. It is a sequence-based neural-network baseline, **not a recurrent LSTM**. Do not describe it as an LSTM in a viva, report, or presentation unless it is replaced with a real recurrent model and retrained.

## Reported results in the supplied metric files

These values are read from the included `models/*_metrics.csv` files; they are not a fresh rerun performed by this README.

| Workflow | Split | MAE (min) | RMSE (min) | R² |
|---|---:|---:|---:|---:|
| XGBoost | Test | 48.69 | 166.45 | 0.3252 |
| Sequence MLP | Future Test | 11.18 | 31.20 | 0.8537 |
| GNN | Future Test | 14.56 | 23.95 | 0.3144 |

RMSE is much larger than MAE in the XGBoost results, indicating some large errors/outliers. Evaluate the model against a simple baseline (for example, scheduled section time plus current delay) and inspect large-error cases before claiming operational accuracy.

## Requirements

- Python **3.13** is the recommended common environment for this package.
- Windows 10/11, macOS, and Linux are supported in principle.
- 8 GB RAM is a practical minimum; 16 GB or more is recommended for the larger CSV workflows.
- Disk space: allow at least 3 GB for the extracted project, Python environment, and notebook working files.
- CPU execution is supported. A CUDA GPU is optional; the GNN notebook automatically selects CUDA if available and otherwise uses CPU.

The saved scikit-learn MLP artifact reports a scikit-learn 1.9.0 training version. Use the pinned versions in `requirements.txt` when loading the supplied model artifacts. Loading pickle/joblib files from untrusted sources is unsafe; only load artifacts from this project/source you trust.

## 1. Download and extract

Clone the repository (after it is published) or download the ZIP and extract it. Keep the project folder structure unchanged:

```text
RailETA/
├── app.py
├── requirements.txt
├── README.md
├── XGBoost_Train_RailETA.ipynb
├── LSTM_Train_RailETA_NoTensorFlow.ipynb
├── GNN_Train_RailETA.ipynb
├── data/raw/...
└── models/...
```

Run commands below from the `RailETA` project root (the folder containing the notebooks).

## 2. Create an isolated Python environment

### Windows PowerShell

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt:

```bat
.venv\Scripts\activate.bat
```

### macOS / Linux

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `python3.13` is not available, install Python 3.13 from python.org (Windows/macOS) or your distribution's supported Python package manager. Avoid mixing system Python packages with this project's virtual environment.

### PyTorch installation note

The requirements file installs the CPU-compatible PyTorch package from the normal Python package index. If pip cannot find a wheel for your OS/Python combination, use the official PyTorch installation selector at https://pytorch.org/get-started/locally/ and choose your OS, pip, Python, and CPU (or CUDA if configured), then install the selected command. Re-run `pip install -r requirements.txt` afterward if needed.

## 3. Start Jupyter

```bash
python -m ipykernel install --user --name raileta --display-name "Python (RailETA)"
jupyter lab
```

In Jupyter, open one notebook at a time. Select **Kernel → Change Kernel → Python (RailETA)**. Run cells from top to bottom.

### Recommended order

1. `XGBoost_Train_RailETA.ipynb` — baseline for section running time.
2. `LSTM_Train_RailETA_NoTensorFlow.ipynb` — sequence-based MLP baseline.
3. `GNN_Train_RailETA.ipynb` — graph-based station-delay baseline.

Training may take time and RAM, especially for XGBoost and GNN. The notebooks save their artifacts under `models/`. Do not run all notebooks simultaneously on a low-memory machine.

### Data paths

The notebooks expect paths relative to the project root. If a notebook reports `FileNotFoundError`, check that Jupyter's working directory is the `RailETA` root and that the extracted `data/raw/` folders are present. In Jupyter, you can inspect it with:

```python
import os
print(os.getcwd())
print(os.path.exists("data/raw/rstgcn/train_routes_Sep2024.csv"))
```

Do not rename the dataset files unless you also update the corresponding path variables in the notebooks.

## 4. Run the Streamlit demo locally

The demo loads `models/section_xgboost.pkl` and `models/xgboost_features.pkl`. It predicts the running time of **one next railway section** and, if you enter an actual departure time, converts that duration into an estimated next-station arrival clock time.

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501).

The app requires the trained model artifacts but does not require the raw CSV datasets. It is a demonstration form, not a live feed integration or a complete multi-station route ETA service.

## 5. Deploy the demo with Streamlit Community Cloud

1. Push this repository to GitHub (see the Git instructions below).
2. Visit https://share.streamlit.io/ and sign in with GitHub.
3. Choose **Create app**, select the repository, branch, and `app.py` as the main file.
4. Set the Python version to 3.13 if the deployment settings offer a version selector.
5. Deploy. The app needs `app.py`, `requirements.txt`, and the two XGBoost model files:
   - `models/section_xgboost.pkl`
   - `models/xgboost_features.pkl`
6. After deployment, copy the public app URL and share it with users.

Do not upload secrets or API keys into the repository. No secrets are needed by this current demo. Streamlit Community Cloud has platform limits; if deployment fails due to memory, dependency wheels, or repository/LFS download limits, use a Docker-based host or a small VM and build a Docker deployment separately.

## 6. Publish to GitHub

### Install Git and Git LFS

- Install Git: https://git-scm.com/downloads
- Install Git LFS: https://git-lfs.com/

From the project root:

```bash
git lfs install
git lfs track "data/raw/**/*.csv"
git lfs track "data/raw/**/*.json"
git add .gitattributes
git init
git add .
git status
git commit -m "Add RailETA ML project and Streamlit demo"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

Replace the remote URL with the repository URL you create on GitHub. If the repository already exists and has a remote, do not add a duplicate remote; check it with `git remote -v`.

**Large-file warning:** several supplied raw datasets are tens or hundreds of MB. GitHub rejects ordinary Git files over 100 MB, so Git LFS is required for the large CSV/JSON datasets. The complete raw-data set is roughly 630 MB uncompressed. Git LFS storage and monthly bandwidth quotas apply; check your GitHub plan before pushing. If quotas are a problem, keep large datasets in a permitted dataset/object-storage location and document download instructions instead of committing them to normal Git history.

For a code-only clone that does not download LFS objects automatically:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
cd YOUR-REPOSITORY
git lfs pull
```

On Windows PowerShell, use:

```powershell
$env:GIT_LFS_SKIP_SMUDGE="1"
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
cd YOUR-REPOSITORY
git lfs pull
```

## 7. How another user runs it

After you share the GitHub repository link, another user should:

1. Install Git, Git LFS, and Python 3.13.
2. Clone the repository and fetch the LFS files:

   ```bash
   git lfs install
   git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
   cd YOUR-REPOSITORY
   git lfs pull
   ```

3. Create and activate a virtual environment using the Windows or macOS/Linux commands above.
4. Install dependencies:

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

5. For model training, launch `jupyter lab`, select the RailETA kernel, and run a notebook from top to bottom.
6. For the demo app, run `streamlit run app.py`.
7. For the deployed version, open the Streamlit URL you share; no local Python setup is needed just to use the hosted demo.

## 8. Troubleshooting

| Problem | What to check |
|---|---|
| `FileNotFoundError` for CSV/JSON | Working directory is the project root; run `git lfs pull`; check exact case-sensitive path and filename |
| GitHub rejects a large file | Confirm Git LFS is installed and the large file is tracked before `git add`; a file already committed to Git history may need history cleanup |
| `ModuleNotFoundError` | Activate `.venv`, then run `pip install -r requirements.txt` |
| Jupyter uses the wrong Python | Select the `Python (RailETA)` kernel |
| PyTorch wheel not found | Use the official PyTorch selector and choose a compatible Python/OS/CPU or CUDA build |
| Model loading/version warnings | Use the pinned versions in `requirements.txt`; retrain/export artifacts if you intentionally change core ML library versions |
| Out-of-memory or slow training | Close other notebooks/apps, run one workflow at a time, use a machine with more RAM, or sample the training data for experimentation |
| Streamlit says model file missing | Ensure both required model files exist under `models/` and are included in the deployed repository/LFS checkout |

## 9. Known limitations and recommended corrections

These are important technical findings from reviewing the supplied files:

1. **The “LSTM” workflow is not an LSTM.** It uses `sklearn.neural_network.MLPRegressor` on flattened five-station sequences. Its saved model is also an MLP. The notebook name is retained to avoid breaking your existing references, but describe it accurately as a sequence MLP until a true LSTM is implemented and retrained.
2. **The three reported model scores are not directly comparable.** They predict different targets and aggregation levels (section runtime, next-station delay, and station-day average delay).
3. **GNN lag semantics need tightening.** The current GNN notebook uses `groupby("station").shift(1/2/3)`, which means previous observed station records, not guaranteed previous calendar days if a station has missing dates. Before making a strict “previous 1/2/3 days” claim, reindex each station to a daily calendar and retrain/evaluate.
4. **The XGBoost test error is high.** Supplied test MAE is about 48.69 minutes and RMSE about 166.45 minutes. Add a simple timetable/current-delay baseline, inspect outliers, and report metrics by route/train type before claiming accuracy.
5. **The proposal's real-time components are future work.** No live GPS/RTIS/COA/signal/weather connector, Kalman filter, 30-second streaming, SHAP attribution, calibrated confidence interval, FastAPI service, PostGIS/TimescaleDB, Redis, or React map is present in these ZIPs.
6. **No fresh training was performed during this packaging review.** Existing notebooks and saved metrics were inspected; metric files are reproduced as supplied.

### Suggested next development milestones

- Correct the GNN calendar-day lag construction and retrain.
- Rename/replace the sequence MLP with a real LSTM only if the project requires a recurrent model.
- Establish one common prediction target and evaluation protocol for fair model comparison.
- Add baseline comparisons, grouped error analysis, and prediction intervals calibrated on validation data.
- Add SHAP explanations for the tree model.
- Build a FastAPI inference layer and only then connect live feeds/streaming/storage/frontend.
- Add automated tests for feature order, missing values, time parsing, and model loading.

## Project and proposal alignment

The supporting Gati-Setu brief and SIH presentation describe a broader solution: live GPS/RTIS and signal inputs, IMD weather, Kalman filtering, Redis Streams/MQTT, XGBoost → LSTM → GNN, SHAP explanations, FastAPI, PostgreSQL/PostGIS/TimescaleDB, Redis, React/Leaflet, and Docker Compose. Those are the intended architecture, not all implemented components of the supplied RailETA notebooks. Keep this distinction explicit in demos and documentation.
