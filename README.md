# NX-421 Mini-project 2: EMG decoding with gradient boosting (variant 3)

Analysis of forearm sEMG for finger movement classification (NinaPro DB1) and finger joint angle regression (NinaPro DB8).

| Source | Content |
|---|---|
| `Part_1.ipynb` | NinaPro DB1, subject 2: quality control, preprocessing, 200 ms window features, `HistGradientBoostingClassifier` with `GridSearchCV`, evaluation, feature selection (mutual information) and PCA |
| `Part_2.ipynb` | DB1, 27 subjects: cross-subject feature comparison, training on 26 subjects, leave-one-subject-out CV, effect of the number of training subjects |
| `part3/Part3.ipynb` | DB8, subject 1: decode thumb and finger sensor trajectories (3, 6, 8, 11, 14) in calibrated glove units from forearm EMG |
| `report/P_report.tex` | Group report, with Part 3 in `report/part3.tex` and report figure assets in `figures/` |

## Parts 1 and 2 · DB1 classification

Download [NinaPro DB1](https://ninapro.hevs.ch/instructions/DB1.html) separately. Place the files at `Data/DB1/s<k>/S<k>_A1_E1.mat` for subjects 1–27, relative to the repository root.

From the repository root, use the group's Python 3.12 environment in `environment.yml`.

```bash
mamba env create -f environment.yml      # or: conda env create -f environment.yml
mamba activate nx421-mp2                 # or: conda activate nx421-mp2
python -m ipykernel install --user --name nx421-mp2
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=nx421-mp2 Part_1.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=nx421-mp2 Part_2.ipynb
```

Part 2 reads `results_part1.json`, which Part 1 writes. Both notebooks save report figures in `figures/`. They set `OMP_NUM_THREADS=1` and parallelise over CV folds. On the group's 14-core laptop, Part 1 took about 10 minutes and Part 2 about 45 minutes.

## Part 3 · DB8 joint angle regression

Download subject 1, exercise 1, acquisition 1 from [NinaPro DB8](https://ninapro.hevs.ch/instructions/DB8.html). Place the extracted MAT file at `Data/DB8/S1_E1_A1.mat` relative to the repository root. The decoder checks the expected file size and recording structure. Part 3 runs independently of Parts 1 and 2.

Use 64-bit Python 3.10.4 and the pinned `part3/requirements.txt`. Part 3 was audited with NumPy 1.26.4, SciPy 1.13.1, pandas 2.2.2, Matplotlib 3.9.0 and scikit-learn 1.6.1. The Parts 1–2 environment specifies Python 3.12, NumPy 2.3, SciPy 1.15, pandas 3.0, Matplotlib 3.11 and scikit-learn 1.9. Numerical agreement under that stack has yet to be verified.

From the repository root on Windows PowerShell:

```powershell
# Use the path to your Python 3.10.4 executable if the launcher is unavailable.
py -3.10 -m venv .venv-part3
.\.venv-part3\Scripts\python.exe -m pip install -r part3/requirements.txt
.\.venv-part3\Scripts\python.exe -B -X utf8 part3/run.py
```

On macOS or Linux:

```bash
python3.10 -m venv .venv-part3
.venv-part3/bin/python -m pip install -r part3/requirements.txt
.venv-part3/bin/python -B -X utf8 part3/run.py
```

`run.py` executes all eight code cells in order. You can also open `part3/Part3.ipynb` in Jupyter or VS Code, select the Part 3 environment, set the working directory to `part3/` and run all cells. The notebook checks the recording and establishes the split, selects timing and features, tunes the regressors and smoother, freezes the settings, refits on repetitions 1–8, evaluates repetitions 9–10, and generates figures.

- `part3/results/` contains the selected settings and checksum (`frozen.json`, `frozen.sha256`), test predictions (`test_predictions.csv`), scores (`evaluation.json`, `metrics.csv`) and diagnostics (`checks.json` and CSV tables). For the audited run, mean test R² was 0.804 and mean RMSE was 13.53 calibrated glove units.
- `part3/figures/` contains PNG and PDF versions of the recording, validation, feature correlations, tracking and stability plots.
- `part3/Part3_executed.ipynb` captures the output of the headless run. Reruns replace the generated files in these three locations.

### Reproduce the two compact report figures

`part3/report_figures.py` reads the DB8 MAT file and the saved `trials.csv`, `pairs_selected.csv`, `correlations_selected.csv` and `test_predictions.csv`. Use the outputs from a completed Part 3 run or point to existing audited results with `--results <directory>`. Use `--data <path>` if the MAT file is stored elsewhere. The exporter reads the saved predictions directly and performs no model fitting.

Use a separate Python 3.13 environment with Arial installed. From the repository root on Windows PowerShell:

```powershell
py -3.13 -m venv .venv-part3-figures
.\.venv-part3-figures\Scripts\python.exe -m pip install -r part3/requirements-report-figures.txt
.\.venv-part3-figures\Scripts\python.exe -B -X utf8 part3/report_figures.py
```

On macOS or Linux, use `python3.13 -m venv .venv-part3-figures` and substitute `.venv-part3-figures/bin/python` for the Windows executable. The exporter writes `Part3_2P_Recording.pdf` and `Part3_2P_Tracking.pdf` to the ignored `part3/figures/` directory. LaTeX reads the approved copies in the top-level `figures/` directory. The regenerated PDFs matched both approved copies byte for byte on Windows with Python 3.13.3, Matplotlib 3.11.2 and Arial. Font files and rendering libraries can affect PDF bytes across systems.

## Report build and course submission

With XeLaTeX and Arial installed, compile the group report from `report/`. The second pass resolves citations and cross-references.

```bash
cd report
xelatex -halt-on-error P_report.tex
xelatex -halt-on-error P_report.tex
```

Open `report/P_report.pdf`. The working repository keeps the LaTeX sources and figure assets needed to build it. For the course code hand-in, use `Part_1.ipynb`, `Part_2.ipynb`, `environment.yml` and the seven source and dependency files in `part3/`. Run Part 1 first to generate the JSON needed by Part 2. Submit the report PDF and presentation recording as their own deliverables. Exclude MAT files, loose figures, LaTeX build files, generated results and executed notebook copies from the code hand-in.
