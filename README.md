# NX-421 Mini-project 2: EMG decoding with gradient boosting (variant 3)

Analysis of forearm sEMG for finger movement classification (NinaPro DB1) and finger joint angle regression (NinaPro DB8).

| Source | Content |
|---|---|
| `Part_1.ipynb` | NinaPro DB1, subject 2: quality control, preprocessing, 200 ms window features, `HistGradientBoostingClassifier` with `GridSearchCV`, evaluation, feature selection (mutual information) and PCA |
| `Part_2.ipynb` | DB1, 27 subjects: cross-subject feature comparison, training on 26 subjects, leave-one-subject-out CV, effect of the number of training subjects |
| `part3/Part3.ipynb` | DB8, subject 1: decode thumb and finger sensor trajectories (3, 6, 8, 11, 14) in calibrated glove units from forearm EMG |
| `report/P_report.tex` | Group report, with Part 3 in `report/part3.tex` and report figure assets in `figures/` |

## Setup

Two conda environments, both created the same way on macOS, Linux or Windows (with [mamba](https://mamba.readthedocs.io) or conda):

| Environment | File | Used for |
|---|---|---|
| `nx421-mp2` | `environment.yml` (Python 3.12) | Parts 1 and 2, the Part 3 report figures |
| `nx421-mp2-part3` | `environment-part3.yml` (Python 3.10) | Part 3 decoder |

```bash
mamba env create -f environment.yml          # or: conda env create -f ...
mamba env create -f environment-part3.yml
mamba run -n nx421-mp2       python -m ipykernel install --user --name nx421-mp2
mamba run -n nx421-mp2-part3 python -m ipykernel install --user --name nx421-mp2-part3
```

The Part 3 environment pins the versions the reported Part 3 results were produced with (NumPy 1.26.4, SciPy 1.13.1, pandas 2.2.2, scikit-learn 1.6.1). With the newer Parts 1–2 stack Part 3 also runs, but its validation selects slightly different settings (mean test R² 0.807 instead of 0.804). `part3/requirements.txt` lists the same pins for a pip venv.

**Data (not included):** download [NinaPro DB1](https://ninapro.hevs.ch/instructions/DB1.html) to `Data/DB1/s<k>/S<k>_A1_E1.mat` (subjects 1–27) and subject 1, exercise 1, acquisition 1 of [NinaPro DB8](https://ninapro.hevs.ch/instructions/DB8.html) to `Data/DB8/S1_E1_A1.mat`, relative to the repository root.

## Parts 1 and 2 · DB1 classification

```bash
mamba activate nx421-mp2
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=nx421-mp2 Part_1.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=nx421-mp2 Part_2.ipynb
```

Part 2 reads `results_part1.json`, which Part 1 writes. Both notebooks save report figures in `figures/`. They set `OMP_NUM_THREADS=1` and parallelise over CV folds. On a 14-core laptop, Part 1 takes about 10 minutes and Part 2 about 45 minutes.

The report uses redrawn versions of two Part 2 figures (`P2_loso.png`, `P2_learning_curve.png`), drawn at their printed size so that the text stays readable. Run this after `Part_2.ipynb`; it reads `results_part2.json`, replaces the two files in `figures/` and fits no model (a few seconds):

```bash
python part2_report_figures.py
```

## Part 3 · DB8 joint angle regression

Part 3 runs independently of Parts 1 and 2 (about 2 minutes). The decoder checks the expected file size and recording structure of the MAT file.

```bash
mamba activate nx421-mp2-part3
python -B -X utf8 part3/run.py
```

`run.py` executes all eight code cells of `part3/Part3.ipynb` in order, without plot windows. You can also open the notebook in Jupyter or VS Code, select the `nx421-mp2-part3` kernel, set the working directory to `part3/` and run all cells. The notebook checks the recording and establishes the split, selects timing and features, tunes the regressors and smoother, freezes the settings, refits on repetitions 1–8, evaluates repetitions 9–10, and generates figures.

- `part3/results/` contains the selected settings and checksum (`frozen.json`, `frozen.sha256`), test predictions (`test_predictions.csv`), scores (`evaluation.json`, `metrics.csv`) and diagnostics (`checks.json` and CSV tables). Mean test R² is 0.804 and mean RMSE 13.53 calibrated glove units (reproduced on Windows and macOS).
- `part3/figures/` contains PNG and PDF versions of the recording, validation, feature correlations, tracking and stability plots.
- `part3/Part3_executed.ipynb` captures the output of the headless run. Reruns replace the generated files in these three locations.

### Reproduce the two compact report figures

`part3/report_figures.py` reads the DB8 MAT file and the saved `trials.csv`, `pairs_selected.csv`, `correlations_selected.csv` and `test_predictions.csv`, and performs no model fitting. Run it after Part 3, in the main environment (it needs Arial installed):

```bash
mamba activate nx421-mp2
python -B -X utf8 part3/report_figures.py      # options: --results <dir>, --data <path>
```

It writes `Part3_2P_Recording.pdf` and `Part3_2P_Tracking.pdf` to the ignored `part3/figures/` directory. LaTeX reads the approved copies in the top-level `figures/` directory; regenerated copies render identically to them (PDF bytes can differ across systems).

## Report build and course submission

With XeLaTeX and Arial installed, compile the group report from `report/`. The second pass resolves citations and cross-references.

```bash
cd report
xelatex -halt-on-error P_report.tex
xelatex -halt-on-error P_report.tex
```

Open `report/P_report.pdf`. The working repository keeps the LaTeX sources and figure assets needed to build it. For the course code hand-in, use `Part_1.ipynb`, `Part_2.ipynb`, `environment.yml` `environment-part3.yml` and the source files in `part3/`. Run Part 1 first to generate the JSON needed by Part 2. Submit the report PDF and presentation recording as their own deliverables. Exclude MAT files, loose figures, LaTeX build files, generated results and executed notebook copies from the code hand-in.
