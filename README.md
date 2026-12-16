# NX-421 Mini-project 2: EMG decoding with gradient boosting (variant 3)

Analysis of forearm sEMG for finger movement classification (NinaPro DB1) and finger joint angle regression (NinaPro DB8).

| Source | Content |
|---|---|
| `Part_1.ipynb` | NinaPro DB1, subject 2: quality control, preprocessing, 200 ms window features, `HistGradientBoostingClassifier` with `GridSearchCV`, evaluation, feature selection (mutual information) and PCA |
| `part2/Part2.ipynb` | DB1, 27 subjects: feature comparison across subjects, personal vs pooled training on subject 2, leave-one-subject-out CV with donor-only selection, effect of the number of training subjects (subject 27) |
| `part3/Part3.ipynb` | DB8, subject 1: decode thumb and finger sensor trajectories (3, 6, 8, 11, 14) in calibrated glove units from forearm EMG |
| `report/P_report.tex` | Group report, with Part 3 in `report/part3.tex` and report figures in `figures/` |

## Setup

Two conda environments, both created the same way on macOS, Linux or Windows (with [mamba](https://mamba.readthedocs.io) or conda):

| Environment | File | Used for |
|---|---|---|
| `nx421-mp2` | `environment.yml` (Python 3.12) | Part 1, the Part 3 report figures |
| `nx421-mp2-py310` | `environment-py310.yml` (Python 3.10) | Parts 2 and 3 |

```bash
mamba env create -f environment.yml          # or: conda env create -f ...
mamba env create -f environment-py310.yml
mamba run -n nx421-mp2       python -m ipykernel install --user --name nx421-mp2
mamba run -n nx421-mp2-py310  python -m ipykernel install --user --name nx421-mp2-py310
```

The Python 3.10 environment pins the versions the reported Part 2 and Part 3 results were produced with (NumPy 1.26.4, SciPy 1.13.1, pandas 2.2.2, scikit-learn 1.6.1). With the newer Python 3.12 stack both parts also run, but the numbers differ slightly (for example Part 3 selects other settings: mean test R² 0.807 instead of 0.804). `part2/requirements.txt` and `part3/requirements.txt` list the same pins for a pip venv.

**Data (not included):** download [NinaPro DB1](https://ninapro.hevs.ch/instructions/DB1.html) to `Data/DB1/s<k>/S<k>_A1_E1.mat` (subjects 1–27) and subject 1, exercise 1, acquisition 1 of [NinaPro DB8](https://ninapro.hevs.ch/instructions/DB8.html) to `Data/DB8/S1_E1_A1.mat`, relative to the repository root.

## Part 1 · DB1 single-subject classification

```bash
mamba activate nx421-mp2
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=nx421-mp2 Part_1.ipynb
```

The notebook saves its report figures in `figures/` and writes `results_part1.json`. It sets `OMP_NUM_THREADS=1` and parallelises over CV folds; on a 14-core laptop it takes about 10 minutes.

## Part 2 · DB1 generalisation across subjects

Part 2 runs independently of Part 1. It reads DB1 from `Data/DB1` (or from `DB1_DIR` if set).

```bash
mamba activate nx421-mp2-py310
P2_JOBS=8 python -B -X utf8 part2/run.py      # P2_JOBS = parallel workers (default 2)
```

`run.py` executes the cells of `part2/Part2.ipynb` and saves the outputs in the notebook; you can also run the notebook directly with `part2/` as working directory. The code validates the recordings, computes the Part 1 features for all 27 subjects, runs the experiments (`experiments.py`), and checks every result again (`checks.py`, `verify_outputs.py`); any failed assertion invalidates the run. The test subject never takes part in any choice: the number of boosting rounds is selected on the other 26 subjects only. Run time is about 3 minutes with 18 workers, a few hours with 2.

- `part2/results/` holds every window, prediction, metric and check as CSV/JSON; `part2/cache/` holds features and model checkpoints, reused on a rerun when the inputs and code are unchanged; `part2/figures/` holds the figures. All three are regenerated and not tracked.
- The report figure is `figures/Part2_Generalization.pdf` (a copy of `part2/figures/Part2_Generalization.pdf`).

## Part 3 · DB8 joint angle regression

Part 3 runs independently of Parts 1 and 2 (about 2 minutes). The decoder checks the expected file size and recording structure of the MAT file.

```bash
mamba activate nx421-mp2-py310
python -B -X utf8 part3/run.py
```

`run.py` executes all eight code cells of `part3/Part3.ipynb` in order, without plot windows, and saves the outputs in the notebook. You can also open the notebook in Jupyter or VS Code, select the `nx421-mp2-py310` kernel, set the working directory to `part3/` and run all cells. The notebook checks the recording and establishes the split, selects timing and features, tunes the regressors and smoother, freezes the settings, refits on repetitions 1–8, evaluates repetitions 9–10, and generates figures.

- `part3/results/` contains the selected settings and checksum (`frozen.json`, `frozen.sha256`), test predictions (`test_predictions.csv`), scores (`evaluation.json`, `metrics.csv`) and diagnostics (`checks.json` and CSV tables). Mean test R² is 0.804 and mean RMSE 13.53 calibrated glove units (reproduced on Windows and macOS).
- `part3/figures/` contains PNG and PDF versions of the recording, validation, feature correlations, tracking and stability plots.
- `run.py` saves the outputs in `part3/Part3.ipynb`. Reruns replace the generated files in these locations.

### Reproduce the two compact report figures

`part3/report_figures.py` reads the DB8 MAT file and the saved `trials.csv`, `pairs_selected.csv`, `correlations_selected.csv` and `test_predictions.csv`, and performs no model fitting. Run it after Part 3, in the main environment (it needs Arial installed):

```bash
mamba activate nx421-mp2
python -B -X utf8 part3/report_figures.py      # options: --results <dir>, --data <path>
```

It writes `Part3_2P_Recording.pdf` and `Part3_2P_Tracking.pdf` to the ignored `part3/figures/` directory. LaTeX reads the approved copies in the top-level `figures/` directory; regenerated copies render identically to them (PDF bytes can differ across systems).

## Course hand-in

The official report is written on Overleaf. Build the Moodle folder with

```bash
python make_submission.py --report <final P_report.pdf> --video <presentation.mp4>
```

It writes `submission/P_miniproject_2/` and `submission/P_miniproject_2.zip` (not tracked): `P_report.pdf`, `P_presentation.mp4` and `P_code/` with one numbered folder per part (`01_part1_classification/`, `02_part2_generalisation/`, `03_part3_regression/`), each with its notebook saved with outputs, its modules and a `requirements.txt`. No data and no loose images are included, as the brief asks. Run the three notebooks before packaging, since the script refuses notebooks without outputs.

## Report source in this repository

`report/` holds an earlier LaTeX version of the report; the submitted report is the Overleaf one. With XeLaTeX and Arial installed:

```bash
cd report
xelatex -halt-on-error P_report.tex
xelatex -halt-on-error P_report.tex
```
