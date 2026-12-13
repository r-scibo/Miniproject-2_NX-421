# NX-421 Mini-project 2: EMG decoding with gradient boosting (variant 3)

Analysis of sEMG data from the forearm: classifying finger movements (NinaPro DB1) and predicting finger joint angles (NinaPro DB8).

| Notebook | Content |
|---|---|
| `Part_1.ipynb` | NinaPro DB1, subject 2: quality control, preprocessing, 200 ms window features, `HistGradientBoostingClassifier` with `GridSearchCV`, evaluation, feature selection (mutual information) and PCA |
| `Part_2.ipynb` | DB1, 27 subjects: cross-subject feature comparison, training on 26 subjects, leave-one-subject-out CV, effect of the number of training subjects |
| `Part_3.ipynb` | NinaPro DB8, subject 1 (`S1_E1_A1.mat`): EMG/glove preprocessing, time-series split by repetition, sliding windows, features and their correlation, `MultiOutputRegressor(HistGradientBoostingRegressor)` for joint angles 3, 6, 8, 11, 14 |

The notebooks are run in order. Part 2 reads `results_part1.json`, which Part 1 writes. Each notebook saves its report figures in `figures/`. The report source is `report/P_report.tex`; compile it with XeLaTeX (`xelatex P_report.tex` in `report/`) to get `P_report.pdf`, which is not tracked by git.

**Data (not included):** download NinaPro DB1 and DB8 and place them, relative to the repository root, at `Data/DB1/s<k>/S<k>_A1_E1.mat` for k = 1..27, and `Data/DB8/S1_E1_A1.mat`.

**Environment:** Python 3.12 with numpy, scipy, pandas, matplotlib, seaborn, scikit-learn and joblib; exact versions in `environment.yml`.

```bash
mamba env create -f environment.yml      # or: conda env create -f environment.yml
mamba activate nx421-mp2
python -m ipykernel install --user --name nx421-mp2
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=nx421-mp2 Part_1.ipynb   # then Part_2, Part_3
```

`OMP_NUM_THREADS=1` is set at the top of each notebook: gradient boosting on small datasets is much faster single-threaded, and the notebooks parallelise over CV folds instead.

**Run times** (14-core laptop): Part 1 ≈ 10 min, Part 2 ≈ 45 min, Part 3 ≈ 5 min.
