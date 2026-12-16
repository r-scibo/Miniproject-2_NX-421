"""Build the Moodle hand-in folder P_miniproject_2/ (and its zip) from this repository.

    python make_submission.py [--report P_report.pdf] [--video P_presentation.mp4]

Layout (course guidelines): P_report.pdf, P_presentation.mp4 and P_code/ with one numbered
folder per part, each centred on one notebook saved with its outputs. No data, no loose images.
"""
import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "submission"
PKG = OUT / "P_miniproject_2"
CODE = PKG / "P_code"

PY312 = """# Python 3.12
numpy==2.3.5
scipy==1.15.3
pandas==3.0.6
matplotlib==3.11.2
seaborn==0.13.2
scikit-learn==1.9.1
joblib==1.6.0
jupyter
"""

PARTS = [
    # (source notebook, target folder, target notebook, extra files)
    ("Part_1.ipynb", "01_part1_classification", "01_part1_classification.ipynb", []),
    ("part2/Part2.ipynb", "02_part2_generalisation", "02_part2_generalisation.ipynb",
     ["recordings.py", "profiles.py", "experiments.py", "endpoint.py", "evaluation.py",
      "checks.py", "verify_outputs.py", "figures.py", "run.py", "requirements.txt"]),
    ("part3/Part3.ipynb", "03_part3_regression", "03_part3_regression.ipynb",
     ["decoder.py", "figures.py", "report_figures.py", "run.py", "requirements.txt"]),
]

README = """# NX-421 Mini-project 2: EMG decoding with gradient boosting (group P, variant 3)

Code for the group report. Each part has its own folder, centred on one notebook saved with its outputs.

| Folder | Notebook | Content |
|---|---|---|
| `01_part1_classification/` | `01_part1_classification.ipynb` | Part 1, NinaPro DB1 subject 2: quality checks, preprocessing, 200 ms window features, gradient boosting with grid search, test evaluation, mutual-information selection and PCA |
| `02_part2_generalisation/` | `02_part2_generalisation.ipynb` | Part 2, DB1 27 subjects: features across subjects, personal vs pooled training on subject 2, leave-one-subject-out CV, number of training subjects (subject 27) |
| `03_part3_regression/` | `03_part3_regression.ipynb` | Part 3, DB8 subject 1: split by repetition, sliding windows, features and their correlation, one gradient boosting regressor per joint angle (sensors 3, 6, 8, 11, 14) |

Parts 2 and 3 keep their computations in Python modules next to the notebook (`run.py` executes the notebook from the command line and saves its outputs in it).

## Setup

1. Place the datasets (not included) next to the part folders:
   ```text
   P_code/Data/DB1/s1/S1_A1_E1.mat ... P_code/Data/DB1/s27/S27_A1_E1.mat
   P_code/Data/DB8/S1_E1_A1.mat
   ```
2. Part 1: Python 3.12, `pip install -r 01_part1_classification/requirements.txt`.
3. Parts 2 and 3: Python 3.10 with the pinned versions that produced the reported results, `pip install -r 02_part2_generalisation/requirements.txt` (the Part 3 file is identical).

## Run

Each part is independent. Run each notebook from its own folder (all cells), or from the command line:

1. `01_part1_classification.ipynb` (about 10 min on 14 cores). Figures go to `01_part1_classification/figures/`.
2. `cd 02_part2_generalisation && P2_JOBS=8 python -B -X utf8 run.py` (`P2_JOBS` = parallel workers; about 3 min with 18). Results go to `results/`, model checkpoints to `cache/` and figures to `figures/` in that folder. Every result is checked again at the end; a failed assertion invalidates the run.
3. `cd 03_part3_regression && python -B -X utf8 run.py` (about 2 min). Results go to `results/` and figures to `figures/`. `report_figures.py` redraws the two report figures from the saved results (needs Arial).
"""


def copy_notebook(src, dst, folder):
    nb = json.loads((ROOT / src).read_text())
    n_out = sum(len(c.get("outputs", [])) for c in nb["cells"] if c["cell_type"] == "code")
    assert n_out > 0, f"{src} has no outputs: run it before packaging"
    if folder.startswith("01_"):
        # Part 1 reads the data relative to its working directory: point it at P_code/Data.
        cell = nb["cells"][1]
        src_text = "".join(cell["source"])
        assert src_text.count('DATA = "Data/DB1"') == 1
        cell["source"] = src_text.replace('DATA = "Data/DB1"', 'DATA = "../Data/DB1"').splitlines(keepends=True)
    # standard kernel name, so that the notebook opens with any Python 3 installation
    nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    dst.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, help="final report PDF (copied as P_report.pdf)")
    ap.add_argument("--video", type=Path, help="presentation video (copied as P_presentation.<ext>)")
    args = ap.parse_args()

    if PKG.exists():
        shutil.rmtree(PKG)
    CODE.mkdir(parents=True)
    (CODE / "README.md").write_text(README)
    for src, folder, name, extras in PARTS:
        d = CODE / folder
        d.mkdir()
        copy_notebook(src, d / name, folder)
        for f in extras:
            shutil.copy2(ROOT / Path(src).parent / f, d / f)
        if folder.startswith("01_"):
            (d / "requirements.txt").write_text(PY312)
    if args.report:
        shutil.copy2(args.report, PKG / "P_report.pdf")
    if args.video:
        shutil.copy2(args.video, PKG / ("P_presentation" + args.video.suffix))

    zip_path = shutil.make_archive(str(OUT / "P_miniproject_2"), "zip", OUT, "P_miniproject_2")
    missing = [n for n in ("P_report.pdf", "P_presentation") if not any(PKG.glob(n + "*"))]
    print(f"Built {PKG.relative_to(ROOT)} and {Path(zip_path).relative_to(ROOT)}")
    if missing:
        print("Still missing:", ", ".join(missing), "(pass --report / --video)")


if __name__ == "__main__":
    main()
