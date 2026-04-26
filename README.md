# Diabetes Prediction Research Paper

A reproducible comparative study of nine ML classifiers + SMOTE +
hyperparameter tuning + a stacking-ensemble configuration search,
evaluated on **two** public datasets:

- **PIMA** -- Pima Indians Diabetes (768 rows, 8 numeric features).
- **EARLY** -- UCI Early-Stage Diabetes Risk Prediction (520 rows,
  16 mostly-categorical features).

## 1. Setup

```powershell
# In the project root
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

Or manually:
```powershell
python -m pip install numpy pandas scikit-learn matplotlib seaborn `
                     imbalanced-learn xgboost lightgbm catboost
```

## 2. Run the experiment

```powershell
python main.py
```

This:
- Downloads both datasets to `data/`
- Trains 9 models per dataset (baseline + SMOTE-tuned)
- Runs an 18-config stacking search (top-k base learners x meta x passthrough)
- Writes per-dataset results:
  - `results/<pima|early>/metrics_baseline.csv`
  - `results/<pima|early>/metrics_smote_tuned.csv`
  - `results/<pima|early>/stacking_search.csv`
  - `results/<pima|early>/best_params.json`
  - `figures/<pima|early>/*.png`
- Writes a combined `results/summary_all.csv`

Runtime: ~3-7 minutes on a laptop CPU.

## 3. Build the paper

The IEEE-format LaTeX source is in `paper/paper.tex`. It already
references `../figures/pima/...` and `../figures/early/...`.

**Easiest path: Overleaf**
1. Create a new project on https://www.overleaf.com (template:
   *IEEE Conference*).
2. Upload the entire `paper/` folder, plus the `figures/` folder
   (preserving the `figures/pima/` and `figures/early/` subfolders).
3. Click *Recompile*.

## 4. 15-day plan
See `/memories/session/plan.md`.

## 5. Where to submit (low-barrier, fast review)
- IJRASET: https://www.ijraset.com  (decision in ~1 week)
- IRJET:   https://www.irjet.net    (decision in ~3-5 days)
- IJSER:   https://www.ijser.org

## 6. Plagiarism / paraphrasing checklist
- Run the manuscript through Turnitin or Quillbot's plagiarism check.
- Paraphrase any sentence with > 8 consecutive matched words.
- Cite all numerical claims taken from prior work.
