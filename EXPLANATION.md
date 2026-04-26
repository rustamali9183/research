# Project Explanation in Plain English

This document explains, in simple language, **everything** that has been
done in this project. Use it as a personal reference / cheatsheet
before your viva or supervisor meetings.

---

## 1. What is this project about?

You are writing a research paper that predicts whether a person is
**diabetic or not** using **machine learning**. You did this on
**two public datasets** so the paper has stronger evidence.

Think of it as: "Given a person's age, BMI, glucose level, blood
pressure, etc., can a computer predict if they have diabetes?"

---

## 2. The two datasets we used

### Dataset 1 — Pima Indians Diabetes (PID)
- **What it is:** Medical data of 768 women from the Pima Indian
  community, ages 21+.
- **Inputs (features):** 8 numeric values: pregnancies, glucose,
  blood pressure, skin thickness, insulin, BMI, diabetes pedigree
  function, age.
- **Output (label):** 1 = diabetic, 0 = not diabetic.
- **Difficulty:** Hard. Only 768 people (small), data is noisy, and
  many entries have impossible zero values (e.g., blood pressure = 0)
  that we had to clean.

### Dataset 2 — UCI Early-Stage Diabetes Risk (ESDR)
- **What it is:** A questionnaire-based dataset of 520 patients from
  Sylhet Diabetes Hospital, Bangladesh.
- **Inputs:** 16 features — mostly Yes/No symptoms (excessive
  urination, excessive thirst, sudden weight loss, weakness, etc.)
  plus age and gender.
- **Output:** Positive / Negative for diabetes.
- **Difficulty:** Easier. Symptoms are very clearly linked to
  diabetes, so even simple models score very high.

**Why two datasets?** A single dataset is weak evidence. With two,
you can show how your method behaves on hard data vs. easy data.

---

## 3. What we did to the data (preprocessing)

1. **Replaced impossible zeros** in PID (a glucose of 0 makes no
   sense) with the column's median value.
2. **Encoded categorical features** in ESDR (Yes/No → 1/0,
   Male/Female → 1/0).
3. **Standardised** every numeric feature so they have mean 0 and
   variance 1. This makes models like Logistic Regression and SVM
   work better.
4. **Split data** into 80% training / 20% testing. The test set is
   never seen during training.

---

## 4. The 9 machine learning models we compared

Think of these as 9 different "brains" we trained on the same data
to see which is smartest:

| Model | Plain-English description |
|---|---|
| **Logistic Regression** | Draws a straight line between diabetic and non-diabetic. Simple. |
| **KNN (K-Nearest Neighbors)** | Looks at the 5 most similar patients to decide. |
| **Decision Tree** | A flowchart of yes/no questions: "Is glucose > 140?" |
| **Random Forest** | A "voting committee" of many decision trees. |
| **Gradient Boosting** | Trees built one after another, each fixing the previous one's mistakes. |
| **SVM (Support Vector Machine)** | Finds the best curved boundary between classes. |
| **XGBoost** | A famous, very fast version of gradient boosting. |
| **LightGBM** | Microsoft's fast gradient boosting. |
| **CatBoost** | Yandex's fast gradient boosting. |

XGBoost, LightGBM, CatBoost are the ones you read about winning
Kaggle competitions.

---

## 5. The three "tricks" we added

### Trick A — SMOTE (oversampling)
**Problem:** PID has 500 non-diabetic and only 268 diabetic patients.
The model sees more "no" examples and gets lazy — it predicts "no"
too often and misses diabetic patients.

**Fix (SMOTE):** Synthetically generate new diabetic-like patients
by mixing existing diabetic patients. Now both classes are equal,
and the model takes the diabetic class seriously.

**Result:** On PID, recall (the % of real diabetic patients we
catch) improved by an average of **20 percentage points** — huge.

### Trick B — Hyperparameter tuning (GridSearchCV)
Every model has knobs (e.g., "how many trees?", "what depth?"). Most
papers use default settings. We tested many combinations using 5-fold
cross-validation and picked the best.

**Result:** F1 scores improved by 1–14 percentage points on PID.

### Trick C — Stacking ensemble (with config search)
**Idea:** Combine several models' predictions and let a "manager
model" learn how to combine them.

We searched 18 different stacking designs:
- **Top-K base models** ∈ {2, 3, 5} (use top 2, 3, or 5 best models)
- **Manager model** ∈ {Logistic Regression, Random Forest, XGBoost}
- **Passthrough** ∈ {True, False} (does the manager also see the
  original features?)

The best design (by cross-validated F1) is selected automatically.

---

## 6. Headline results

### On Pima Indians Diabetes (hard dataset)
| Model | F1 score |
|---|---|
| **Gradient Boosting** (best individual) | **0.695** |
| XGBoost | 0.661 |
| Stacking (best of 18 configs) | 0.535 (does NOT win!) |

**Surprising finding:** Stacking did NOT beat the best single model.
This is a **good thing** for the paper — it's an honest negative
result that says "ensemble complexity is not always worth it on
small noisy datasets."

### On UCI Early-Stage Diabetes (easy dataset)
| Model | F1 score |
|---|---|
| Random Forest / GB / SVM | 0.992 |
| **Stacking** | **1.000 (perfect!)** |

On easy data, stacking wins.

### Conclusion of the paper
**Stacking is not always useful — it depends on the dataset.**
This is your paper's main contribution: a clear, dataset-dependent
verdict, instead of the usual "stacking always wins" claim.

---

## 7. The ablation study (Table 5 and Table 6 in the paper)

We ran a small experiment that asks: "Which of our three tricks
actually matters?"

For each model, we trained 4 versions:
- **NONE:** no SMOTE, no tuning (the baseline)
- **SMOTE:** SMOTE only
- **TUNE:** tuning only
- **BOTH:** SMOTE + tuning (our proposed pipeline)

**On PID:** BOTH wins or ties for **7 out of 9** models. So both
tricks are pulling their weight.

**On ESDR:** The dataset is already saturated (most models hit
~99% F1 from the start). SMOTE and tuning sometimes slightly hurt
because there's nothing left to improve — the signal is already
"obvious" to all models.

---

## 8. Files in your project — what each one does

```
my_research/
├── main.py                  # The single script that runs EVERYTHING
├── pyproject.toml           # Lists Python packages we need
├── README.md                # How to install and run
├── EXPLANATION.md           # ← This file (your study guide)
├── data/                    # CSVs are auto-downloaded here
│   ├── pima.csv
│   └── early_stage.csv
├── results/                 # All numbers go here
│   ├── pima/
│   │   ├── metrics_baseline.csv         # default settings results
│   │   ├── metrics_smote_tuned.csv      # our pipeline results
│   │   ├── stacking_search.csv          # all 18 stacking configs
│   │   ├── ablation.csv                 # 4-condition ablation
│   │   ├── ablation_f1_pivot.csv        # ablation summary table
│   │   └── best_params.json             # best hyperparameters
│   ├── early/                           # same files for ESDR
│   └── summary_all.csv                  # cross-dataset summary
├── figures/                 # All plots used in the paper
│   ├── pima/
│   └── early/
├── notebooks/
│   ├── notebook.ipynb       # Local exploratory notebook
│   └── colab.ipynb          # ← Run on Google Colab in 1 click
└── paper/
    ├── paper.tex            # The IEEE-format LaTeX paper
    ├── references.bib       # Citations
    ├── cover_letter.tex     # LaTeX cover letter
    └── cover_letter.txt     # Plain-text cover letter
```

---

## 9. How to run everything

### On your laptop
```powershell
.\.venv\Scripts\Activate.ps1
python main.py
```
Takes ~5–8 minutes on CPU. All artifacts appear in `results/` and
`figures/`.

### On Google Colab (no install needed)
1. Open `notebooks/colab.ipynb` in Colab.
2. Run cell 1 (installs packages).
3. Run cell 2 → upload `main.py` from your computer when prompted.
4. Run cell 3 (runs the experiment).
5. Run cell 4 → downloads `results.zip` and `figures.zip` to your
   computer.

### To compile the paper PDF
1. Go to https://www.overleaf.com → New Project → IEEE Conference.
2. Upload `paper/paper.tex`, `paper/references.bib`, and the entire
   `figures/` folder (keep the `pima/` and `early/` subfolders).
3. Click *Recompile*. Done.

---

## 10. The 5 metrics we report (and what each means)

For a diabetes test, suppose 100 people: 35 truly have diabetes,
65 don't.

- **Accuracy** = total correct / 100. **Misleading on imbalanced
  data** — a model that always says "no" gets 65% accuracy.
- **Precision** = of those we predicted diabetic, what % truly are?
  High precision = few false alarms.
- **Recall** = of all real diabetics, what % did we catch?
  High recall = few missed cases. **In medicine this matters most**:
  missing a real diabetic is worse than a false alarm.
- **F1** = harmonic mean of precision and recall (single number that
  balances both).
- **ROC-AUC** = how well the model ranks diabetics above
  non-diabetics. 1.0 = perfect; 0.5 = random guessing.

We report all five. Most prior papers only report accuracy, which
is why our paper is more credible.

---

## 11. Common viva questions and short answers

> **Q: Why didn't you use deep learning?**
> A: PID has only 768 rows. Deep learning needs thousands or millions.
> Tree-based models like Gradient Boosting are the right choice.

> **Q: Why SMOTE inside the cross-validation fold and not before?**
> A: To avoid data leakage. If we apply SMOTE first, the synthetic
> training samples can be similar to test samples, inflating scores.

> **Q: Why is your stacking worse on PID?**
> A: Small dataset (614 training samples) + a learning-to-combine
> meta-learner = over-fitting. The cross-validation chose a config
> that didn't generalise to the test set. This is documented honestly
> as a negative result.

> **Q: Why two datasets and not one?**
> A: Single-dataset claims are weak. Two datasets let us show that
> our pipeline's value is *signal-dependent* — that's our novel
> contribution.

> **Q: How long to retrain?**
> A: ~5–8 minutes on a laptop CPU. No GPU needed.

> **Q: Why F1 over accuracy?**
> A: PID is imbalanced (65/35). Accuracy can be high while recall
> on the minority diabetic class is poor, which is clinically
> dangerous.

---

## 12. Summary in 3 sentences

We built a single Python script that compares 9 machine learning
models for diabetes prediction on two public datasets, with SMOTE,
hyperparameter tuning, and a stacking ensemble. On the small/noisy
Pima Indians dataset, well-tuned Gradient Boosting wins (F1 = 0.695)
and stacking does NOT help; on the easier UCI Early-Stage Diabetes
dataset, our stacking ensemble achieves a perfect F1 of 1.000. The
contribution of the paper is the dataset-dependent verdict: "stacking
helps when the underlying signal is strong, and may hurt when it is
weak" — a finding the existing diabetes-prediction literature does
not emphasise.
