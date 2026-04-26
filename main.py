"""
Comparative Study of ML Algorithms with SMOTE + Hyperparameter Tuning
+ Stacking Ensemble for Early Diabetes Prediction.

Datasets:
  - PIMA: Pima Indians Diabetes (768 rows, 8 numeric features)
  - EARLY: UCI Early-Stage Diabetes Risk Prediction (520 rows, 16 features)

Run:  python main.py
Per-dataset outputs:
  results/<dataset>/metrics_baseline.csv
  results/<dataset>/metrics_smote_tuned.csv
  results/<dataset>/best_params.json
  results/<dataset>/stacking_search.csv
  figures/<dataset>/*.png
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib
matplotlib.use("Agg")  # non-interactive backend, safe with multiprocessing
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------
ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5


# -----------------------------------------------------------------------------
# Dataset loaders
# -----------------------------------------------------------------------------
PIMA_URL = (
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
    "pima-indians-diabetes.data.csv"
)
PIMA_COLUMNS = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome",
]
PIMA_ZERO_AS_NAN = ["Glucose", "BloodPressure", "SkinThickness",
                    "Insulin", "BMI"]

EARLY_URLS = [
    # Primary: UCI archive
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00529/"
    "diabetes_data_upload.csv",
    # Fallback mirror
    "https://raw.githubusercontent.com/Apaulgithub/oibsip_taskno3/"
    "main/diabetes_data_upload.csv",
]



def load_pima() -> tuple[pd.DataFrame, pd.Series, str]:
    path = DATA_DIR / "pima.csv"
    DATA_DIR.mkdir(exist_ok=True)
    if not path.exists():
        print(f"[pima] downloading -> {path}")
        urlretrieve(PIMA_URL, path)
    df = pd.read_csv(path, header=None, names=PIMA_COLUMNS)
    for col in PIMA_ZERO_AS_NAN:
        df[col] = df[col].replace(0, np.nan)
        df[col] = df[col].fillna(df[col].median())
    X = df.drop(columns=["Outcome"])
    y = df["Outcome"].astype(int)
    return X, y, "Outcome"


def load_early_stage() -> tuple[pd.DataFrame, pd.Series, str]:
    path = DATA_DIR / "early_stage.csv"
    DATA_DIR.mkdir(exist_ok=True)
    if not path.exists():
        last_err = None
        for url in EARLY_URLS:
            try:
                print(f"[early] trying {url}")
                urlretrieve(url, path)
                break
            except Exception as e:
                last_err = e
                continue
        else:
            raise RuntimeError(f"Failed to download early-stage dataset: {last_err}")

    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    # Encode binary Yes/No columns
    yn_map = {"Yes": 1, "No": 0}
    for col in df.columns:
        if df[col].dtype == object and set(df[col].dropna().unique()) <= {"Yes", "No"}:
            df[col] = df[col].map(yn_map)
    # Encode Gender and class
    if "Gender" in df.columns:
        df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})
    target_col = "class" if "class" in df.columns else "Class"
    df[target_col] = df[target_col].map({"Positive": 1, "Negative": 0})
    X = df.drop(columns=[target_col])
    y = df[target_col].astype(int)
    return X, y, target_col


DATASETS = {
    "pima": ("Pima Indians Diabetes", load_pima),
    "early": ("UCI Early-Stage Diabetes Risk", load_early_stage),
}


# -----------------------------------------------------------------------------
# Models + grids
# -----------------------------------------------------------------------------
def get_models():
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    from catboost import CatBoostClassifier
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, random_state=SEED),
            {"clf__C": [0.1, 1.0, 10.0]},
        ),
        "KNN": (
            KNeighborsClassifier(),
            {"clf__n_neighbors": [3, 5, 7, 9, 11]},
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=SEED),
            {"clf__max_depth": [3, 5, 7, 10, None]},
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=SEED, n_jobs=-1),
            {"clf__n_estimators": [100, 200],
             "clf__max_depth": [5, 10, None]},
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=SEED),
            {"clf__n_estimators": [100, 200],
             "clf__learning_rate": [0.05, 0.1]},
        ),
        "SVM (RBF)": (
            SVC(probability=True, random_state=SEED),
            {"clf__C": [0.5, 1.0, 5.0],
             "clf__gamma": ["scale", "auto"]},
        ),
        "XGBoost": (
            XGBClassifier(random_state=SEED, eval_metric="logloss",
                          n_jobs=-1, verbosity=0),
            {"clf__n_estimators": [100, 200],
             "clf__max_depth": [3, 5, 7],
             "clf__learning_rate": [0.05, 0.1]},
        ),
        "LightGBM": (
            LGBMClassifier(random_state=SEED, n_jobs=-1, verbosity=-1),
            {"clf__n_estimators": [100, 200],
             "clf__num_leaves": [15, 31],
             "clf__learning_rate": [0.05, 0.1]},
        ),
        "CatBoost": (
            CatBoostClassifier(random_state=SEED, verbose=0),
            {"clf__iterations": [200, 400],
             "clf__depth": [4, 6]},
        ),
    }


def meta_learners():
    from xgboost import XGBClassifier
    return {
        "LR": LogisticRegression(max_iter=1000, random_state=SEED),
        "RF": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
        "XGB": XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1,
                             eval_metric="logloss", random_state=SEED,
                             n_jobs=-1, verbosity=0),
    }


# -----------------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------------
def evaluate(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
    else:
        y_score = model.decision_function(X_test)
    return {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_score),
    }


def run_baseline(X_train, X_test, y_train, y_test) -> pd.DataFrame:
    rows = []
    for name, (clf, _) in get_models().items():
        pipe = ImbPipeline([("scaler", StandardScaler()), ("clf", clf)])
        pipe.fit(X_train, y_train)
        m = evaluate(pipe, X_test, y_test)
        m["Model"] = name
        rows.append(m)
        print(f"  [base] {name:22s} acc={m['Accuracy']:.4f}  f1={m['F1']:.4f}")
    return pd.DataFrame(rows).set_index("Model")


def run_smote_tuned(X_train, X_test, y_train, y_test):
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    rows, best_params, fitted = [], {}, {}
    for name, (clf, grid) in get_models().items():
        pipe = ImbPipeline([
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=SEED)),
            ("clf", clf),
        ])
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1",
                          n_jobs=-1, refit=True)
        gs.fit(X_train, y_train)
        m = evaluate(gs.best_estimator_, X_test, y_test)
        m["Model"] = name
        rows.append(m)
        best_params[name] = gs.best_params_
        fitted[name] = gs.best_estimator_
        print(f"  [tune] {name:22s} acc={m['Accuracy']:.4f}  "
              f"f1={m['F1']:.4f}  auc={m['ROC-AUC']:.4f}")
    return pd.DataFrame(rows).set_index("Model"), best_params, fitted


def run_ablation(X_train, X_test, y_train, y_test) -> pd.DataFrame:
    """Per-model ablation: 4 conditions
       NONE  : no SMOTE, default params
       SMOTE : SMOTE only, default params
       TUNE  : no SMOTE, GridSearchCV tuning
       BOTH  : SMOTE + GridSearchCV tuning
    """
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    rows = []
    for name, (clf, grid) in get_models().items():
        # NONE
        pipe = ImbPipeline([("scaler", StandardScaler()), ("clf", clf)])
        pipe.fit(X_train, y_train)
        m = evaluate(pipe, X_test, y_test)
        rows.append({"Model": name, "Condition": "NONE", **m})
        # SMOTE
        pipe = ImbPipeline([("scaler", StandardScaler()),
                            ("smote", SMOTE(random_state=SEED)),
                            ("clf", clf)])
        pipe.fit(X_train, y_train)
        m = evaluate(pipe, X_test, y_test)
        rows.append({"Model": name, "Condition": "SMOTE", **m})
        # TUNE
        pipe = ImbPipeline([("scaler", StandardScaler()), ("clf", clf)])
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1",
                          n_jobs=-1, refit=True)
        gs.fit(X_train, y_train)
        m = evaluate(gs.best_estimator_, X_test, y_test)
        rows.append({"Model": name, "Condition": "TUNE", **m})
        # BOTH
        pipe = ImbPipeline([("scaler", StandardScaler()),
                            ("smote", SMOTE(random_state=SEED)),
                            ("clf", clf)])
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1",
                          n_jobs=-1, refit=True)
        gs.fit(X_train, y_train)
        m = evaluate(gs.best_estimator_, X_test, y_test)
        rows.append({"Model": name, "Condition": "BOTH", **m})
        print(f"  [ablation] {name} done")
    df = pd.DataFrame(rows)
    return df


def stacking_search(X_train, X_test, y_train, y_test, smote_results, fitted):
    """Try (top_k base learners) x (meta-learner) x (passthrough) and pick
    the configuration with the best CV F1 on the training set.
    Returns a DataFrame of all configs + the best fitted model + best metrics."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    ranked = smote_results["F1"].sort_values(ascending=False).index.tolist()

    rows, best_score, best_model, best_cfg = [], -1.0, None, None
    for top_k in [2, 3, 5]:
        bases = ranked[:top_k]
        estimators = [(b.replace(" ", "_").replace("(", "").replace(")", ""),
                       fitted[b]) for b in bases]
        for meta_name, meta in meta_learners().items():
            for passthrough in [False, True]:
                stack = StackingClassifier(
                    estimators=estimators,
                    final_estimator=meta,
                    cv=cv,
                    passthrough=passthrough,
                    n_jobs=-1,
                )
                cv_f1 = cross_val_score(stack, X_train, y_train, cv=cv,
                                        scoring="f1", n_jobs=-1).mean()
                stack.fit(X_train, y_train)
                m = evaluate(stack, X_test, y_test)
                row = {
                    "TopK": top_k, "Meta": meta_name, "Passthrough": passthrough,
                    "CV_F1": cv_f1, **m,
                    "Bases": ",".join(bases),
                }
                rows.append(row)
                tag = f"top{top_k}|{meta_name}|pass={passthrough}"
                print(f"  [stack] {tag:30s} cv_f1={cv_f1:.4f}  "
                      f"test_f1={m['F1']:.4f}  test_auc={m['ROC-AUC']:.4f}")
                if cv_f1 > best_score:
                    best_score = cv_f1
                    best_model = stack
                    best_cfg = row.copy()

    df = pd.DataFrame(rows)
    print(f"  [stack] best by CV F1: top{best_cfg['TopK']} | "
          f"{best_cfg['Meta']} | pass={best_cfg['Passthrough']}  "
          f"-> test F1={best_cfg['F1']:.4f}, AUC={best_cfg['ROC-AUC']:.4f}")
    best_metrics = {k: best_cfg[k] for k in
                    ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]}
    best_metrics["Model"] = "Stacking (ours)"
    return df, best_model, best_metrics, best_cfg


# -----------------------------------------------------------------------------
# Figures
# -----------------------------------------------------------------------------
def plot_class_balance(y, fig_dir, title_suffix):
    plt.figure(figsize=(4, 3))
    sns.countplot(x=y)
    plt.xlabel("Class")
    plt.title(f"Class distribution ({title_suffix})")
    plt.tight_layout()
    plt.savefig(fig_dir / "class_distribution.png", dpi=200)
    plt.close()


def plot_correlation(df, fig_dir):
    plt.figure(figsize=(8, 7))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm",
                annot_kws={"size": 6})
    plt.title("Feature correlation matrix")
    plt.tight_layout()
    plt.savefig(fig_dir / "correlation_heatmap.png", dpi=200)
    plt.close()


def plot_metric_bars(df_results, fig_dir, fname, title):
    metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    ax = df_results[metrics].plot(kind="bar", figsize=(10, 5))
    ax.set_title(title); ax.set_ylabel("Score"); ax.set_ylim(0.4, 1.02)
    plt.xticks(rotation=30, ha="right")
    plt.legend(loc="lower right", ncol=5)
    plt.tight_layout()
    plt.savefig(fig_dir / fname, dpi=200)
    plt.close()


def plot_roc(fitted_models, X_test, y_test, fig_dir, fname):
    plt.figure(figsize=(6, 5))
    for name, model in fitted_models.items():
        if hasattr(model, "predict_proba"):
            y_score = model.predict_proba(X_test)[:, 1]
        else:
            y_score = model.decision_function(X_test)
        fpr, tpr, _ = roc_curve(y_test, y_score)
        auc = roc_auc_score(y_test, y_score)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC curves (SMOTE + tuned)")
    plt.legend(fontsize=7, loc="lower right")
    plt.tight_layout()
    plt.savefig(fig_dir / fname, dpi=200)
    plt.close()


def plot_confusion(model, X_test, y_test, fig_dir, fname, title):
    cm = confusion_matrix(y_test, model.predict(X_test))
    plt.figure(figsize=(4, 3.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No", "Yes"], yticklabels=["No", "Yes"])
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(title)
    plt.tight_layout()
    plt.savefig(fig_dir / fname, dpi=200)
    plt.close()


# -----------------------------------------------------------------------------
# Per-dataset experiment
# -----------------------------------------------------------------------------
def run_dataset(key: str, pretty_name: str, loader):
    print(f"\n{'=' * 70}\n  Dataset: {pretty_name} [{key}]\n{'=' * 70}")
    res_dir = RESULTS_DIR / key
    fig_dir = FIGURES_DIR / key
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    X, y, target = loader()
    print(f"Shape: X={X.shape}  y={y.shape}  pos_rate={y.mean():.3f}")
    print(f"Class counts: {y.value_counts().to_dict()}")

    plot_class_balance(y, fig_dir, pretty_name)
    plot_correlation(pd.concat([X, y.rename(target)], axis=1), fig_dir)

    Xv = X.values
    yv = y.values
    X_train, X_test, y_train, y_test = train_test_split(
        Xv, yv, test_size=TEST_SIZE, stratify=yv, random_state=SEED
    )

    print("\n-- Baseline (no SMOTE, default params) --")
    baseline = run_baseline(X_train, X_test, y_train, y_test)
    baseline.to_csv(res_dir / "metrics_baseline.csv")
    plot_metric_bars(baseline, fig_dir, "metrics_baseline.png",
                     f"{pretty_name}: baseline")

    print("\n-- SMOTE + GridSearchCV tuning --")
    smote_results, best_params, fitted = run_smote_tuned(
        X_train, X_test, y_train, y_test
    )

    print("\n-- Stacking config search --")
    stack_df, stack_model, stack_metrics, stack_cfg = stacking_search(
        X_train, X_test, y_train, y_test, smote_results, fitted
    )
    stack_df.to_csv(res_dir / "stacking_search.csv", index=False)

    smote_results.loc["Stacking (ours)"] = stack_metrics
    smote_results.to_csv(res_dir / "metrics_smote_tuned.csv")

    with open(res_dir / "best_params.json", "w") as f:
        json.dump({"per_model": best_params,
                   "stacking_best_cfg": {k: stack_cfg[k] for k in
                                         ["TopK", "Meta", "Passthrough",
                                          "Bases", "CV_F1"]}},
                  f, indent=2, default=str)

    plot_metric_bars(smote_results, fig_dir, "metrics_smote_tuned.png",
                     f"{pretty_name}: SMOTE + tuned + stacking")
    plot_roc({**fitted, "Stacking (ours)": stack_model},
             X_test, y_test, fig_dir, "roc_curves.png")

    best_name = smote_results["F1"].idxmax()
    best_model = stack_model if best_name == "Stacking (ours)" else fitted[best_name]
    plot_confusion(best_model, X_test, y_test, fig_dir,
                   "confusion_best.png",
                   f"{pretty_name} - {best_name}")

    print(f"\n-- Final results [{key}] --")
    print(smote_results.round(4).to_string())
    print(f"Best by F1: {best_name}")

    # Ablation across NONE / SMOTE / TUNE / BOTH conditions for all datasets.
    print("\n-- Ablation (NONE / SMOTE / TUNE / BOTH) --")
    ablation_df = run_ablation(X_train, X_test, y_train, y_test)
    ablation_df.to_csv(res_dir / "ablation.csv", index=False)
    wide = ablation_df.pivot(index="Model", columns="Condition",
                             values="F1")[["NONE", "SMOTE", "TUNE", "BOTH"]]
    wide.to_csv(res_dir / "ablation_f1_pivot.csv")
    print("\n  Ablation F1 by condition:")
    print(wide.round(4).to_string())

    return {"key": key, "name": pretty_name,
            "baseline": baseline, "tuned": smote_results,
            "best_model": best_name, "stack_cfg": stack_cfg}


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)

    summaries = []
    for key, (pretty_name, loader) in DATASETS.items():
        try:
            summaries.append(run_dataset(key, pretty_name, loader))
        except Exception as e:
            print(f"[ERROR] dataset '{key}' failed: {e}")

    # Cross-dataset summary
    print("\n" + "=" * 70)
    print("  CROSS-DATASET SUMMARY")
    print("=" * 70)
    rows = []
    for s in summaries:
        for model in s["tuned"].index:
            rows.append({"Dataset": s["key"], "Model": model,
                         **s["tuned"].loc[model].to_dict()})
    if rows:
        summary_df = pd.DataFrame(rows)
        summary_df.to_csv(RESULTS_DIR / "summary_all.csv", index=False)
        print(summary_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
