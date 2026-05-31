"""
modelling_tuning.py
===================
Hyperparameter tuning + MANUAL LOGGING ke MLflow Tracking UI (DagsHub).

Memenuhi tahap *ADVANCED* kriteria SMSML "Membangun Model":
- Tracking ke DagsHub MLflow agar artefak tersimpan online.
- GridSearchCV untuk hyperparameter tuning RandomForestClassifier.
- mlflow.sklearn.autolog() menghasilkan struktur SKILLED:
      model/
        ├── MLmodel
        ├── conda.yaml
        ├── model.pkl
        ├── python_env.yaml
        └── requirements.txt
      estimator.html
      metric_info.json                 (manual logging, root run)
      training_confusion_matrix.png
- Manual logging metrik tambahan (di luar autolog):
      manual_accuracy, manual_precision, manual_recall, manual_f1,
      manual_roc_auc, manual_specificity, manual_balanced_accuracy,
      manual_mcc, manual_log_loss, manual_brier_score,
      manual_train_accuracy, manual_train_test_gap.
- Manual logging artefak tambahan (>= 2, untuk kriteria ADVANCED):
      plots/confusion_matrix.png
      plots/roc_curve.png
      plots/precision_recall_curve.png
      plots/calibration_plot.png
      plots/feature_importance_plot.png
      plots/learning_curve.png
      reports/classification_report.txt
      reports/feature_importances.csv
      reports/test_predictions.csv
      reports/cv_results_full.csv
      model_backup/best_model.joblib

Cara menjalankan:
    1. Isi kredensial DagsHub di file `.env` (lihat TUTORIAL_DAGSHUB.md).
    2. python modelling_tuning.py
    3. Buka MLFLOW_TRACKING_URI di browser untuk verifikasi run.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # Non-GUI backend, hindari error Tk dari thread autolog
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import seaborn as sns
from dotenv import load_dotenv
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.calibration import calibration_curve
from sklearn.model_selection import GridSearchCV, learning_curve

# Load .env (jika ada) -> otomatis isi MLFLOW_TRACKING_URI/USERNAME/PASSWORD
load_dotenv(Path(__file__).parent / ".env")

DATA_DIR = Path(__file__).parent / "dataset_preprocessing"
ART_DIR = Path(__file__).parent / "artifacts_tmp"
ART_DIR.mkdir(exist_ok=True)


# ----------------------------- Helpers --------------------------------------
def load_dataset():
    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    X_test = pd.read_csv(DATA_DIR / "X_test.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze("columns")
    y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze("columns")
    return X_train, X_test, y_train, y_test


def save_confusion_matrix(y_true, y_pred, path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Not Survived", "Survived"],
        yticklabels=["Not Survived", "Survived"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def save_roc_curve(y_true, y_proba, path: Path) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}", color="#2980b9")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.6)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def save_feature_importances(model, columns, path: Path) -> pd.DataFrame:
    fi = pd.DataFrame(
        {"feature": columns, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False)
    fi.to_csv(path, index=False)
    return fi


def save_pr_curve(y_true, y_proba, path: Path) -> None:
    prec, rec, _ = precision_recall_curve(y_true, y_proba)
    plt.figure(figsize=(5, 4))
    plt.plot(rec, prec, color="#27ae60")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def save_calibration_plot(y_true, y_proba, path: Path) -> None:
    prob_true, prob_pred = calibration_curve(y_true, y_proba, n_bins=10)
    plt.figure(figsize=(5, 4))
    plt.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Perfectly calibrated")
    plt.plot(prob_pred, prob_true, marker="o", color="#8e44ad", label="Model")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Fraction of positives")
    plt.title("Calibration Plot")
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def save_feature_importance_plot(fi_df: pd.DataFrame, path: Path) -> None:
    top = fi_df.head(15).iloc[::-1]
    plt.figure(figsize=(6, 5))
    plt.barh(top["feature"], top["importance"], color="#2980b9")
    plt.xlabel("Importance")
    plt.title("Top 15 Feature Importances")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def save_learning_curve(model, X, y, path: Path) -> None:
    sizes, train_scores, val_scores = learning_curve(
        model, X, y,
        cv=5, scoring="f1", n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 8),
        random_state=42,
    )
    train_mean = train_scores.mean(axis=1)
    val_mean = val_scores.mean(axis=1)
    plt.figure(figsize=(5, 4))
    plt.plot(sizes, train_mean, "o-", color="#c0392b", label="Train F1")
    plt.plot(sizes, val_mean, "o-", color="#16a085", label="CV F1")
    plt.xlabel("Training set size")
    plt.ylabel("F1 score")
    plt.title("Learning Curve")
    plt.legend(loc="best")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def save_predictions(X_test, y_test, y_pred, y_proba, path: Path) -> None:
    df = X_test.copy()
    df["y_true"] = y_test.values
    df["y_pred"] = y_pred
    df["y_proba"] = y_proba
    df["correct"] = (df["y_true"] == df["y_pred"]).astype(int)
    df.to_csv(path, index=False)


# ----------------------------- Main pipeline --------------------------------
def main() -> None:
    # Tahap ADVANCED: tracking URI HARUS di-set ke DagsHub.
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        raise RuntimeError(
            "MLFLOW_TRACKING_URI belum di-set. Isi file .env dengan URL "
            "DagsHub MLflow Anda (lihat TUTORIAL_DAGSHUB.md)."
        )
    mlflow.set_tracking_uri(tracking_uri)
    print(f"[mlflow] tracking URI: {tracking_uri}")

    mlflow.set_experiment("Titanic_Tuning_ManualLogging")

    # autolog menghasilkan struktur SKILLED (model/, estimator.html,
    # training_confusion_matrix.png). log_input_examples=False agar folder
    # model/ hanya berisi 5 file standar sesuai kriteria.
    mlflow.sklearn.autolog(log_models=True, log_input_examples=False)

    X_train, X_test, y_train, y_test = load_dataset()

    # ---- Hyperparameter tuning -------------------------------------------
    param_grid = {
        "n_estimators": [100, 200, 400],
        "max_depth": [None, 5, 10, 20],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    }

    base = RandomForestClassifier(random_state=42, n_jobs=-1)

    with mlflow.start_run(run_name="rf_gridsearch_manual") as run:
        run_id = run.info.run_id
        print(f"[tuning] run_id = {run_id}")

        grid = GridSearchCV(
            estimator=base,
            param_grid=param_grid,
            scoring="f1",
            cv=5,
            n_jobs=-1,
            verbose=1,
        )
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_
        print(f"[tuning] best_params = {grid.best_params_}")

        # ---- Predictions --------------------------------------------------
        y_pred = best_model.predict(X_test)
        y_proba = best_model.predict_proba(X_test)[:, 1]

        # Train predictions untuk overfitting indicator
        y_train_pred = best_model.predict(X_train)

        # ---- Metrics di luar autolog -------------------------------------
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)

        bal_acc = balanced_accuracy_score(y_test, y_pred)
        mcc = matthews_corrcoef(y_test, y_pred)
        ll = log_loss(y_test, y_proba)
        brier = brier_score_loss(y_test, y_proba)

        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        train_acc = accuracy_score(y_train, y_train_pred)
        gap = train_acc - acc  # >0 -> overfitting

        manual_metrics = {
            "manual_accuracy": acc,
            "manual_precision": prec,
            "manual_recall": rec,
            "manual_f1": f1,
            "manual_roc_auc": auc,
            "manual_specificity": specificity,
            "manual_balanced_accuracy": bal_acc,
            "manual_mcc": mcc,
            "manual_log_loss": ll,
            "manual_brier_score": brier,
            "manual_train_accuracy": train_acc,
            "manual_train_test_gap": gap,
        }
        mlflow.log_metrics(manual_metrics)
        for k, v in manual_metrics.items():
            print(f"  {k:28s} = {v:.4f}")

        # Log best params manual juga (selain autolog)
        for k, v in grid.best_params_.items():
            mlflow.log_param(f"best_{k}", v)
        mlflow.log_param("cv_folds", 5)
        mlflow.log_param("scoring", "f1")
        mlflow.set_tag("model_type", "RandomForestClassifier")
        mlflow.set_tag("stage", "advanced_manual_logging")

        # ---- Artefak tambahan ---------------------------------------------
        # Catatan struktur (sesuai kriteria SKILLED):
        #   model/                          (autolog)
        #     ├── MLmodel
        #     ├── conda.yaml
        #     ├── model.pkl
        #     ├── python_env.yaml
        #     └── requirements.txt
        #   estimator.html                  (autolog)
        #   metric_info.json                <-- root run (manual, di sini)
        #   training_confusion_matrix.png   (autolog)
        #
        # Untuk ADVANCED kita tambahkan minimal 2 artefak ekstra di subfolder
        # plots/ dan reports/.

        # 1. Confusion matrix PNG (advanced extra)
        cm_path = ART_DIR / "confusion_matrix.png"
        save_confusion_matrix(y_test, y_pred, cm_path)
        mlflow.log_artifact(str(cm_path), artifact_path="plots")

        # 2. ROC curve PNG (advanced extra)
        roc_path = ART_DIR / "roc_curve.png"
        save_roc_curve(y_test, y_proba, roc_path)
        mlflow.log_artifact(str(roc_path), artifact_path="plots")

        # 3. Classification report TXT (advanced extra)
        report = classification_report(
            y_test, y_pred,
            target_names=["Not Survived", "Survived"],
            digits=4,
        )
        report_path = ART_DIR / "classification_report.txt"
        report_path.write_text(report, encoding="utf-8")
        mlflow.log_artifact(str(report_path), artifact_path="reports")

        # 4. Feature importances CSV (advanced extra)
        fi_path = ART_DIR / "feature_importances.csv"
        fi_df = save_feature_importances(best_model, X_train.columns, fi_path)
        mlflow.log_artifact(str(fi_path), artifact_path="reports")

        # 5. metric_info.json di ROOT run (sesuai struktur SKILLED).
        meta = {
            "run_id": run_id,
            "best_params": grid.best_params_,
            "best_cv_score_f1": grid.best_score_,
            "metrics": manual_metrics,
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "n_features": int(X_train.shape[1]),
        }
        meta_path = ART_DIR / "metric_info.json"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        # artifact_path=None -> simpan di root run
        mlflow.log_artifact(str(meta_path))

        # 6. Model joblib backup (advanced extra)
        joblib_path = ART_DIR / "best_model.joblib"
        joblib.dump(best_model, joblib_path)
        mlflow.log_artifact(str(joblib_path), artifact_path="model_backup")

        # 7. Precision-Recall curve PNG (advanced extra)
        pr_path = ART_DIR / "precision_recall_curve.png"
        save_pr_curve(y_test, y_proba, pr_path)
        mlflow.log_artifact(str(pr_path), artifact_path="plots")

        # 8. Calibration plot PNG (advanced extra)
        cal_path = ART_DIR / "calibration_plot.png"
        save_calibration_plot(y_test, y_proba, cal_path)
        mlflow.log_artifact(str(cal_path), artifact_path="plots")

        # 9. Feature importance bar plot PNG (advanced extra)
        fi_plot_path = ART_DIR / "feature_importance_plot.png"
        save_feature_importance_plot(fi_df, fi_plot_path)
        mlflow.log_artifact(str(fi_plot_path), artifact_path="plots")

        # 10. Learning curve PNG (advanced extra)
        lc_path = ART_DIR / "learning_curve.png"
        save_learning_curve(best_model, X_train, y_train, lc_path)
        mlflow.log_artifact(str(lc_path), artifact_path="plots")

        # 11. Predictions CSV (advanced extra) - row-level test predictions
        pred_path = ART_DIR / "test_predictions.csv"
        save_predictions(X_test, y_test, y_pred, y_proba, pred_path)
        mlflow.log_artifact(str(pred_path), artifact_path="reports")

        # 12. CV results CSV (advanced extra) - hasil GridSearchCV penuh
        cv_path = ART_DIR / "cv_results_full.csv"
        pd.DataFrame(grid.cv_results_).to_csv(cv_path, index=False)
        mlflow.log_artifact(str(cv_path), artifact_path="reports")

        # Top-5 feature importances ke metrics agar mudah dilihat di UI
        for rank, row in enumerate(fi_df.head(5).itertuples(index=False), 1):
            mlflow.log_metric(f"top{rank}_importance", float(row.importance))
            mlflow.set_tag(f"top{rank}_feature", row.feature)

        print(f"[tuning] best_cv_f1   = {grid.best_score_:.4f}")
        print(f"[tuning] artifacts    -> {ART_DIR}")
        print(f"[tuning] DONE. Open MLflow UI to inspect run {run_id}.")


if __name__ == "__main__":
    main()
