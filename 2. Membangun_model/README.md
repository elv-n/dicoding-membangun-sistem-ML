# Membangun_model — SMSML Titanic (Advanced)

Folder ini berisi pipeline training Titanic untuk submission **SMSML – Membangun Model** tahap **ADVANCED**:

- MLflow Tracking dihosting di **DagsHub** (online).
- Hyperparameter tuning + manual logging metrik dan artefak tambahan.

## 📦 Isi Folder

| File / Folder            | Deskripsi                                                        |
| ------------------------ | ---------------------------------------------------------------- |
| `modelling_tuning.py`    | Script utama (advanced): GridSearchCV + autolog + manual logging |
| `dataset_preprocessing/` | Data hasil preprocessing dari `Eksperimen_SML_Eliv-Kurniawan`    |
| `DagsHub.txt`            | Link MLflow Tracking di DagsHub                                  |
| `TUTORIAL_DAGSHUB.md`    | Tutorial setup DagsHub & MLflow                                  |
| `requirements.txt`       | Dependency list                                                  |
| `screenshoot_dasboard/`  | Screenshot dashboard MLflow (untuk submission)                   |
| `screenshoot_artifak/`   | Screenshot tab Artifacts MLflow (untuk submission)               |
| `.env`                   | Kredensial DagsHub (diabaikan oleh git)                          |

## 🎯 Pemenuhan Kriteria

### 1. Tracking ke DagsHub (online)

`modelling_tuning.py` membaca `MLFLOW_TRACKING_URI` dari `.env` lalu memanggil `mlflow.set_tracking_uri(...)`. Semua run otomatis tersimpan di DagsHub MLflow.

### 2. Struktur artefak run (Skilled)

Setiap run otomatis menghasilkan struktur:

```
model/
├── MLmodel
├── conda.yaml
├── model.pkl
├── python_env.yaml
└── requirements.txt
estimator.html
metric_info.json
training_confusion_matrix.png
```

### 3. Artefak tambahan (Advanced, ≥ 2 di luar skilled)

```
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
```

### 4. Manual logging metrik (12 metrik tambahan)

`manual_accuracy`, `manual_precision`, `manual_recall`, `manual_f1`, `manual_roc_auc`, `manual_specificity`, `manual_balanced_accuracy`, `manual_mcc`, `manual_log_loss`, `manual_brier_score`, `manual_train_accuracy`, `manual_train_test_gap`.

## 🚀 Quick Start

```cmd
pip install -r requirements.txt

REM Pastikan kredensial DagsHub ada di .env (lihat TUTORIAL_DAGSHUB.md)
python modelling_tuning.py
```

Setelah selesai, buka URL pada `DagsHub.txt` di browser → pilih experiment `Titanic_Tuning_ManualLogging` → klik run terbaru → screenshot:

- Tab **Overview / Metrics** → simpan ke `screenshoot_dasboard/`
- Tab **Artifacts** → simpan ke `screenshoot_artifak/`

```

```
