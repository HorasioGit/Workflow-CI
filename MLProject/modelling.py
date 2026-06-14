"""
modelling.py
============
Training script untuk MLflow Project (Kriteria 3: Workflow CI).

Script ini dijalankan secara otomatis oleh GitHub Actions setiap kali
trigger terpantik. Melatih model Gradient Boosting dengan Hyperparameter Tuning,
mencatat semua parameter dan metrik ke DagsHub via MLflow (Manual Logging),
serta menyimpan model secara lokal untuk keperluan Docker build.

Nama      : Horasio Nissi Immanuel
Algoritma : Gradient Boosting Classifier
Dataset   : Online Payments Fraud Detection (preprocessed)
Tracking  : MLflow Manual Logging + DagsHub (online)
Tuning    : RandomizedSearchCV
"""

import os
import json
import shutil
import argparse
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
import mlflow.sklearn
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, auc
)

# ============================================================
# ARGUMENT PARSER (untuk MLflow Project entry point)
# ============================================================
parser = argparse.ArgumentParser()
parser.add_argument('--learning_rate', type=float, default=0.1)
parser.add_argument('--n_estimators',  type=int,   default=150)
parser.add_argument('--max_depth',     type=int,   default=5)
args = parser.parse_args()

# ============================================================
# KONFIGURASI
# ============================================================
SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR      = os.path.join(SCRIPT_DIR, 'fraud_detection_preprocessing')
DAGSHUB_OWNER = "HorasioGit"
DAGSHUB_REPO  = "Eksperimen_SML_Horasio-Nissi-Immanuel"

# ============================================================
# [1/7] LOAD DATA
# ============================================================
print("[1/7] Memuat dataset preprocessed...")
X_train = pd.read_csv(os.path.join(DATA_DIR, 'X_train.csv'))
X_test  = pd.read_csv(os.path.join(DATA_DIR, 'X_test.csv'))
y_train = pd.read_csv(os.path.join(DATA_DIR, 'y_train.csv')).values.ravel()
y_test  = pd.read_csv(os.path.join(DATA_DIR, 'y_test.csv')).values.ravel()
print(f"  X_train: {X_train.shape} | X_test: {X_test.shape}")

# ============================================================
# [2/7] CONNECT TO DAGSHUB (via GitHub Secrets)
# ============================================================
print("[2/7] DagsHub terhubung via Environment Variables (GitHub Secrets)...")
print(f"  Terhubung ke: https://dagshub.com/{DAGSHUB_OWNER}/{DAGSHUB_REPO}")

# ============================================================
# [3/7] HYPERPARAMETER TUNING
# ============================================================
print("[3/7] Menjalankan Hyperparameter Tuning (RandomizedSearchCV)...")

param_dist = {
    'n_estimators'     : [50, 100, args.n_estimators],
    'learning_rate'    : [0.05, args.learning_rate, 0.2],
    'max_depth'        : [3, args.max_depth, 6],
    'min_samples_split': [2, 5],
    'subsample'        : [0.8, 1.0],
}

gb = GradientBoostingClassifier(random_state=42)
search = RandomizedSearchCV(
    estimator=gb,
    param_distributions=param_dist,
    n_iter=10,
    cv=3,
    scoring='f1',
    n_jobs=-1,
    random_state=42,
    verbose=1
)
search.fit(X_train, y_train)

best_params = search.best_params_
best_model  = search.best_estimator_
print(f"  Best Parameters : {best_params}")
print(f"  Best CV F1      : {search.best_score_:.4f}")

# ============================================================
# [4/7] EVALUASI MODEL TERBAIK
# ============================================================
print("[4/7] Mengevaluasi model terbaik...")
y_pred       = best_model.predict(X_test)
y_pred_proba = best_model.predict_proba(X_test)[:, 1]

accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall    = recall_score(y_test, y_pred)
f1        = f1_score(y_test, y_pred)
roc_auc   = roc_auc_score(y_test, y_pred_proba)

print(f"  Accuracy  : {accuracy:.4f}")
print(f"  Precision : {precision:.4f}")
print(f"  Recall    : {recall:.4f}")
print(f"  F1-Score  : {f1:.4f}")
print(f"  ROC-AUC   : {roc_auc:.4f}")

# ============================================================
# [5/7] MANUAL LOGGING KE MLFLOW (DAGSHUB)
# ============================================================
print("[5/7] Melakukan Manual Logging ke MLflow (DagsHub)...")

with mlflow.start_run(run_name="GB_CI_Pipeline"):

    # --- Log Parameters ---
    mlflow.log_param("model_type",        "GradientBoostingClassifier")
    mlflow.log_param("n_estimators",      best_params['n_estimators'])
    mlflow.log_param("learning_rate",     best_params['learning_rate'])
    mlflow.log_param("max_depth",         best_params['max_depth'])
    mlflow.log_param("min_samples_split", best_params['min_samples_split'])
    mlflow.log_param("subsample",         best_params['subsample'])
    mlflow.log_param("tuning_method",     "RandomizedSearchCV")
    mlflow.log_param("cv_folds",          3)
    mlflow.log_param("scoring",           "f1")

    # --- Log Metrics ---
    mlflow.log_metric("accuracy",   accuracy)
    mlflow.log_metric("precision",  precision)
    mlflow.log_metric("recall",     recall)
    mlflow.log_metric("f1_score",   f1)
    mlflow.log_metric("roc_auc",    roc_auc)
    mlflow.log_metric("best_cv_f1", search.best_score_)

    # --- Log Model ---
    mlflow.sklearn.log_model(best_model, "model")

    # --- Artefak 1: Confusion Matrix ---
    print("  [Artefak 1] Membuat Confusion Matrix...")
    cm = confusion_matrix(y_test, y_pred)
    fig1, ax1 = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd',
                xticklabels=['Normal', 'Fraud'],
                yticklabels=['Normal', 'Fraud'], ax=ax1)
    ax1.set_title('Confusion Matrix — Gradient Boosting (CI Pipeline)',
                  fontsize=13, fontweight='bold')
    ax1.set_xlabel('Predicted')
    ax1.set_ylabel('Actual')
    plt.tight_layout()
    cm_path = os.path.join(SCRIPT_DIR, 'confusion_matrix.png')
    fig1.savefig(cm_path, dpi=150)
    plt.close(fig1)
    mlflow.log_artifact(cm_path)

    # --- Artefak 2: ROC Curve ---
    print("  [Artefak 2] Membuat ROC Curve...")
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_val = auc(fpr, tpr)
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    ax2.plot(fpr, tpr, color='darkorange', lw=2,
             label=f'ROC Curve (AUC = {roc_val:.4f})')
    ax2.plot([0, 1], [0, 1], 'navy', lw=1.5, linestyle='--')
    ax2.fill_between(fpr, tpr, alpha=0.15, color='darkorange')
    ax2.set_xlabel('False Positive Rate')
    ax2.set_ylabel('True Positive Rate')
    ax2.set_title('ROC Curve — Gradient Boosting (CI Pipeline)',
                  fontsize=13, fontweight='bold')
    ax2.legend(loc='lower right')
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    roc_path = os.path.join(SCRIPT_DIR, 'roc_curve.png')
    fig2.savefig(roc_path, dpi=150)
    plt.close(fig2)
    mlflow.log_artifact(roc_path)

    # --- Artefak 3: Classification Report ---
    print("  [Artefak 3] Menyimpan Classification Report...")
    report = classification_report(
        y_test, y_pred, target_names=['Normal', 'Fraud'], output_dict=True)
    report_path = os.path.join(SCRIPT_DIR, 'classification_report.json')
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    mlflow.log_artifact(report_path)

    # Simpan Run ID
    run_id = mlflow.active_run().info.run_id
    with open(os.path.join(SCRIPT_DIR, 'run_id.txt'), 'w') as f:
        f.write(run_id)
    print(f"\n  Run ID: {run_id}")

# ============================================================
# [6/7] SIMPAN MODEL LOKAL UNTUK DOCKER BUILD
# ============================================================
print("[6/7] Menyimpan model lokal untuk Docker build...")
local_model_path = os.path.join(SCRIPT_DIR, 'saved_model')
if os.path.exists(local_model_path):
    shutil.rmtree(local_model_path)
mlflow.sklearn.save_model(best_model, local_model_path)
print(f"  Model tersimpan di: {local_model_path}")

# ============================================================
# [7/7] SELESAI
# ============================================================
print("\n[7/7] SELESAI!")
print("=" * 60)
print(f"  Dashboard: https://dagshub.com/{DAGSHUB_OWNER}/{DAGSHUB_REPO}")
print("=" * 60)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Normal', 'Fraud']))
