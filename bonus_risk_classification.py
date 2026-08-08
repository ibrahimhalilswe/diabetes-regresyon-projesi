"""
BONUS (istege bagli ek calisma): Risk Siniflandirmasi
======================================================

Not: Orijinal odev tanimi (regresyon.pdf) bu projenin bir siniflandirma
odevi OLMADIGINI acikca belirtir. Asagidaki bolum, temel regresyon
gorevinin YERINE GECMEZ; sadece ayni verinin klinik karar destegi
acisindan nasil kullanilabilecegini gostermek icin eklenmis, tamamen
ek ("bonus") bir analizdir.

Yaklasim: hedef degiskenin medyan degeri esik alinarak hastalar
"Dusuk Risk" / "Yuksek Risk" olarak 2 sinifa ayrilir ve 3 siniflandirma
modeli (Logistic Regression, Random Forest, XGBoost) Accuracy, Precision,
Recall, F1 ve ROC-AUC metrikleriyle karsilastirilir.

Calistirma:
    python bonus_risk_classification.py
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix,
)

from src.data_loader import load_data
from src.feature_engineering import add_engineered_features
from src import visualization as viz

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

BASE_DIR = os.path.dirname(__file__)
CHART_DIR = os.path.join(BASE_DIR, "outputs", "charts")
REPORT_DIR = os.path.join(BASE_DIR, "outputs", "reports")


def main():
    print("=" * 70)
    print("BONUS: RISK SINIFLANDIRMASI (Dusuk Risk / Yuksek Risk)")
    print("=" * 70)

    df = add_engineered_features(load_data())
    threshold = df["target"].median()
    df["risk"] = (df["target"] > threshold).astype(int)  # 1 = Yuksek Risk
    print(f"Esik (medyan target): {threshold:.2f}")
    print(df["risk"].value_counts().rename({0: "Dusuk Risk", 1: "Yuksek Risk"}))

    X = df.drop(columns=["target", "risk"])
    y = df["risk"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    classifiers = {
        "Lojistik Regresyon": (LogisticRegression(max_iter=2000), True),
        "Random Forest Siniflandirici": (RandomForestClassifier(n_estimators=300, max_depth=5, random_state=42, n_jobs=-1), False),
    }
    if HAS_XGBOOST:
        classifiers["XGBoost Siniflandirici"] = (XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42, verbosity=0), False)

    results = []
    roc_data = {}
    best_name, best_auc, best_model, best_pred = None, -1, None, None

    for name, (clf, use_scaled) in classifiers.items():
        Xtr, Xte = (X_train_s, X_test_s) if use_scaled else (X_train, X_test)
        clf.fit(Xtr, y_train)
        y_pred = clf.predict(Xte)
        y_proba = clf.predict_proba(Xte)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_data[name] = (fpr, tpr, auc)

        print(f"{name:32s} | Acc={acc:.4f} | Prec={prec:.4f} | Recall={rec:.4f} | F1={f1:.4f} | AUC={auc:.4f}")

        results.append({"Model": name, "Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1, "ROC-AUC": auc})

        if auc > best_auc:
            best_auc, best_name, best_model, best_pred = auc, name, clf, y_pred

    results_df = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
    results_df.to_csv(os.path.join(REPORT_DIR, "classification_model_metrics.csv"), index=False)
    print("\nEn iyi siniflandirici (ROC-AUC'a gore):", best_name)

    cm = confusion_matrix(y_test, best_pred)
    viz.plot_confusion_matrix(cm, labels=["Dusuk Risk", "Yuksek Risk"], model_name=best_name, out_dir=CHART_DIR)
    viz.plot_roc_curves(roc_data, CHART_DIR)

    print(f"\nGrafikler '{CHART_DIR}' klasorune kaydedildi.")
    return results_df


if __name__ == "__main__":
    main()
