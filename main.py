"""
Yapay Zeka Staj Projesi: Regresyon ile Diyabet Ilerleme Tahmini
================================================================

Calistirma:
    python main.py

Pipeline:
    1. Veri yukleme (sklearn.datasets.load_diabetes)
    2. Kalite kontrolleri: eksik deger, tekrarlanan satir, aykiri deger (IQR)
    3. Kesifsel Veri Analizi (EDA) + korelasyon
    4. Ozellik muhendisligi (interaction / polynomial terimleri)
    5. 8 regresyon modeli (3 kategori), GridSearchCV ile hiperparametre optimizasyonu
    6. 5-Fold Capraz Dogrulama ile kararlilik analizi
    7. MAE / MSE / RMSE / R2 karsilastirma tablosu (CSV + Markdown)
    8. Gorsellestirme: 9 grafik, 300 DPI, outputs/charts altina kaydedilir
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data_loader import load_data, missing_value_report, duplicate_report, outlier_report
from src.feature_engineering import add_engineered_features, ENGINEERED_COLUMNS
from src.models import MODEL_REGISTRY, SCALED_MODELS
from src.evaluation import compute_metrics, fit_best_estimator, cross_validated_r2, build_comparison_table
from src import visualization as viz

BASE_DIR = os.path.dirname(__file__)
CHART_DIR = os.path.join(BASE_DIR, "outputs", "charts")
REPORT_DIR = os.path.join(BASE_DIR, "outputs", "reports")
os.makedirs(CHART_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def main():
    # ---------- 1) Veri Yukleme ----------
    section("1) VERI YUKLEME")
    df_raw = load_data()
    print(f"Boyut: {df_raw.shape[0]} gozlem, {df_raw.shape[1]} sutun (10 ozellik + target)")

    # ---------- 2) Kalite Kontrolleri ----------
    section("2) VERI KALITE KONTROLLERI")
    missing_df = missing_value_report(df_raw)
    print("Eksik Deger Raporu:\n", missing_df)
    dup_count = duplicate_report(df_raw)
    print(f"\nTekrarlanan satir sayisi: {dup_count}")
    outliers_df = outlier_report(df_raw)
    print("\nAykiri Deger (IQR) Raporu:\n", outliers_df.to_string(index=False))
    outliers_df.to_csv(os.path.join(REPORT_DIR, "outlier_report.csv"), index=False)

    # ---------- 3) EDA Gorselleri ----------
    section("3) KESIFSEL VERI ANALIZI (EDA)")
    viz.plot_correlation_heatmap(df_raw, CHART_DIR)
    viz.plot_target_distribution(df_raw, CHART_DIR, threshold=df_raw["target"].median())
    viz.plot_outlier_boxplot(df_raw, CHART_DIR, columns=[c for c in df_raw.columns if c != "target"])
    target_corr = df_raw.corr()["target"].sort_values(ascending=False)
    print("Hedef degiskenle korelasyonlar:\n", target_corr)

    # ---------- 4) Ozellik Muhendisligi ----------
    section("4) OZELLIK MUHENDISLIGI")
    df = add_engineered_features(df_raw)
    print(f"Eklenen yeni ozellikler: {ENGINEERED_COLUMNS}")
    print(f"Yeni toplam ozellik sayisi: {df.shape[1] - 1}")

    X = df.drop(columns=["target"])
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)
    X_scaled_full = pd.DataFrame(scaler.transform(X), columns=X.columns, index=X.index)

    # ---------- 5) Model Egitimi + GridSearchCV ----------
    section("5) MODEL EGITIMI VE HIPERPARAMETRE OPTIMIZASYONU")
    results = []
    predictions = {}
    fitted_models = {}
    cv_scores_all = {}

    for name, spec in MODEL_REGISTRY.items():
        use_scaled = name in SCALED_MODELS
        Xtr = X_train_scaled if use_scaled else X_train
        Xte = X_test_scaled if use_scaled else X_test
        Xfull = X_scaled_full if use_scaled else X

        best_model, best_params = fit_best_estimator(spec["model"], spec["param_grid"], Xtr, y_train)
        y_pred = best_model.predict(Xte)
        metrics = compute_metrics(y_test, y_pred)

        cv_mean, cv_std, cv_fold_scores = cross_validated_r2(best_model, Xfull, y)

        label = f"{name} ({best_params})" if best_params else name
        print(f"{label:55s} | RMSE={metrics['RMSE']:.2f} | R2={metrics['R2']:.4f} | CV R2={cv_mean:.4f}±{cv_std:.4f}")

        results.append({
            "Model": name,
            "Kategori": spec["category"],
            "En Iyi Parametreler": str(best_params) if best_params else "-",
            "MAE": metrics["MAE"], "MSE": metrics["MSE"], "RMSE": metrics["RMSE"], "R2": metrics["R2"],
            "CV R2 (mean)": cv_mean, "CV R2 (std)": cv_std,
        })
        predictions[name] = y_pred
        fitted_models[name] = best_model
        cv_scores_all[name] = cv_fold_scores

    results_df = build_comparison_table(results)
    results_df.to_csv(os.path.join(REPORT_DIR, "regression_model_metrics.csv"), index=False)
    results_df.to_markdown(os.path.join(REPORT_DIR, "regression_model_metrics.md"), index=False)

    section("MODEL KARSILASTIRMA TABLOSU (RMSE artan siraya gore)")
    print(results_df.to_string(index=False))

    best_row = results_df.iloc[0]
    best_name = best_row["Model"]
    print(f"\nEn iyi model: {best_name}  (RMSE={best_row['RMSE']:.2f}, R2={best_row['R2']:.4f})")

    # ---------- 6) Gorsellestirme ----------
    section("6) SONUC GORSELLESTIRME")
    viz.plot_metric_comparison(results_df, CHART_DIR)
    viz.plot_cv_score_distribution(cv_scores_all, CHART_DIR)
    viz.plot_actual_vs_predicted_best(y_test, predictions[best_name], best_name, CHART_DIR)
    viz.plot_actual_vs_predicted_grid(predictions, y_test, CHART_DIR)
    viz.plot_residuals(y_test, predictions[best_name], best_name, CHART_DIR)

    # Feature importance: agac tabanli en iyi modelden (varsa)
    tree_candidates = results_df[results_df["Kategori"].str.contains("Agac", na=False)]
    if not tree_candidates.empty:
        best_tree_name = tree_candidates.iloc[0]["Model"]
        best_tree_model = fitted_models[best_tree_name]
        if hasattr(best_tree_model, "feature_importances_"):
            importances = pd.Series(best_tree_model.feature_importances_, index=X.columns)
            viz.plot_feature_importance(importances, best_tree_name, CHART_DIR)

    print(f"\nTum grafikler '{CHART_DIR}' klasorune, tablolar '{REPORT_DIR}' klasorune kaydedildi.")
    return results_df, best_name


if __name__ == "__main__":
    main()
