"""Tum grafik ciz-ve-kaydet fonksiyonlari. Cikti: outputs/charts altina 300 DPI PNG."""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
DPI = 300


def _save(fig, out_dir, filename):
    path = os.path.join(out_dir, filename)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_correlation_heatmap(df, out_dir):
    fig, ax = plt.subplots(figsize=(11, 9))
    corr = df.corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True, ax=ax)
    ax.set_title("Ozellikler Arasi Korelasyon Matrisi (Feature-Engineered Dahil)")
    return _save(fig, out_dir, "01_correlation_heatmap.png")


def plot_target_distribution(df, out_dir, threshold=None):
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df["target"], kde=True, color="steelblue", ax=ax)
    if threshold is not None:
        ax.axvline(threshold, color="red", linestyle="--", label=f"Medyan Esik = {threshold:.1f}")
        ax.legend()
    ax.set_title("Hedef Degisken (Hastalik Ilerleme Skoru) Dagilimi")
    ax.set_xlabel("Hastalik Ilerleme Skoru")
    return _save(fig, out_dir, "02_target_distribution.png")


def plot_outlier_boxplot(df, out_dir, columns):
    fig, ax = plt.subplots(figsize=(13, 6))
    sns.boxplot(data=df[columns], ax=ax)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
    ax.set_title("Ozelliklerde Aykiri Deger (Outlier) Kontrolu - IQR Yontemi")
    return _save(fig, out_dir, "03_outlier_boxplot.png")


def plot_metric_comparison(results_df, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    order = results_df.sort_values("RMSE")["Model"]
    sns.barplot(data=results_df, x="Model", y="RMSE", order=order, hue="Model", legend=False, palette="viridis", ax=axes[0])
    axes[0].set_title("Modellere Gore RMSE (Dusuk = Iyi)")
    axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=40, ha="right")

    order_r2 = results_df.sort_values("R2", ascending=False)["Model"]
    sns.barplot(data=results_df, x="Model", y="R2", order=order_r2, hue="Model", legend=False, palette="viridis", ax=axes[1])
    axes[1].set_title("Modellere Gore R2 Skoru (Yuksek = Iyi)")
    axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=40, ha="right")
    fig.tight_layout()
    return _save(fig, out_dir, "05_metrics_comparison.png")


def plot_cv_score_distribution(cv_scores: dict, out_dir):
    """cv_scores: {model_adi: np.array(fold_scores)}"""
    fig, ax = plt.subplots(figsize=(11, 6))
    data = pd.DataFrame(cv_scores)
    data_melt = data.melt(var_name="Model", value_name="R2 (5-Fold CV)")
    order = data.mean().sort_values(ascending=False).index
    sns.boxplot(data=data_melt, x="Model", y="R2 (5-Fold CV)", order=order, hue="Model", legend=False, palette="coolwarm", ax=ax)
    sns.stripplot(data=data_melt, x="Model", y="R2 (5-Fold CV)", order=order, color="black", size=4, alpha=0.6, ax=ax)
    ax.set_title("5-Fold Capraz Dogrulama R2 Dagilimi (Kararlilik Analizi)")
    ax.tick_params(axis="x", rotation=40)
    fig.tight_layout()
    return _save(fig, out_dir, "06_cv_score_distribution.png")


def plot_actual_vs_predicted_best(y_test, y_pred, model_name, out_dir):
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(y_test, y_pred, alpha=0.65, color="teal", edgecolor="w", s=55)
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", lw=2, label="Mukemmel Tahmin (y=x)")
    ax.set_xlabel("Gercek Deger (y_test)")
    ax.set_ylabel("Tahmin Edilen Deger (y_pred)")
    ax.set_title(f"Gercek vs Tahmin - En Iyi Model: {model_name}")
    ax.legend()
    return _save(fig, out_dir, "04_actual_vs_predicted_best_model.png")


def plot_actual_vs_predicted_grid(predictions: dict, y_test, out_dir):
    n = len(predictions)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 5 * nrows))
    axes = np.array(axes).reshape(-1)
    for ax, (name, y_pred) in zip(axes, predictions.items()):
        ax.scatter(y_test, y_pred, alpha=0.6, s=35)
        lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
        ax.plot(lims, lims, "r--", lw=1.5)
        ax.set_title(name, fontsize=11)
        ax.set_xlabel("Gercek")
        ax.set_ylabel("Tahmin")
    for ax in axes[len(predictions):]:
        ax.axis("off")
    fig.tight_layout()
    return _save(fig, out_dir, "07_actual_vs_predicted_all_models.png")


def plot_residuals(y_test, y_pred, model_name, out_dir):
    residuals = y_test - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(y_pred, residuals, alpha=0.6, color="darkorange", edgecolor="w")
    axes[0].axhline(0, color="red", linestyle="--")
    axes[0].set_xlabel("Tahmin Edilen Deger")
    axes[0].set_ylabel("Artik (Gercek - Tahmin)")
    axes[0].set_title(f"Artik Dagilimi - {model_name}")

    sns.histplot(residuals, kde=True, color="darkorange", ax=axes[1])
    axes[1].set_title("Artiklarin Dagilimi (Normallik Kontrolu)")
    axes[1].set_xlabel("Artik Degeri")
    fig.tight_layout()
    return _save(fig, out_dir, "08_residual_analysis.png")


def plot_feature_importance(importances: pd.Series, model_name, out_dir):
    fig, ax = plt.subplots(figsize=(8, 6))
    importances.sort_values().plot(kind="barh", color="darkorange", ax=ax)
    ax.set_title(f"{model_name} - Ozellik Onem Duzeyleri")
    return _save(fig, out_dir, "09_feature_importance.png")


def plot_confusion_matrix(cm, labels, model_name, out_dir):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Tahmin Edilen")
    ax.set_ylabel("Gercek")
    ax.set_title(f"Karmasiklik Matrisi - {model_name}")
    return _save(fig, out_dir, "10_confusion_matrix.png")


def plot_roc_curves(roc_data: dict, out_dir):
    """roc_data: {model_adi: (fpr, tpr, auc)}"""
    fig, ax = plt.subplots(figsize=(7, 6.5))
    for name, (fpr, tpr, auc) in roc_data.items():
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Rastgele Tahmin")
    ax.set_xlabel("Yanlis Pozitif Orani (FPR)")
    ax.set_ylabel("Dogru Pozitif Orani (TPR)")
    ax.set_title("ROC-AUC Egrileri - Risk Siniflandirmasi")
    ax.legend()
    return _save(fig, out_dir, "11_roc_auc_curves.png")
