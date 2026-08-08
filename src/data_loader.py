"""Veri setinin yuklenmesi ve temel kalite kontrolleri."""

import pandas as pd
from sklearn.datasets import load_diabetes


def load_data() -> pd.DataFrame:
    """sklearn.datasets.load_diabetes veri setini DataFrame olarak dondurur."""
    data = load_diabetes(as_frame=True)
    return data.frame.copy()


def missing_value_report(df: pd.DataFrame) -> pd.DataFrame:
    """Her sutun icin eksik deger sayisi ve yuzdesini raporlar."""
    missing = df.isnull().sum()
    pct = (missing / len(df)) * 100
    return pd.DataFrame({"Eksik Deger Sayisi": missing, "Eksik Deger Yuzdesi (%)": pct})


def duplicate_report(df: pd.DataFrame) -> int:
    """Tekrarlanan satir sayisini dondurur."""
    return int(df.duplicated().sum())


def outlier_report(df: pd.DataFrame, target_col: str = "target") -> pd.DataFrame:
    """IQR yontemiyle her ozellik icin aykiri deger sayisini hesaplar."""
    rows = []
    for col in df.columns:
        if col == target_col:
            continue
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_outliers = int(((df[col] < lower) | (df[col] > upper)).sum())
        rows.append({"Ozellik": col, "Aykiri Deger Sayisi": n_outliers, "Alt Sinir": lower, "Ust Sinir": upper})
    return pd.DataFrame(rows)
