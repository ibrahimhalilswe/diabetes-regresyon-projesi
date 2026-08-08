"""Ozellik muhendisligi: klinik olarak anlamli etkilesim ve polinom terimleri."""

import pandas as pd


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Korelasyon analizinde one cikan bmi, bp ve s5 degiskenlerine dayanarak
    yeni etkilesim (interaction) ve karesel (polynomial) ozellikler ekler.

    - bmi_bp: BMI * kan basinci etkilesimi (metabolik yuk gostergesi)
    - bmi_s5: BMI * serum trigliserit etkilesimi (en guclu iki belirtec)
    - bmi_squared: BMI'nin dogrusal olmayan etkisini yakalamak icin
    - age_bmi: yas ile BMI etkilesimi
    - s3_s5: HDL kolesterol ile trigliserit orani benzeri etkilesim
    """
    out = df.copy()
    out["bmi_bp"] = out["bmi"] * out["bp"]
    out["bmi_s5"] = out["bmi"] * out["s5"]
    out["bmi_squared"] = out["bmi"] ** 2
    out["age_bmi"] = out["age"] * out["bmi"]
    out["s3_s5"] = out["s3"] * out["s5"]
    return out


ENGINEERED_COLUMNS = ["bmi_bp", "bmi_s5", "bmi_squared", "age_bmi", "s3_s5"]
