# 🩺 Regresyon ile Diyabet İlerleme Tahmini

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![Scikit--Learn](https://img.shields.io/badge/Scikit--Learn-1.x-orange?logo=scikit-learn)
![XGBoost](https://img.shields.io/badge/XGBoost-3.x-red)
![Status](https://img.shields.io/badge/Durum-Tamamland%C4%B1-brightgreen)

Klinik ve demografik verileri kullanarak hastaların **1 yıl sonraki diyabet ilerleme skorunu** tahmin eden bir regresyon projesi. `regresyon.pdf` ödev tanımına birebir uyumludur: EDA, eksik/aykırı değer kontrolü, özellik mühendisliği, çoklu model karşılaştırması (MAE/MSE/RMSE/R²) ve gerçek-vs-tahmin görselleştirmesi içerir.

---

## ⚡ Hızlı Başlangıç

```bash
pip install -r requirements.txt
python main.py                      # ana regresyon pipeline'ı
python bonus_risk_classification.py # bonus: risk sınıflandırması (opsiyonel)
```

Çıktılar `outputs/charts/` (11 grafik, 300 DPI) ve `outputs/reports/` (CSV/Markdown tablolar) altında oluşur.

---

## 📁 Proje Yapısı

```
diabetes-regresyon-projesi/
├── main.py                      # Ana pipeline (veri → model → grafik)
├── bonus_risk_classification.py # Bonus: Düşük/Yüksek risk sınıflandırması
├── src/
│   ├── data_loader.py           # Veri yükleme, eksik/aykırı değer kontrolü
│   ├── feature_engineering.py   # Etkileşim ve polinom özellikler
│   ├── models.py                # Model kayıt defteri + hiperparametre gridleri
│   ├── evaluation.py            # Metrik hesaplama, GridSearchCV, 5-Fold CV
│   └── visualization.py         # Tüm grafik fonksiyonları
├── outputs/
│   ├── charts/                  # 11 adet 300 DPI grafik
│   └── reports/                 # model_metrics.csv/.md, outlier_report.csv
├── Diyabet_Regresyon_Raporu.docx
└── requirements.txt
```

## 📊 Veri Seti

`sklearn.datasets.load_diabetes` — 442 hasta, 10 klinik/demografik özellik (`age`, `sex`, `bmi`, `bp`, `s1`–`s6`), hedef değişken `target` (1 yıllık hastalık ilerleme skoru, sürekli). Veri seti önceden ortalama-merkezli ve birim varyansa ölçeklenmiştir; **eksik değer ve tekrarlanan satır bulunmamaktadır**.

## 🧪 Metodoloji

1. **EDA** — korelasyon matrisi, hedef değişken dağılımı, IQR ile aykırı değer tespiti
2. **Özellik Mühendisliği** — `bmi_bp`, `bmi_s5`, `bmi_squared`, `age_bmi`, `s3_s5` etkileşim/polinom terimleri eklendi (10 → 15 özellik)
3. **Model Eğitimi** — 9 model, 3 kategoride; her regüle/kernel model için `GridSearchCV` (5-fold) ile hiperparametre optimizasyonu
4. **Kararlılık Analizi** — her model ayrıca 5-fold çapraz doğrulama ile test edilerek tek bir train/test bölünmesine bağımlılık riski azaltıldı
5. **Değerlendirme** — MAE, MSE, RMSE, R² (test seti) + CV R² (ortalama ± std)

## 🏆 Model Karşılaştırma Tablosu

| Model | Kategori | MAE | RMSE | R² (test) | CV R² (5-fold) |
|---|---|:---:|:---:|:---:|:---:|
| **SVR (RBF)** | Kernel Tabanlı | 41.09 | **52.19** | **0.4858** | 0.4308 ± 0.061 |
| **Lasso** | Regüle | 42.29 | 52.34 | 0.4830 | **0.4816 ± 0.073** |
| XGBoost | Ağaç Tabanlı/Ensemble | 42.89 | 52.49 | 0.4800 | 0.4582 ± 0.074 |
| Gradient Boosting | Ağaç Tabanlı/Ensemble | 43.14 | 52.64 | 0.4770 | 0.4558 ± 0.076 |
| ElasticNet | Regüle | 43.09 | 52.69 | 0.4761 | 0.4765 ± 0.072 |
| Linear Regression (Baseline) | Baseline | 42.13 | 52.85 | 0.4729 | 0.4774 ± 0.070 |
| Ridge | Regüle | 43.21 | 52.92 | 0.4714 | 0.4770 ± 0.072 |
| Random Forest | Ağaç Tabanlı/Ensemble | 43.32 | 53.73 | 0.4551 | 0.4420 ± 0.096 |
| Decision Tree | Ağaç Tabanlı | 44.92 | 56.01 | 0.4078 | 0.3656 ± 0.150 |

**Model seçimi notu:** Tek train/test bölünmesinde en düşük RMSE'ye SVR (RBF) sahip olsa da, 5-fold CV'de standart sapması düşük ve CV ortalaması testten belirgin şekilde farklıdır (0.486 → 0.431) — bu, SVR'nin bu bölünmeye kısmen aşırı uyum sağladığına işaret eder. **Lasso Regression**, hem yüksek test R²'sine (0.483) hem de en yüksek ve en tutarlı CV R²'sine (0.482 ± 0.073) sahip olduğu için **önerilen nihai model** olarak belirlenmiştir.

## 🩹 Bonus: Risk Sınıflandırması (opsiyonel ek çalışma)

> Not: Asıl ödev bir regresyon ödevidir; bu bölüm zorunlu değildir, sadece aynı verinin klinik karar desteği açısından ek bir kullanımını göstermek için eklenmiştir. Hedef değişken medyan eşiğine (140.5) göre "Düşük Risk" / "Yüksek Risk" olarak ikiye ayrılmıştır.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|:---:|:---:|:---:|:---:|:---:|
| **Lojistik Regresyon** | **0.775** | **0.773** | 0.773 | **0.773** | **0.821** |
| Random Forest Sınıflandırıcı | 0.708 | 0.661 | **0.841** | 0.740 | 0.817 |
| XGBoost Sınıflandırıcı | 0.697 | 0.667 | 0.773 | 0.716 | 0.797 |

## 📈 Grafikler (`outputs/charts/`)

| # | Dosya | Açıklama |
|---|---|---|
| 01 | correlation_heatmap.png | Özellikler arası korelasyon matrisi |
| 02 | target_distribution.png | Hedef değişken dağılımı + medyan risk eşiği |
| 03 | outlier_boxplot.png | IQR yöntemiyle aykırı değer kontrolü |
| 04 | actual_vs_predicted_best_model.png | En iyi model için gerçek vs tahmin |
| 05 | metrics_comparison.png | Tüm modeller için RMSE ve R² karşılaştırması |
| 06 | cv_score_distribution.png | 5-fold CV R² dağılımı (kararlılık analizi) |
| 07 | actual_vs_predicted_all_models.png | Tüm modeller için gerçek vs tahmin (grid) |
| 08 | residual_analysis.png | Artık (residual) analizi |
| 09 | feature_importance.png | En iyi ağaç tabanlı modelin özellik önemleri |
| 10 | confusion_matrix.png | (Bonus) Risk sınıflandırması karmaşıklık matrisi |
| 11 | roc_auc_curves.png | (Bonus) ROC-AUC eğrileri |

## 🔍 Sonuç

En belirleyici klinik özellikler **BMI** ve **s5 (serum trigliserit)** olarak tespit edilmiştir. Regüle edilmiş doğrusal modeller (Lasso, ElasticNet), 442 gözlemlik küçük ve büyük ölçüde doğrusal yapıya sahip bu veri setinde, ağaç tabanlı modellere göre daha kararlı sonuçlar üretmiştir. Tüm modellerde RMSE'nin MAE'den belirgin şekilde yüksek olması, veri setindeki bazı aykırı gözlemlerin modelleri zorladığını göstermektedir.

---
**Hazırlayan:** İbrahim Halil Yılmaz · Ağustos 2026
