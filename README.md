# 🩺 Regresyon ile Diyabet İlerleme Tahmini

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![Scikit--Learn](https://img.shields.io/badge/Scikit--Learn-1.x-orange?logo=scikit-learn)
![XGBoost](https://img.shields.io/badge/XGBoost-3.x-red)
![Status](https://img.shields.io/badge/Durum-Tamamland%C4%B1-brightgreen)

Klinik ve demografik verileri kullanarak hastaların **1 yıl sonraki diyabet ilerleme skorunu** tahmin eden bir regresyon projesi. `regresyon.pdf` ödev tanımına birebir uyumludur: EDA, eksik/aykırı değer kontrolü, özellik mühendisliği, çoklu model karşılaştırması (MAE/MSE/RMSE/R²) ve gerçek-vs-tahmin görselleştirmesi içerir.

---

## ⚡ Hızlı Başlangıç & Kurulum

<details open>
<summary><b>🚀 Projeyi Çalıştırma Adımları (Genişletmek / Kapatmak İçin Tıklayın)</b></summary>

<br>

1. **Depoyu klonlayın:**
   ```bash
   git clone https://github.com/ibrahimhalilswe/diabetes-regresyon-projesi.git
   cd diabetes-regresyon-projesi
   ```

2. **Kütüphaneleri yükleyin:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Ana regresyon pipeline'ını çalıştırın:**
   ```bash
   python main.py
   ```

4. **(Opsiyonel) Bonus risk sınıflandırmasını çalıştırın:**
   ```bash
   python bonus_risk_classification.py
   ```

Tüm grafikler `outputs/charts/` (300 DPI PNG), tüm tablolar `outputs/reports/` (CSV/Markdown) altında oluşur.

</details>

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

<details>
<summary><b>🔬 Uygulanan Adımlar (Tıklayarak Açın)</b></summary>

<br>

1. **EDA** — korelasyon matrisi, hedef değişken dağılımı, IQR ile aykırı değer tespiti
2. **Özellik Mühendisliği** — `bmi_bp`, `bmi_s5`, `bmi_squared`, `age_bmi`, `s3_s5` etkileşim/polinom terimleri eklendi (10 → 15 özellik)
3. **Model Eğitimi** — 9 model, 3 kategoride; her regüle/kernel model için `GridSearchCV` (5-fold) ile hiperparametre optimizasyonu
4. **Kararlılık Analizi** — her model ayrıca 5-fold çapraz doğrulama ile test edilerek tek bir train/test bölünmesine bağımlılık riski azaltıldı
5. **Değerlendirme** — MAE, MSE, RMSE, R² (test seti) + CV R² (ortalama ± std)

</details>

---

## 📈 Grafik Analizleri ve Anlamları (Açılır Sekmeler)

Aşağıdaki başlıklara tıklayarak her bir grafiği ve ne anlama geldiğini detaylıca görüntüleyebilirsiniz:

<details>
<summary><b>📊 1. Korelasyon Isı Haritası (Correlation Heatmap)</b></summary>

<br>

![Korelasyon Haritası](outputs/charts/01_correlation_heatmap.png)

> **💡 Ne Anlama Geliyor?:** Özellikler arası ve özellik-hedef ilişkilerini gösterir. Hedef değişkenle en yüksek korelasyona sahip özellikler **bmi** (r≈0.59) ve **s5** (r≈0.57) olarak öne çıkmaktadır; **s3** ise en güçlü negatif ilişkiye (r≈-0.39) sahiptir.
</details>

<details>
<summary><b>📈 2. Hedef Değişken Dağılımı ve Risk Eşik Çizgisi</b></summary>

<br>

![Hedef Dağılımı](outputs/charts/02_target_distribution.png)

> **💡 Ne Anlama Geliyor?:** Hastaların diyabet ilerleme skorlarının dağılımını gösterir (25–346 aralığı, hafif sağa çarpık). Kırmızı kesikli çizgi, medyan değeri (140.5) üzerinden bonus risk sınıflandırmasında kullanılan **"Düşük Risk"** / **"Yüksek Risk"** eşiğini işaret eder.
</details>

<details>
<summary><b>📦 3. Aykırı Değer Kontrolü (Outlier Boxplot)</b></summary>

<br>

![Aykırı Değer Kontrolü](outputs/charts/03_outlier_boxplot.png)

> **💡 Ne Anlama Geliyor?:** IQR yöntemiyle her özellikteki aykırı gözlemleri gösterir. s6, s1, s2 ve s3'te sınırlı sayıda uç değer tespit edilmiş; bunlar klinik veri toplama hatası değil doğal fizyolojik varyasyon olarak değerlendirilip veri setinden çıkarılmamıştır.
</details>

<details>
<summary><b>🎯 4. Gerçek vs Tahmin — En İyi Model (Lasso)</b></summary>

<br>

![Gerçek vs Tahmin](outputs/charts/04_actual_vs_predicted_best_model.png)

> **💡 Ne Anlama Geliyor?:** Gerçek skorlar ile Lasso Regression'ın tahminlerini kıyaslar. Kırmızı çizgi ($y=x$) **mükemmel tahmini** temsil eder; noktalar bu çizgiye ne kadar yakınsa model o kadar az hata yapıyor demektir.
</details>

<details>
<summary><b>🏆 5. Regresyon Modelleri Metrik Kıyaslaması</b></summary>

<br>

![Metrik Kıyaslaması](outputs/charts/05_metrics_comparison.png)

> **💡 Ne Anlama Geliyor?:** Tüm modellerin RMSE (düşük istenir) ve R² Score (yüksek istenir) değerlerine göre sıralı karşılaştırmasıdır.
</details>

<details>
<summary><b>📉 6. 5-Fold Çapraz Doğrulama Kararlılık Analizi</b></summary>

<br>

![CV Skor Dağılımı](outputs/charts/06_cv_score_distribution.png)

> **💡 Ne Anlama Geliyor?:** Her modelin 5 farklı veri bölünmesindeki R² dağılımını gösterir. **Önemli bulgu:** SVR tek test bölünmesinde en iyi görünse de (R²=0.486), CV'de belirgin düşüş yaşar (0.431) — kısmi aşırı uyum işareti. Lasso ise hem yüksek hem de en istikrarlı CV R²'sine (0.482 ± 0.073) sahiptir, bu yüzden önerilen nihai modeldir.
</details>

<details>
<summary><b>🔲 7. Tüm Modeller İçin Gerçek vs Tahmin</b></summary>

<br>

![Tüm Modeller Gerçek vs Tahmin](outputs/charts/07_actual_vs_predicted_all_models.png)

> **💡 Ne Anlama Geliyor?:** Dokuz modelin tamamı için gerçek-tahmin serpilme grafiklerini yan yana sunar; modeller arası tahmin davranışı farklarını görsel olarak karşılaştırmayı sağlar.
</details>

<details>
<summary><b>📐 8. Artık (Residual) Analizi</b></summary>

<br>

![Artık Analizi](outputs/charts/08_residual_analysis.png)

> **💡 Ne Anlama Geliyor?:** Modelin hatalarının ($Hata = Gerçek - Tahmin$) sıfır etrafında tarafsız dağılıp dağılmadığını test eder. Çan eğrisine (normal dağılıma) yakın bir dağılım, modelin sistematik bir yanlılık taşımadığını gösterir.
</details>

<details>
<summary><b>🔍 9. Özellik Önem Düzeyleri (XGBoost)</b></summary>

<br>

![Özellik Önemleri](outputs/charts/09_feature_importance.png)

> **💡 Ne Anlama Geliyor?:** En iyi ağaç tabanlı modelin (XGBoost) tahminde en çok hangi özelliklere önem verdiğini sıralar. **bmi** ve özellik mühendisliğiyle türetilen **bmi_s5 / bmi_bp** en kritik faktörler arasındadır.
</details>

<details>
<summary><b>📋 10. (Bonus) Risk Sınıflandırması Karmaşıklık Matrisi</b></summary>

<br>

![Karmaşıklık Matrisi](outputs/charts/10_confusion_matrix.png)

> **💡 Ne Anlama Geliyor?:** En iyi sınıflandırıcının (Lojistik Regresyon) kaç "Düşük Risk" ve "Yüksek Risk" hastayı doğru bildiğini gösterir.
</details>

<details>
<summary><b>⚡ 11. (Bonus) ROC-AUC Performans Eğrileri</b></summary>

<br>

![ROC-AUC Eğrileri](outputs/charts/11_roc_auc_curves.png)

> **💡 Ne Anlama Geliyor?:** Sınıflandırıcıların sağlıklı ve yüksek riskli hastaları birbirinden ayırma gücünü ölçer. Eğri sol üst köşeye ne kadar yakınsa ($AUC \to 1.0$) ayırt etme başarısı o kadar yüksektir (Lojistik Regresyon: $AUC=0.821$).
</details>

---

## 🏆 Model Performans Tabloları

<details>
<summary><b>📊 1. Regresyon Modelleri Performans Tablosu (Tıklayarak Açın)</b></summary>

<br>

| Model | Kategori | MAE | RMSE | R² (Test) | CV R² (5-Fold, ort ± std) |
|---|---|:---:|:---:|:---:|:---:|
| SVR (RBF) | Kernel Tabanlı | 41.09 | **52.19** | **0.4858** | 0.4308 ± 0.0608 |
| **Lasso** | Regüle (L1) | 42.29 | 52.34 | 0.4830 | **0.4816 ± 0.0731** |
| XGBoost | Ağaç/Ensemble | 42.89 | 52.49 | 0.4800 | 0.4582 ± 0.0738 |
| Gradient Boosting | Ağaç/Ensemble | 43.14 | 52.64 | 0.4770 | 0.4558 ± 0.0758 |
| ElasticNet | Regüle (L1+L2) | 43.09 | 52.69 | 0.4761 | 0.4765 ± 0.0724 |
| Linear Regression (Baseline) | Baseline | 42.13 | 52.85 | 0.4729 | 0.4774 ± 0.0700 |
| Ridge | Regüle (L2) | 43.21 | 52.92 | 0.4714 | 0.4770 ± 0.0723 |
| Random Forest | Ağaç/Ensemble | 43.32 | 53.73 | 0.4551 | 0.4420 ± 0.0961 |
| Decision Tree | Ağaç (Tek) | 44.92 | 56.01 | 0.4078 | 0.3656 ± 0.1505 |

**Model seçimi notu:** Tek train/test bölünmesinde en düşük RMSE'ye SVR (RBF) sahip olsa da, 5-fold CV'de kararsız davranış sergilemektedir (bkz. grafik 6). **Lasso Regression**, hem yüksek hem de tutarlı CV performansı nedeniyle **önerilen nihai model** olarak belirlenmiştir.

</details>

<details>
<summary><b>📋 2. (Bonus) Risk Sınıflandırması Performans Tablosu (Tıklayarak Açın)</b></summary>

<br>

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|:---:|:---:|:---:|:---:|:---:|
| **Lojistik Regresyon** | **0.775** | **0.773** | 0.773 | **0.773** | **0.821** |
| Random Forest Sınıflandırıcı | 0.708 | 0.661 | **0.841** | 0.740 | 0.817 |
| XGBoost Sınıflandırıcı | 0.697 | 0.667 | 0.773 | 0.716 | 0.797 |

> Not: `regresyon.pdf` ödev tanımı bu projenin bir sınıflandırma ödevi **olmadığını** açıkça belirtir. Bu tablo asıl regresyon görevinin yerine geçmez; aynı verinin klinik karar desteği açısından ek bir kullanımını göstermek için eklenmiştir (hedef değişken medyan eşiğine göre Düşük/Yüksek Risk olarak ikiye ayrılmıştır).

</details>

---

## 🔍 Sonuç

En belirleyici klinik özellikler **BMI** ve **s5 (serum trigliserit)** olarak tespit edilmiştir. Regüle edilmiş doğrusal modeller (Lasso, ElasticNet), 442 gözlemlik küçük ve büyük ölçüde doğrusal yapıya sahip bu veri setinde, ağaç tabanlı modellere göre daha kararlı sonuçlar üretmiştir. Tüm modellerde RMSE'nin MAE'den belirgin şekilde yüksek olması, veri setindeki bazı aykırı gözlemlerin modelleri zorladığını göstermektedir.

---

### 👨‍💻 Hazırlayan
**İbrahim Halil Yılmaz** — NLK SOFT Yapay Zeka Staj Projesi, Ağustos 2026
