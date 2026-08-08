const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow,
  TableCell, WidthType, ShadingType, ImageRun, AlignmentType,
  Header, Footer, PageNumber, PageBreak,
} = require("docx");

const CHARTS = path.join(__dirname, "outputs", "charts");
const img = (name) => fs.readFileSync(path.join(CHARTS, name));
const PAGE_W = 12240, PAGE_H = 15840, MARGIN = 1080;
const CONTENT_W = PAGE_W - 2 * MARGIN; // 10080

function h1(text) {
  return new Paragraph({ text, heading: HeadingLevel.HEADING_1, spacing: { before: 320, after: 150 } });
}
function h2(text) {
  return new Paragraph({ text, heading: HeadingLevel.HEADING_2, spacing: { before: 260, after: 120 } });
}
function p(text, opts = {}) {
  return new Paragraph({ children: [new TextRun({ text, ...opts })], spacing: { after: 160 } });
}
function bullet(text) {
  return new Paragraph({ text, bullet: { level: 0 }, spacing: { after: 80 } });
}
function note(text) {
  return new Paragraph({
    spacing: { before: 80, after: 200 },
    indent: { left: 260 },
    border: { left: { style: "single", size: 16, color: "2E4057", space: 8 } },
    children: [new TextRun({ text, italics: true, size: 20, color: "444444" })],
  });
}
// docx-js ImageRun transformation.width/height are in PIXELS at 96 DPI.
// maxWidthDxa is in DXA (1440 per inch), so convert: px = dxa * (96 / 1440).
const DXA_TO_PX = 96 / 1440;

function image(name, widthPx, heightPx, maxWidthDxa) {
  const scale = maxWidthDxa / widthPx; // scale needed so the image's DXA width == maxWidthDxa
  const displayWidthPx = Math.round(widthPx * scale * DXA_TO_PX);
  const displayHeightPx = Math.round(heightPx * scale * DXA_TO_PX);
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { after: 200 },
    children: [
      new ImageRun({
        type: "png",
        data: img(name),
        transformation: { width: displayWidthPx, height: displayHeightPx },
      }),
    ],
  });
}
function caption(text) {
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { after: 260 },
    children: [new TextRun({ text, italics: true, size: 18, color: "555555" })],
  });
}
function pageBreak() {
  return new Paragraph({ children: [new PageBreak()] });
}

// ---------- Tablo yardimcilari ----------
function headerCell(text, w) {
  return new TableCell({
    width: { size: w, type: WidthType.DXA },
    shading: { type: ShadingType.CLEAR, fill: "2E4057" },
    children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text, bold: true, color: "FFFFFF", size: 18 })] })],
  });
}
function cell(text, w, opts = {}) {
  return new TableCell({
    width: { size: w, type: WidthType.DXA },
    shading: opts.fill ? { type: ShadingType.CLEAR, fill: opts.fill } : undefined,
    children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text, size: 18, ...opts })] })],
  });
}
function makeTable(headers, colWidths, rows, highlightRows = []) {
  return new Table({
    width: { size: colWidths.reduce((a, b) => a + b), type: WidthType.DXA },
    columnWidths: colWidths,
    rows: [
      new TableRow({ tableHeader: true, children: headers.map((hText, i) => headerCell(hText, colWidths[i])) }),
      ...rows.map((r, i) =>
        new TableRow({
          children: r.map((val, j) =>
            cell(val, colWidths[j], highlightRows.includes(i) ? { bold: true, fill: "E8F3EC", color: "1B7A3D" } : {})
          ),
        })
      ),
    ],
  });
}

// ---------- Regresyon sonuc verisi ----------
const regResults = [
  ["SVR (RBF)", "Kernel Tabanlı", "41.09", "52.19", "0.4858", "0.4308 ± 0.0608"],
  ["Lasso", "Regüle (L1)", "42.29", "52.34", "0.4830", "0.4816 ± 0.0731"],
  ["XGBoost", "Ağaç/Ensemble", "42.89", "52.49", "0.4800", "0.4582 ± 0.0738"],
  ["Gradient Boosting", "Ağaç/Ensemble", "43.14", "52.64", "0.4770", "0.4558 ± 0.0758"],
  ["ElasticNet", "Regüle (L1+L2)", "43.09", "52.69", "0.4761", "0.4765 ± 0.0724"],
  ["Linear Regression (Baseline)", "Baseline", "42.13", "52.85", "0.4729", "0.4774 ± 0.0700"],
  ["Ridge", "Regüle (L2)", "43.21", "52.92", "0.4714", "0.4770 ± 0.0723"],
  ["Random Forest", "Ağaç/Ensemble", "43.32", "53.73", "0.4551", "0.4420 ± 0.0961"],
  ["Decision Tree", "Ağaç (Tek)", "44.92", "56.01", "0.4078", "0.3656 ± 0.1505"],
];
const regHeaders = ["Model", "Kategori", "MAE", "RMSE", "R² (Test)", "CV R² (5-Fold, ort ± std)"];
const regColWidths = [2700, 1700, 1000, 1000, 1200, 2400];

const clsResults = [
  ["Lojistik Regresyon", "0.7753", "0.7727", "0.7727", "0.7727", "0.8207"],
  ["Random Forest Sınıflandırıcı", "0.7079", "0.6607", "0.8409", "0.7400", "0.8167"],
  ["XGBoost Sınıflandırıcı", "0.6966", "0.6667", "0.7727", "0.7158", "0.7970"],
];
const clsHeaders = ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"];
const clsColWidths = [3000, 1300, 1300, 1300, 1300, 1400];

const doc = new Document({
  sections: [
    {
      properties: {
        page: {
          size: { width: PAGE_W, height: PAGE_H },
          margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN },
        },
      },
      headers: {
        default: new Header({
          children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ text: "Diyabet İlerleme Tahmini – Regresyon Projesi", size: 16, color: "888888" })] })],
        }),
      },
      footers: {
        default: new Footer({
          children: [new Paragraph({
            alignment: AlignmentType.CENTER,
            children: [new TextRun({ children: [PageNumber.CURRENT], size: 16, color: "888888" })],
          })],
        }),
      },
      children: [
        new Paragraph({
          alignment: AlignmentType.CENTER,
          spacing: { after: 60 },
          children: [new TextRun({ text: "Yapay Zeka Staj Projesi", bold: true, size: 22, color: "2E4057" })],
        }),
        new Paragraph({
          alignment: AlignmentType.CENTER,
          spacing: { after: 40 },
          children: [new TextRun({ text: "Regresyon ile Diyabet İlerleme Tahmini", bold: true, size: 40, color: "1B2A4A" })],
        }),
        new Paragraph({
          alignment: AlignmentType.CENTER,
          spacing: { after: 500 },
          children: [new TextRun({ text: "İbrahim Halil Yılmaz  •  8 Ağustos 2026  •  NLK SOFT", size: 20, color: "666666" })],
        }),

        h1("1. Proje Amacı ve Tanımı"),
        p("Bu projede, klinik ve demografik veriler kullanılarak hastaların diyabet ilerleme skorunu (hedef değişken) tahmin eden bir regresyon modeli geliştirilmiştir. Gerçek dünya verilerinde sıkça karşılaşılan eksik veri, aykırı değer ve özellik mühendisliği adımları uygulanmış; 9 farklı regresyon algoritması (3 kategoride) eğitilerek hem test seti performansı hem de 5-fold çapraz doğrulama ile kararlılığı karşılaştırılmıştır."),

        h1("2. Veri Seti"),
        p("Proje kapsamında scikit-learn kütüphanesinde yerleşik olarak bulunan klasik Diabetes Dataset (sklearn.datasets.load_diabetes) kullanılmıştır. Veri seti 442 hasta gözlemi ve 10 açıklayıcı değişken içermektedir:"),
        bullet("age, sex: Yaş ve cinsiyet"),
        bullet("bmi: Vücut kitle indeksi"),
        bullet("bp: Ortalama kan basıncı"),
        bullet("s1–s6: Altı farklı kan serumu ölçümü (kolesterol, LDL, HDL, TCH, LTG, GLU)"),
        bullet("target: Hastalığın başlangıcından bir yıl sonraki hastalık ilerlemesinin nicel ölçümü (sürekli, regresyon hedefi)"),
        p("Not: sklearn'deki bu veri seti dağıtım öncesinde ortalama-çıkarma ve ölçek normalizasyonu (mean-centered, unit-variance scaled) uygulanmış şekilde gelir; bu nedenle ham özellik değerleri küçük ondalıklı sayılar olarak görünmektedir."),

        h1("3. Veri Ön İnceleme (EDA)"),
        h2("3.1 Eksik Değer ve Tekrar Kontrolü"),
        p("Veri setinde hiçbir sütunda eksik (null) değer ve hiçbir tekrarlanan (duplicate) satır bulunmamaktadır. Bu nedenle eksik veri doldurma (imputation) adımına gerek kalmamıştır."),

        h2("3.2 Hedef Değişken Dağılımı"),
        image("02_target_distribution.png", 2075, 1422, 5200),
        caption("Şekil 1 — Hedef değişkenin dağılımı. Değerler 25–346 aralığında, hafif sağa çarpık. Kırmızı kesikli çizgi, bonus risk sınıflandırmasında kullanılan medyan eşiği (140.5) gösterir."),

        h2("3.3 Aykırı Değer (Outlier) Kontrolü — IQR Yöntemi"),
        image("03_outlier_boxplot.png", 3240, 1632, CONTENT_W),
        caption("Şekil 2 — Özelliklere ait kutu grafikleri. IQR yöntemiyle s6 (9), s1 (8), s2 ve s3'te (7'şer) sınırlı sayıda aykırı gözlem tespit edilmiştir (ayrıntılı sayılar outputs/reports/outlier_report.csv dosyasındadır); bunlar klinik veri toplama hatası değil doğal fizyolojik varyasyon olarak değerlendirilip veri setinden çıkarılmamıştır."),

        h2("3.4 Korelasyon Analizi"),
        image("01_correlation_heatmap.png", 2552, 2249, 6400),
        caption("Şekil 3 — Özellik mühendisliği sonrası korelasyon matrisi. Hedef değişkenle en yüksek korelasyona sahip özellikler bmi (r≈0.59) ve s5 (r≈0.57) olarak öne çıkmaktadır; s3 ise en güçlü negatif ilişkiye (r≈-0.39) sahiptir."),

        pageBreak(),

        h1("4. Özellik Mühendisliği (Feature Engineering)"),
        p("Korelasyon analizinde öne çıkan bmi, bp ve s5 değişkenlerine dayanarak, modelin doğrusal olmayan ve çapraz etkileri yakalayabilmesi için 5 yeni özellik türetilmiştir (10 → 15 özellik):"),
        bullet("bmi_bp = bmi × bp — metabolik yük göstergesi"),
        bullet("bmi_s5 = bmi × s5 — en güçlü iki biyobelirtecin etkileşimi"),
        bullet("bmi_squared = bmi² — BMI'nin doğrusal olmayan etkisi"),
        bullet("age_bmi = age × bmi — yaşa bağlı BMI etkisi"),
        bullet("s3_s5 = s3 × s5 — HDL-trigliserit etkileşimi"),

        h1("5. Metodoloji"),
        p("Veri seti %80 eğitim / %20 test olarak ayrılmıştır (random_state=42). Regüle ve kernel tabanlı modeller için StandardScaler ile özellik ölçeklendirmesi uygulanmıştır. Aşağıdaki 9 model, 3 kategoride eğitilmiş; her model için hiperparametreler GridSearchCV (5-fold, R² skorlama) ile optimize edilmiştir:"),
        bullet("Kategori 1 — Regüle Doğrusal Modeller: Ridge (L2), Lasso (L1), ElasticNet (L1+L2)"),
        bullet("Kategori 2 — Kernel Tabanlı: SVR (RBF çekirdeği)"),
        bullet("Kategori 3 — Ağaç Tabanlı & Ensemble: Decision Tree, Random Forest, Gradient Boosting, XGBoost"),
        bullet("Baseline: Linear Regression"),
        p("Ayrıca her modelin tek bir train/test bölünmesine ne kadar bağımlı olduğunu ölçmek için 5-fold çapraz doğrulama (K-Fold, shuffle=True) uygulanmış ve R² skorunun ortalaması ile standart sapması raporlanmıştır. Değerlendirme metrikleri: MAE, MSE, RMSE ve R², sklearn.metrics modülünden hesaplanmıştır."),

        h1("6. Sonuçlar"),
        h2("6.1 Model Karşılaştırma Tablosu (RMSE artan sırada)"),
        makeTable(regHeaders, regColWidths, regResults, [0, 1]),
        new Paragraph({ text: "", spacing: { after: 200 } }),

        image("05_metrics_comparison.png", 4456, 1621, CONTENT_W),
        caption("Şekil 4 — Tüm modellerin RMSE ve R² skorlarına göre karşılaştırması (test seti)."),

        h2("6.2 Kararlılık (Stabilite) Analizi — 5-Fold Çapraz Doğrulama"),
        image("06_cv_score_distribution.png", 3257, 1771, CONTENT_W),
        caption("Şekil 5 — Her modelin 5 farklı fold üzerindeki R² dağılımı. Kutunun küçüklüğü, modelin farklı veri bölünmelerinde ne kadar tutarlı sonuç verdiğini gösterir."),
        note("Önemli bulgu: Tek train/test bölünmesinde en düşük RMSE'ye SVR (RBF) sahiptir (R²=0.4858). Ancak 5-fold CV'de SVR'nin ortalama R²'si belirgin şekilde düşmektedir (0.4308 ± 0.0608) — bu, SVR'nin bu özel test bölünmesine kısmen aşırı uyum sağladığına (overfitting) işaret eder. Buna karşın Lasso Regression hem yüksek test R²'sine (0.4830) hem de en yüksek ve en istikrarlı CV R²'sine (0.4816 ± 0.0731) sahiptir. Bu nedenle raporun geri kalanında Lasso Regression, önerilen nihai model olarak ele alınmaktadır."),

        h2("6.3 Gerçek Değer vs Tahmin Analizi — Lasso Regression"),
        image("04_actual_vs_predicted_best_model.png", 1868, 1884, 5200),
        caption("Şekil 6 — Lasso Regression için gerçek ve tahmin edilen değerlerin serpilme grafiği. Kırmızı kesikli çizgi mükemmel tahmini (y=x) temsil eder."),

        image("07_actual_vs_predicted_all_models.png", 4458, 4452, 7200),
        caption("Şekil 7 — Dokuz modelin tamamı için gerçek vs tahmin karşılaştırması."),

        pageBreak(),

        h2("6.4 Artık (Residual) Analizi"),
        image("08_residual_analysis.png", 3858, 1452, CONTENT_W),
        caption("Şekil 8 — Lasso modelinin artıkları (gerçek - tahmin). Artıkların sıfır etrafında rastgele dağılması ve çan eğrisine yakın bir dağılım göstermesi, modelin sistematik bir yanlılık taşımadığını doğrulamaktadır."),

        h2("6.5 Özellik Önem Düzeyleri (En İyi Ağaç Tabanlı Model: XGBoost)"),
        image("09_feature_importance.png", 2227, 1589, 5800),
        caption("Şekil 9 — XGBoost modeline göre özelliklerin göreli önem düzeyleri. bmi ve türetilmiş bmi_s5 / bmi_bp özellikleri en belirleyici faktörler arasında yer almaktadır — bu da Bölüm 4'teki özellik mühendisliği adımının modele katkı sağladığını göstermektedir."),

        h1("7. Yorum ve Değerlendirme"),
        p("Dokuz model arasındaki test R² farkı oldukça küçüktür (Decision Tree hariç, 0.45–0.49 aralığında); bu, veri setinin büyük ölçüde doğrusal bir yapıya sahip olduğunu ve karmaşık ağaç tabanlı modellerin bu küçük (442 gözlem) veri setinde belirgin bir avantaj sağlamadığını göstermektedir. Tek karar ağacı (Decision Tree) belirgin şekilde daha kötü performans göstererek (R²=0.4078) aşırı öğrenmeye yatkınlığını doğrulamıştır."),
        p("MAE (≈41–45) ile RMSE (≈52–56) arasındaki tutarlı fark, tüm modellerin veri setindeki bazı aykırı gözlemlerde daha büyük hatalar yaptığına işaret etmektedir; bu, Bölüm 3.3'teki aykırı değer bulgularıyla örtüşmektedir."),
        p("R² skorunun (~0.48) 1'e yakın olmaması, sadece 10-15 özellik ile hastalık ilerlemesinin yaklaşık %52'sinin açıklanamayan varyans olarak kaldığını göstermektedir. Bu, gerçek dünya tıbbi verilerinde beklenen bir durumdur; hastalık ilerlemesi genetik, çevresel ve klinik pek çok faktörden etkilenir."),

        h1("8. Bonus: Risk Sınıflandırması (İsteğe Bağlı Ek Çalışma)"),
        note("Not: regresyon.pdf ödev tanımı bu projenin bir sınıflandırma ödevi OLMADIĞINI açıkça belirtmektedir. Bu bölüm asıl regresyon görevinin yerine geçmez; sadece aynı verinin klinik karar desteği açısından nasıl kullanılabileceğini göstermek amacıyla eklenmiş, tamamen ek bir analizdir."),
        p("Hedef değişkenin medyan değeri (140.5) eşik alınarak hastalar 'Düşük Risk' / 'Yüksek Risk' olarak 2 sınıfa ayrılmış; Lojistik Regresyon, Random Forest ve XGBoost sınıflandırıcıları Accuracy, Precision, Recall, F1 ve ROC-AUC metrikleriyle karşılaştırılmıştır:"),
        makeTable(clsHeaders, clsColWidths, clsResults, [0]),
        new Paragraph({ text: "", spacing: { after: 200 } }),

        image("10_confusion_matrix.png", 1442, 1422, 4200),
        caption("Şekil 10 — En iyi sınıflandırıcı (Lojistik Regresyon) için karmaşıklık matrisi."),

        image("11_roc_auc_curves.png", 1855, 1769, 5000),
        caption("Şekil 11 — Üç sınıflandırıcının ROC-AUC eğrileri. Lojistik Regresyon en yüksek ayırt etme gücüne (AUC=0.821) sahiptir."),

        h1("9. Sonuç"),
        p("Bu çalışmada diyabet ilerleme skorunu tahmin etmek için 9 farklı regresyon modeli (3 kategoride) eğitilmiş, MAE/MSE/RMSE/R² metrikleri ve 5-fold çapraz doğrulama ile karşılaştırılmıştır. Tek test bölünmesinde en iyi sonucu SVR (RBF) verse de, çapraz doğrulama kararlılık analizi Lasso Regression'ı hem yüksek hem de tutarlı performansı nedeniyle önerilen nihai model olarak öne çıkarmıştır (R²=0.4830, CV R²=0.4816±0.0731). BMI ve serum trigliserit (s5) değişkenleri, hem korelasyon analizinde hem de özellik önem grafiklerinde en belirleyici klinik faktörler olarak doğrulanmıştır."),
        p("İleride model performansını artırmak için daha geniş bir veri seti, polinomsal özelliklerin genişletilmesi veya derin öğrenme tabanlı yaklaşımlar (ör. TabNet) denenebilir."),

        h1("10. Proje Yapısı ve Kullanılan Kütüphaneler"),
        p("Proje modüler bir yapıda geliştirilmiştir: src/data_loader.py (veri yükleme, kalite kontrolleri), src/feature_engineering.py (özellik türetme), src/models.py (model kayıt defteri), src/evaluation.py (metrik ve CV hesaplama), src/visualization.py (tüm grafikler). Ana pipeline main.py ile, bonus sınıflandırma bonus_risk_classification.py ile çalıştırılır."),
        p("Kullanılan kütüphaneler: pandas & numpy (veri işleme), scikit-learn (modelleme, metrikler, GridSearchCV), xgboost (Gradient Boosting varyantı), matplotlib & seaborn (300 DPI görselleştirme). Ayrıntılı kurulum ve çalıştırma talimatları README.md dosyasındadır."),
      ],
    },
  ],
});

Packer.toBuffer(doc).then((buffer) => {
  fs.writeFileSync(path.join(__dirname, "Diyabet_Regresyon_Raporu.docx"), buffer);
  console.log("Rapor oluşturuldu.");
});
