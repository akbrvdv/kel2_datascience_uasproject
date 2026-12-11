## INFORMASI PROYEK

**Judul Proyek:** Deteksi Dini Risiko Kecemasan Sedang–Berat pada Gamer Online Berdasarkan Pola Bermain dan Faktor Psikologis Menggunakan Pendekatan Multi-Model (Logistic Regression, Random Forest, dan ResNet)

**Kelompok / Kelas:** Kelompok 2 / TRPL 5B  
**Nama Mahasiswa:**  
1. Mohammad Hanif Huda A (NIM: 244311049)  
2. Muhammad Akbar Fadilah (NIM: 244311051)  

**Program Studi:** Teknologi Rekayasa Perangkat Lunak (TRPL)
**Mata Kuliah:** Data Science  
**Dosen Pengampu:** Gus Nanang Syaifuddiin, S.Kom., M.Kom.  
**Tahun Akademik:** 2026/2027, Semester Gasal (Semester 5)  
**Link GitHub Repository:** https://github.com/akbrvdv/kel2_datascience_uasproject  
**Link Video Pembahasan:** https://drive.google.com/drive/folders/1QfSeahSOzQazjdMNrzc7hcwQAUUGEX9m?usp=drive_link  
**SDG yang Dipilih:** SDG 3 – Kehidupan Sehat dan Sejahtera (Good Health and Well-being)  
**Target SDG yang Relevan:** Target 3.4 – Mengurangi sepertiga dari kematian dini akibat penyakit tidak menular melalui pencegahan dan pengobatan, serta meningkatkan kesehatan mental dan kesejahteraan.

---

## 0. KERANGKA ML LIFECYCLE (L-M-O-P)

Laporan ini disusun mengikuti **ML Lifecycle** yang terdiri dari empat tahap berulang (iteratif):

| Tahap | Singkatan | Inti Pertanyaan | Bagian Laporan |
|---|---|---|---|
| **Learning Problem** | **L** | Apa target, objective, dan datanya? | Bab 2, 3, 4, 5 |
| **Model Design** | **M** | Model family/arsitektur apa, hypothesis space, dan inductive bias/asumsi apa? | Bab 6 (6.x.1 – 6.x.3) |
| **Optimization** | **O** | Bagaimana model dilatih: loss, optimizer, tuning, regularisasi, konvergensi? | Bab 6 (6.x.4 – 6.x.6) |
| **Predict & Evaluate** | **P** | Seberapa baik prediksi model berdasarkan metrik evaluasi? | Bab 7 |

```
   L (Learning Problem) ──► M (Model Design) ──► O (Optimization) ──► P (Predict & Evaluate)
          ▲                                                                   │
          └─────────────── iterasi / perbaikan berdasarkan hasil evaluasi ────┘
```

**Catatan:** Setiap bagian diberi label **[L]**, **[M]**, **[O]**, atau **[P]**. Keterkaitan antartahap dijelaskan secara transparan, khususnya bagaimana hasil evaluasi **[P]** memberikan umpan balik perbaikan pada tahap formulasi data **[L]**, arsitektur model **[M]**, dan optimasi **[O]** (Bab 7.5).

---

## 1. LEARNING OUTCOMES

Pada proyek ini, mahasiswa diharapkan dapat:
1. **[L]** Mengidentifikasi masalah nyata dari **ide sendiri** yang selaras dengan salah satu tujuan **SDGs** ([Agenda 2030 – sdgs.un.org/2030agenda](https://sdgs.un.org/2030agenda)), lalu merumuskan *problem statement* (target, objective, data) secara jelas.
2. **[L]** Melakukan analisis dan eksplorasi data (EDA) secara komprehensif.
3. **[L]** Melakukan *data preparation* yang sesuai dengan karakteristik dataset tanpa terjadi kebocoran informasi (*data leakage*).
4. **[M]** Merancang tiga model machine learning dengan justifikasi *hypothesis space* dan *inductive bias* (**WAJIB**):
   - Model baseline: **Logistic Regression**
   - Model machine learning / advanced: **Random Forest Classifier**
   - Model deep learning: **ResNet (Residual Neural Network for Tabular Data)**
5. **[O]** Mengoptimasi model secara sistematis (loss function, optimizer, hyperparameter tuning, penanganan *class imbalance*, dan regularisasi).
6. **[P]** Menggunakan metrik evaluasi yang relevan dengan jenis tugas ML (terutama metrik yang sensitif terhadap ketimpangan kelas seperti Macro-F1, Recall, ROC-AUC, dan PR-AUC) dan menganalisis hasilnya secara kritis.
7. Melaporkan hasil eksperimen secara ilmiah dan sistematis.
8. Mengunggah seluruh kode proyek ke GitHub secara terstruktur (**WAJIB**).
9. Menerapkan prinsip *software engineering* dan reproduktibilitas dalam pengembangan proyek data science.

---

## 2. PROJECT OVERVIEW  **[L]**

### 2.1 Latar Belakang

Permainan daring (*online gaming*) telah bertransformasi menjadi salah satu media hiburan harian, interaksi sosial, dan sarana rekreasi paling masif di era digital. Meskipun aktivitas bermain game dapat memberikan stimulasi kognitif dan relaksasi, keterlibatan waktu yang berlebihan dan kompulsi bermain yang tidak terkendali memiliki konsekuensi psikologis yang signifikan. Pada tahun 2018, *World Health Organization* (WHO) secara resmi mengukuhkan *Gaming Disorder* sebagai salah satu kategori gangguan psikiatri dalam *International Classification of Diseases 11th Revision* (ICD-11). Berbagai kajian epidemiologis dan klinis membuktikan bahwa fenomena ketergantungan game online berbanding lurus dengan peningkatan prevalensi stres emosional dan gangguan kecemasan umum (*Generalized Anxiety Disorder*) (Latubessy et al., 2024; Latubessy et al., 2025).

Dalam protokol klinis baku, evaluasi tingkat keparahan kecemasan umum diukur menggunakan kuesioner terstandarisasi *Generalized Anxiety Disorder-7* (GAD-7) dengan rentang skor 0–21 (Spitzer et al., 2006). Skor GAD-7 ≥ 10 menetapkan ambang batas klinis (*clinical cut-off*) yang mengindikasikan bahwa responden mengalami risiko kecemasan tingkat sedang hingga berat (*moderate-to-severe anxiety*), sebuah kondisi yang memerlukan evaluasi atau intervensi medis profesional. Kendala utamanya adalah asesmen konvensional melalui kuesioner mandiri yang panjang membutuhkan kesadaran, waktu, dan kepatuhan aktif dari responden. Banyak pemain game cenderung enggan atau tidak menyadari bahwa kebiasaan bermain mereka mencerminkan eskapisme terhadap kecemasan yang mendasari, sehingga intervensi medis kerap terlambat dilakukan. Oleh karena itu, pengembangan instrumen penapisan dini (*early screening tool*) berbasis kecerdasan buatan (*Machine Learning*) yang memanfaatkan data kebiasaan bermain (*gaming patterns*) serta indikator psikologis ringkas menjadi kebutuhan mendesak.

Penelitian komparasi model klasifikasi pada domain kesehatan mental gamer sebelumnya telah dilakukan oleh Karthik & Ashokkumar (2023) yang membandingkan performa *Recurrent Neural Network* (RNN) dengan pohon keputusan *J48* pada data remaja gamer, di mana arsitektur neural terbukti lebih adaptif terhadap pola data yang kompleks. Selanjutnya, Latubessy et al. (2024, 2025) mengembangkan model *Fine-Tuned Attribute Weighted Naïve Bayes* (FTAWNB) pada dataset *Online Gaming Anxiety Data* di Kaggle dan melaporkan capaian akurasi tinggi. Namun, evaluasi kritis menunjukkan adanya risiko kebocoran label (*label leakage*) apabila butir pertanyaan GAD diikutsertakan sebagai fitur input prediksi, serta tingginya sensitivitas model Naïve Bayes terhadap nilai pencilan (*outliers*) pada jam bermain mingguan.

Guna mengatasi celah penelitian tersebut, proyek ini merancang pendekatan deteksi dini yang **bebas dari kebocoran label (*leakage-free*)** dengan mengeluarkan seluruh butir kuesioner GAD (`GAD1`–`GAD7`) dan total skor GAD dari matriks fitur masukan. Model hanya dilatih menggunakan kombinasi atribut pola bermain (jam bermain, platform, preferensi game, gaya bermain), demografi, serta instrumen psikologis eksternal seperti kepuasan hidup (*Satisfaction with Life* / SWL), fobia sosial (*Social Phobia Inventory* / SPIN), dan narsisisme. 

Secara metodologis, penelitian ini membandingkan tiga paradigma pemodelan dengan karakteristik *inductive bias* yang berbeda:
1. **Model Baseline**: **Logistic Regression** sebagai tolok ukur linear parametrik dasar.
2. **Model Advanced ML**: **Random Forest Classifier** sebagai representasi *ensemble* pohon non-linear yang tangguh terhadap pencilan dan interaksi fitur tabular.
3. **Model Deep Learning**: **ResNet (Residual Neural Network for Tabular Data)** untuk menguji efektivitas koneksi lewati (*residual skip connections*) dalam mengekstraksi representasi fitur laten non-linear bertingkat tanpa mengalami degradasi gradien (Gorishniy et al., 2021; He et al., 2016).

Implementasi proyek ini diharapkan dapat menyediakan instrumen penapisan non-invasif yang akurat sekaligus berkontribusi langsung pada agenda pembangunan berkelanjutan **SDG 3 Target 3.4** dalam mempromosikan kesehatan mental generasi muda.

### 2.2 Keterkaitan dengan SDGs (WAJIB)

Ide proyek dirumuskan oleh mahasiswa secara mandiri dan selaras dengan Tujuan Pembangunan Berkelanjutan (Sustainable Development Goals / SDGs) ke-3, khususnya Target 3.4. Rincian keterkaitan masalah, peran model, dan pertimbangan etika disajikan pada Tabel 2.1:

#### Tabel 2.1: Matriks Keterkaitan Proyek dengan Sustainable Development Goals (SDG 3)

| Komponen | Pertanyaan Panduan | Jawaban Anda |
|---|---|---|
| **SDG yang Dipilih** | Goal nomor berapa dan apa namanya? | **SDG 3: Kehidupan Sehat dan Sejahtera (*Good Health and Well-being*)** |
| **Target SDG** | Target mana yang paling relevan? | **Target 3.4**: Pada tahun 2030, mengurangi sepertiga dari kematian dini akibat penyakit tidak menular melalui pencegahan dan pengobatan, serta meningkatkan kesehatan mental dan kesejahteraan. |
| **Masalah Nyata** | Masalah konkret apa yang diangkat? Siapa yang terdampak? | Tingginya prevalensi kecemasan (*anxiety*) dan isolasi sosial pada komunitas pemain game online (*online gamers*) yang kerap terabaikan karena stigma sosial atau keengganan mengisi instrumen psikologis mandiri yang panjang. Dampak dirasakan langsung oleh remaja dan dewasa muda berupa penurunan kualitas hidup dan produktivitas. |
| **Peran ML** | Mengapa ML/DL cocok? Apa keputusan atau proses yang dibantu? | ML dan Deep Learning mampu mengenali interaksi non-linear yang kompleks antara kebiasaan bermain (durasi, genre, gaya bermain), profil demografi, dan indikator psikologis pendukung secara cepat dan non-invasif. Model berfungsi sebagai *triage tool* (penapisan awal) otomatis untuk mendeteksi individu yang berada pada ambang risiko kecemasan sedang–berat. |
| **Indikator Kontribusi** | Bagaimana hasil model berkontribusi pada target SDG? | Menyediakan sistem penapisan dini yang terukur dengan metrik objektif (Macro-F1 ≥ 0,65, Recall ≥ 0,70, ROC-AUC ≥ 0,78) yang dapat diintegrasikan sebagai modul edukasi/peringatan dini (*self-monitoring*) pada platform gaming atau komunitas digital guna mendorong akses konsultasi psikologis lebih awal. |
| **Pertimbangan Etika** | Risiko bias, privasi, atau dampak salah prediksi? | 1. **Bukan Alat Diagnosis Klinis**: Model berstatus murni sebagai penapis awal (*screening*); diagnosis medis resmi mutlak merupakan wewenang psikolog/psikiater berlisensi.<br>2. **Privasi & Kerahasiaan Data**: Menggunakan dataset terbuka yang telah teranonimkan penuh (bebas dari informasi pribadi/PII).<br>3. **Potensi Bias Sampel**: Dataset didominasi responden pria, penggemar *League of Legends*, platform PC, dan wilayah Barat; generalisasi untuk populasi lokal perlu dilakukan secara hati-hati.<br>4. **Integritas Metodologi**: Seluruh pertanyaan GAD (`GAD1`–`GAD7` dan total skor `GAD_T`) dihapus dari set fitur masukan untuk mencegah *data leakage*. |

**Sumber Ide:**  
Ide proyek muncul dari keprihatinan atas krisis kesehatan mental di kalangan generasi muda yang intens beraktivitas di dunia digital dan game daring, pengakuan resmi WHO mengenai *Gaming Disorder* dalam ICD-11, serta tersedianya dataset terbuka *Online Gaming Anxiety Data* di Kaggle yang kaya akan instrumen psikometrik tervalidasi.

### 2.3 Ringkasan Alur Lifecycle Proyek

Proyek ini dilaksanakan mengikuti siklus iteratif **L-M-O-P** secara disiplin dan terstruktur:
Pada tahap **Learning Problem [L]**, permasalahan dirumuskan sebagai tugas *supervised binary classification* untuk memprediksi risiko kecemasan sedang–berat (skor GAD-7 ≥ 10) menggunakan 13.050 data gamer online yang terbebas dari *label leakage* dan selaras dengan target SDG 3.4. Pada tahap **Model Design [M]**, dirancang tiga arsitektur dengan *hypothesis space* dan *inductive bias* yang kontras: **Logistic Regression** sebagai *baseline* linear parametrik, **Random Forest** sebagai *advanced machine learning* berbasis *ensemble* pohon keputusan non-linear, dan **ResNet (Tabular ResNet)** sebagai model *deep learning* yang mengintegrasikan *residual skip connections*. Pada tahap **Optimization [O]**, seluruh prosedur pra-pemrosesan (penanganan pencilan jam bermain < 84 jam/minggu, *one-hot encoding*, imputasi median, dan *robust scaling*) diisolasi ke dalam *pipeline* validasi silang (*Stratified 5-Fold CV*), disertai penerapan pembobotan kelas (*class weighting*) untuk mengatasi ketimpangan kelas target (≈ 17,5% positif), serta optimasi *learning rate* dan *weight decay*. Pada tahap **Predict & Evaluate [P]**, performa akhir diuji pada *hold-out test set* (20%) terpisah menggunakan metrik Macro-F1, Recall kelas risiko tinggi, ROC-AUC, dan PR-AUC, di mana hasil evaluasi dianalisis untuk memberikan umpan balik perbaikan kembali pada tahap **[L]**, **[M]**, atau **[O]** bila terindikasi *generalization gap*.

---

## 3. BUSINESS UNDERSTANDING / PROBLEM UNDERSTANDING  **[L]**

### 3.1 Problem Statements

Berdasarkan latar belakang di atas, rumusan masalah dalam proyek ini adalah:
1. **Pencegahan Kebocoran Label (*Label Leakage*)**: Bagaimana merumuskan tugas klasifikasi risiko kecemasan sedang–berat (skor GAD-7 ≥ 10) pada pemain game online secara objektif tanpa melibatkan satu pun butir pertanyaan diagnosis GAD sebagai fitur masukan?
2. **Penanganan Karakteristik Data Tabular Kompleks**: Bagaimana menangani ketimpangan kelas target (*class imbalance* dengan rasio ≈ 17,5% kelas minoritas positif) serta keberadaan pencilan (*outliers*) pada fitur jam bermain agar model tidak mengalami bias terhadap kelas mayoritas?
3. **Komparasi Paradigma Tiga Model**: Seberapa besar peningkatan performa klasifikasi yang dapat dicapai saat beralih dari model linear sederhana (**Logistic Regression**), ke model ensemble non-linear berbasis pohon (**Random Forest**), hingga ke model *deep learning* dengan koneksi residual (**ResNet**)?
4. **Interpretasi Determinan Risiko Kecemasan**: Fitur apa saja di antara pola kebiasaan bermain, profil demografi, dan skala psikologis eksternal (kepuasan hidup SWL dan fobia sosial SPIN) yang memberikan kontribusi paling signifikan (*feature importance*) terhadap prediksi risiko kecemasan?

### 3.2 Formulasi Learning Problem (WAJIB)

Formulasi teknis permasalahan pembelajaran mesin disajikan pada Tabel 3.1:

#### Tabel 3.1: Formulasi Teknis Learning Problem

| Komponen | Pertanyaan Panduan | Formulasi Proyek Anda |
|---|---|---|
| **Target** | Apa yang diprediksi? Jenis tugas (klasifikasi biner/multikelas, regresi, forecasting, dll.)? | **Status Risiko Kecemasan Sedang–Berat (`risiko_tinggi`)**: Nilai biner `y ∈ {0, 1}`, di mana `y = 1` jika total skor GAD-7 ≥ 10 (risiko kecemasan sedang hingga berat), dan `y = 0` jika total skor GAD-7 < 10 (tingkat kecemasan minimal hingga ringan).<br>**Jenis Tugas:** *Supervised Binary Classification*. |
| **Objective** | Apa yang dioptimalkan/diminimalkan secara matematis? Metrik keberhasilan utama? | **Fungsi Objektif Matematis:** Meminimalkan fungsi rugi *Weighted Binary Cross-Entropy* (pada Logistic Regression dan ResNet) serta meminimalkan *Weighted Gini Impurity* (pada Random Forest) dengan penalti kesalahan lebih besar pada kelas minoritas positif.<br>`L_WCE = -1/N × Σ [w₁·yᵢ·log(ŷᵢ) + w₀·(1 - yᵢ)·log(1 - ŷᵢ)]`<br>**Metrik Keberhasilan Utama:** Macro-F1 Score ≥ 0,65, Recall Kelas Risiko Tinggi (`y = 1`) ≥ 0,70, dan ROC-AUC ≥ 0,78 pada data uji (*test set*). |
| **Data** | Sumber, ukuran, jenis, dan asumsi tentang data? | **Sumber:** Dataset sekunder publik *Online Gaming Anxiety Data* (Kaggle) oleh Divyansh22.<br>**Ukuran:** 13.464 baris sampel × 55 fitur awal, tersaring menjadi 13.050 responden berstatus `accept == 'Accept'`.<br>**Jenis Data:** Tabular heterogen (fitur numerik kontinu, diskrit, dan kategorikal multikelas).<br>**Asumsi Data:** Sampel diasumsikan independen dan berdistribusi identik (*independent and identically distributed* / i.i.d.) di antara responden berkategori valid. Distribusi kelas target tidak seimbang (≈ 17,5% positif, ≈ 82,5% negatif). Seluruh fitur diagnosis GAD dieliminasi guna menjamin integritas prediksi (*leakage-free*). Partisi data menggunakan *Stratified Train-Test Split* (80:20). |

### 3.3 Goals

Tujuan spesifik dan terukur dari proyek ini adalah:
1. **Membangun Model Klasifikasi Berkinerja Tinggi**: Mengembangkan sistem klasifikasi biner yang mampu mendeteksi risiko kecemasan sedang–berat dengan capaian metrik pengujian pada *hold-out test set* berupa **Macro-F1 ≥ 0,65**, **Recall kelas risiko tinggi ≥ 0,70**, dan **ROC-AUC ≥ 0,78**.
2. **Mengevaluasi Komparasi Tiga Paradigma Pemodelan**: Mengukur dan membandingkan secara ilmiah performa tiga pendekatan model:
   - **Model 1 (Baseline)**: Logistic Regression dengan pembobotan kelas.
   - **Model 2 (Advanced ML)**: Random Forest Classifier dengan *hyperparameter tuning*.
   - **Model 3 (Deep Learning)**: ResNet (Residual Neural Network for Tabular Data) dengan *batch normalization* dan *skip connections*.
3. **Menganalisis Kontribusi dan Atribusi Fitur**: Mengidentifikasi 5 fitur teratas (*Top-5 features*) yang paling berpengaruh terhadap kecenderungan kecemasan menggunakan analisis *Feature Importance* (Gini importance) dan interpretasi model, guna membuktikan sejauh mana faktor psikologis eksternal mendominasi pola jam bermain murni.
4. **Mendukung Target SDG 3.4 Secara Terukur**: Menghasilkan prototipe penapisan awal (*screening tool*) yang objektif, transparan, dan *reproducible* untuk membantu deteksi dini masalah kesehatan mental pada komunitas gamer sebelum berkembang menjadi gangguan klinis yang lebih parah.

### 3.4 Solution Approach  **[M]**

Untuk menjawab permasalahan di atas, proyek ini mengimplementasikan tiga model pembelajaran mesin dengan rincian arsitektur, *hypothesis space*, dan *inductive bias* sebagai berikut:

```
   ┌────────────────────────────────────────────────────────────────────────┐
   │                       MATRIKS FITUR MASUKAN (X)                        │
   │   [Pola Bermain: Hours, Game, Platform, whyplay, Playstyle, streams]   │
   │   [Demografi: Age, Gender, Work, Degree]                               │
   │   [Faktor Psikologis: SWL_T (Kepuasan Hidup), SPIN_T (Fobia Sosial)]   │
   └───────────────────────────────────┬────────────────────────────────────┘
                                       │
        ┌──────────────────────────────┼──────────────────────────────┐
        ▼                              ▼                              ▼
 ┌──────────────┐             ┌──────────────────┐           ┌──────────────────┐
 │   MODEL 1    │             │     MODEL 2      │           │     MODEL 3      │
 │   Baseline   │             │   Advanced ML    │           │  Deep Learning   │
 │   Logistic   │             │  Random Forest   │           │     ResNet       │
 │  Regression  │             │    Classifier    │           │  (Tabular DL)    │
 └──────┬───────┘             └────────┬─────────┘           └────────┬─────────┘
        │                              │                              │
        └──────────────────────────────┼──────────────────────────────┘
                                       ▼
                       PREDIKSI RISIKO KECEMASAN (y)
                       0: Minimal-Ringan (GAD < 10)
                       1: Sedang-Berat   (GAD >= 10)
```

#### **Model 1 – Baseline Model: Logistic Regression**

* **Deskripsi Model:**  
  Logistic Regression adalah algoritma pembelajaran statistik terawasi parametrik yang memodelkan probabilitas kemunculan kelas target biner menggunakan fungsi logistik (sigmoid):
  
```text
P(y = 1 | x) = σ(wᵀx + b) = 1 / (1 + e^(-(wᵀx + b)))
```

* **Alasan Pemilihan:**  
  Dipilih sebagai *baseline* pembanding standar karena kesederhanaannya, efisiensi komputasi yang tinggi, dan transparansi koefisien bobot (*log-odds*) yang memudahkan analisis arah hubungan antara fitur dan risiko kecemasan. Model ini menetapkan batas bawah (*lower bound*) performa linear yang harus dilampaui oleh model yang lebih kompleks.

---

#### **Model 2 – Advanced / ML Model: Random Forest Classifier**

* **Deskripsi Model:**  
  Random Forest (Breiman, 2001) adalah algoritma *ensemble learning* berbasis *bagging* (Bootstrap Aggregating) yang membangun kumpulan ratusan pohon keputusan (*decision trees*) secara simultan. Setiap pohon dilatih menggunakan subset sampel yang diambil secara acak dengan pengembalian (*bootstrap samples*), dan pada setiap *node* pemecahan (*split*), algoritma hanya mempertimbangkan subset acak dari fitur masukan (*feature subsampling*). Prediksi final diperoleh melalui agregasi suara terbanyak (*majority voting*):
  `ŷ = mode( { T_b(x) }_{b=1..B} )`
* **Alasan Pemilihan:**  
  1. Sangat unggul dan mapan dalam mengolah data tabular heterogen yang menggabungkan fitur numerik kontinu (`Hours`, `Age`, `SPIN_T`, `SWL_T`) dan variabel kategorikal nominal/ordinal.
  2. Memiliki ketahanan alami (*robustness*) terhadap pencilan (*outliers*) pada jam bermain mingguan dan tidak sensitif terhadap transformasi monotonik skala fitur.
  3. Mampu menangkap hubungan non-linear kompleks dan interaksi multivariat tanpa membutuhkan rekayasa fitur polinomial manual.
  4. Mereduksi variansi secara dramatis dibandingkan pohon tunggal (*Decision Tree*), sehingga lebih tahan terhadap risiko *overfitting*.
  5. Menyediakan metrik *Feature Importance* (Gini Impurity reduction) bawaan untuk interpretasi determinan kecemasan.

---

#### **Model 3 – Deep Learning Model: ResNet (Residual Neural Network for Tabular Data) (WAJIB)**

* **Jenis Deep Learning:**  
  - [x] **Transfer Learning / ResNet Architecture for Tabular Data** *(Adaptasi Deep Residual Learning He et al., 2016 & Gorishniy et al., 2021)*
  - [x] Multilayer Perceptron (MLP) dengan Residual Skip Connections
* **Deskripsi Model:**  
  ResNet untuk data tabular (Tabular ResNet) mengadaptasi prinsip revolusioner *Deep Residual Learning* ke dalam jaringan saraf tiruan data tabular. Berbeda dengan jaringan *feedforward* sekuensial konvensional yang memaksa setiap lapisan mempelajari pemetaan langsung `H(x)`, arsitektur ResNet menyusun blok residual di mana lapisan mempelajari fungsi pemetaan sisa (*residual mapping*) `F(x) = H(x) - x`. Melalui sambungan lewati identitas (*identity shortcut / skip connection*), representasi blok didefinisikan sebagai:
  `x_{l+1} = Activation( x_l + F(x_l, W_l) )`
* **Alasan Pemilihan:**  
  1. Menguji temuan empiris mutakhir (seperti dalam studi *Revisiting Deep Learning Models for Tabular Data*, Gorishniy et al., NeurIPS 2021) yang membuktikan bahwa arsitektur berbasis ResNet merupakan salah satu arsitektur *deep learning* terbaik untuk data tabular yang mampu menyaingi model ensemble pohon.
  2. Menghilangkan kendala *vanishing gradient* dan degradasi performa pada jaringan neural yang dalam, sehingga memungkinkan eksplorasi representasi fitur laten yang lebih kaya.
  3. Menguji efektivitas representasi *deep learning* terdiferensiasi (*gradient-based differentiable learning*) dalam memetakan interaksi psikologis gamer dibandingkan pendekatan berbasis pohon (*tree-based partition*).

---

## 4. DATA UNDERSTANDING  **[L]**

Bab ini mendokumentasikan pemahaman awal atas data sebelum pemodelan. Eksplorasi yang dapat dijalankan ulang tersedia pada [notebooks/01_learning_problem_eda.ipynb](notebooks/01_learning_problem_eda.ipynb).

### 4.1 Informasi Dataset

**Sumber Dataset:** [Online Gaming Anxiety Data — Kaggle (Divyansh22)](https://www.kaggle.com/datasets/divyansh22/online-gaming-anxiety-data)

**Deskripsi Dataset:** Dataset merupakan hasil survei terbuka yang telah dianonimkan. Unit analisisnya adalah seorang responden gamer online, bukan rekaman aktivitas permainan secara langsung.

| Aspek | Keterangan |
|---|---|
| Berkas sumber | `data/GamingStudy_data.csv` |
| Format dan encoding | CSV, dibaca dengan encoding `latin1` |
| Ukuran awal | 13.464 baris x 55 kolom; sekitar 8,26 MB di memori |
| Kriteria inklusi | Hanya responden dengan `accept == 'Accept'` |
| Sampel valid hasil inklusi | 13.050 responden |
| Sampel setelah aturan kualitas `Hours <= 84` | 12.981 responden |
| Jenis data | Tabular campuran: numerik diskret/kontinu serta kategorikal nominal |
| Target turunan | `risiko_tinggi = 1` bila `GAD_T >= 10`; selain itu `0` |

Penyaringan status persetujuan mengeluarkan 414 baris yang tidak memiliki nilai `accept`. Tahap berikutnya mengeluarkan 42 jawaban dengan `Hours > 84` serta baris dengan nilai `Hours` kosong melalui aturan filter yang sama. Batas 84 jam per minggu dipilih sebagai batas kewajaran (rata-rata maksimum 12 jam per hari), bukan sebagai batas klinis.

### 4.2 Deskripsi Fitur

Tabel berikut menjelaskan seluruh kolom data mentah secara terkelompok; penulisan rentang seperti `GAD1`–`GAD7` berarti setiap kolom butir dalam rentang tersebut memiliki tipe dan fungsi yang sama. Kolom yang digunakan sebagai masukan model ditetapkan kembali pada Bab 5 agar pemilihan fitur dan pencegahan *leakage* dapat ditelusuri dengan jelas.

| Nama fitur/kolom | Tipe data | Deskripsi | Contoh nilai |
|---|---|---|---|
| `S. No.` | Integer | Nomor urut responden. | `1` |
| `Timestamp` | Float | Waktu pengisian survei dalam serial waktu. | `42052.00437` |
| `GAD1`–`GAD7` | Integer | Tujuh butir skala GAD-7; masing-masing menilai gejala kecemasan. | `0`–`3` |
| `GADE` | Kategorikal | Persepsi kesulitan akibat kecemasan. | `Somewhat difficult` |
| `GAD_T` | Integer | Total skor GAD-7; pembentuk label target. | `0`–`21` |
| `SWL1`–`SWL5` | Integer | Lima butir *Satisfaction With Life Scale*. | `1`–`7` |
| `SWL_T` | Integer | Total skor kepuasan hidup. | `5`–`35` |
| `SPIN1`–`SPIN17` | Float | Tujuh belas butir *Social Phobia Inventory*. | `0`–`4` |
| `SPIN_T` | Float | Total skor fobia sosial. | `5`, `33` |
| `Narcissism` | Float | Skor indikator narsisisme. | `1.0` |
| `Game` | Kategorikal | Game yang paling sering dimainkan. | `Skyrim`, `Other` |
| `Platform` | Kategorikal | Platform bermain utama. | `PC`, `Console (PS, Xbox, ...)` |
| `Hours` | Float | Durasi bermain per minggu. | `15` |
| `earnings` | Kategorikal | Status/alasan terkait penghasilan dari bermain. | `I play for fun` |
| `whyplay` | Kategorikal | Motivasi utama bermain. | `having fun`, `relaxing` |
| `League`, `highestleague` | Kategorikal | Informasi liga/peringkat kompetitif. | `N/A`, kosong |
| `streams` | Float | Intensitas aktivitas menonton/streaming terkait game. | `0`, `2` |
| `Playstyle` | Kategorikal | Gaya bermain atau pola interaksi saat bermain. | `Singleplayer` |
| `Gender`, `Age` | Kategorikal/Integer | Gender dan usia responden. | `Male`, `25` |
| `Work`, `Degree` | Kategorikal | Status pekerjaan dan pendidikan. | `Employed`, `Bachelor (or equivalent)` |
| `Birthplace`, `Residence` | Kategorikal | Negara asal dan domisili dalam teks. | `USA`, `Germany` |
| `Birthplace_ISO3`, `Residence_ISO3` | Kategorikal | Kode ISO3 negara asal dan domisili. | `USA`, `DEU` |
| `Reference` | Kategorikal | Kanal/sumber responden menemukan survei. | `Reddit` |
| `accept` | Kategorikal | Status persetujuan/keterimaan respons. | `Accept` |

### 4.3 Kondisi Data

- **Missing Values:** Ada. Pada 13.050 responden berstatus `Accept`, `highestleague` kosong pada seluruh baris (100%) sehingga dieliminasi. Kekosongan terbesar berikutnya ialah `League` 1.800 (13,79%), `Degree` 1.536 (11,77%), `GADE` 631 (4,84%), dan `SPIN_T` 618 (4,74%). Pada fitur yang dipertahankan, nilai kosong ditangani dengan imputasi yang hanya di-*fit* pada data latih. `Hours` memiliki 27 nilai kosong dan `streams` 95 nilai kosong.
- **Duplicate Data:** Tidak ada penghapusan duplikasi pada notebook. `S. No.` dan `Timestamp` adalah penanda survei dan tidak dipakai sebagai fitur; jawaban serupa tidak otomatis dianggap duplikat karena dapat berasal dari responden yang berbeda.
- **Outliers:** Ada pada `Hours`. Nilai maksimum mentah mencapai 8.000 jam/minggu, padahal satu minggu hanya 168 jam. Sebanyak 42 responden valid dengan `Hours > 84` dikeluarkan sebagai jawaban tidak masuk akal/kesalahan input. Setelah pemangkasan, Q1 = 12, median = 20, dan Q3 = 28 jam/minggu.
- **Imbalanced Data:** Ada. Sebelum filter `Hours`, kelas risiko rendah berjumlah 10.765 (82,49%) dan kelas risiko sedang–berat 2.285 (17,51%), atau sekitar 1 : 4,71. Karena itu, akurasi tidak dipakai sendiri; Macro-F1, recall kelas positif, ROC-AUC, dan PR-AUC diprioritaskan.
- **Noise dan Data Quality Issues:** Nilai jam bermain ekstrem menunjukkan kesalahan input/ketidakseriusan pengisian. Selain itu, `highestleague` seluruhnya kosong dan kategori geografis sangat beragam, sehingga tidak informatif atau berisiko membuat model terlalu spesifik.
- **Asumsi Data dan Leakage:** Setiap responden valid diasumsikan i.i.d. Split dilakukan secara terstratifikasi agar distribusi target train-test konsisten. Seluruh `GAD1`–`GAD7`, `GAD_T`, dan `GADE` dikeluarkan dari fitur karena merupakan butir pembentuk atau indikator langsung target.

### 4.4 Exploratory Data Analysis (EDA)

Tiga visualisasi berikut dihasilkan dan dapat dilihat langsung pada [notebook EDA](notebooks/01_learning_problem_eda.ipynb). Visualisasi dipakai untuk menetapkan keputusan persiapan data, bukan untuk memasukkan variabel GAD sebagai fitur.

#### Visualisasi 1: Distribusi Kelas Target `risiko_tinggi`

![Distribusi Kelas Target risiko_tinggi](reports/figures/eda_target_distribution.png)

**Insight:** Kelas positif hanya 17,51%; prediktor yang selalu memilih kelas 0 dapat tampak akurat tetapi tidak berguna untuk skrining. Karena itu digunakan split terstratifikasi, *class weight*, dan metrik yang sensitif pada kelas minoritas.

#### Visualisasi 2: Distribusi dan Boxplot Jam Bermain (`Hours`)

![Distribusi dan Boxplot Jam Bermain (Hours)](reports/figures/eda_hours_distribution.png)

**Insight:** Terdapat 42 nilai di atas 84 jam/minggu dan nilai maksimum mentah 8.000 jam/minggu. Setelah pemangkasan, mayoritas responden bermain sekitar 2–4 jam per hari; karena itu batas `Hours <= 84` diterapkan sebelum split dan fitur numerik diskalakan secara robust.

#### Visualisasi 3: Matriks Korelasi Faktor Psikologis dengan Kecemasan

![Matriks Korelasi Faktor Psikologis dengan Kecemasan](reports/figures/eda_correlation_heatmap.png)

**Insight:** `SPIN_T` berkorelasi positif paling kuat dengan `GAD_T` (r = +0,45) dan `risiko_tinggi` (r = +0,35); `SWL_T` berkorelasi negatif dengan `GAD_T` (r = -0,40); korelasi linear `Hours` dengan `GAD_T` lemah (r = +0,10). Risiko tidak cukup dijelaskan oleh durasi bermain saja, sehingga model perlu menggabungkan pola bermain, demografi, dan indikator psikologis eksternal yang bebas dari butir GAD.

**Ringkasan Bab 4.** Data layak untuk klasifikasi biner setelah menerapkan kriteria inklusi dan aturan kualitas jam bermain. Risiko utama yang teridentifikasi ialah *label leakage* melalui keluarga GAD, *class imbalance*, nilai `Hours` ekstrem, dan nilai hilang. Keempatnya ditangani secara eksplisit pada Bab 5.

---

## 5. DATA PREPARATION  **[L]**

Seluruh proses pada bab ini dapat direproduksi melalui [notebooks/02_data_preparation.ipynb](notebooks/02_data_preparation.ipynb). *Random seed* ditetapkan ke `42` agar pembagian data dapat diulang secara konsisten.

### 5.1 Data Cleaning

Aktivitas *data cleaning* dan pembentukan target dilakukan sebagai berikut:

1. **Filtering validitas respons:** membaca CSV dengan `latin1`, lalu hanya mempertahankan `accept == 'Accept'` (13.050 baris).
2. **Handling outliers dan missing `Hours`:** menerapkan `Hours <= 84`, sehingga 42 outlier dan nilai `Hours` kosong tidak masuk data pemodelan; tersisa 12.981 baris.
3. **Handling missing values lain:** tidak menghapus baris untuk nilai kosong pada fitur yang dipertahankan. Imputasi median/modus dilakukan di pipeline Bab 5.3 setelah split agar tidak terjadi leakage.
4. **Removing duplicates:** tidak ada penghapusan duplikasi karena tidak ada aturan deduplikasi yang aman tanpa identitas responden; `S. No.` dan `Timestamp` tetap dikeluarkan dari model.
5. **Data-type handling:** CSV dibaca dengan encoding `latin1`; fitur numerik dan kategorikal dipisahkan eksplisit pada pipeline transformasi.
6. **Pembentukan target dan penghapusan leakage:** membentuk `risiko_tinggi` dari `GAD_T` (1 bila `GAD_T >= 10`; 0 selainnya), lalu mengeluarkan 19 kolom dari kandidat fitur: seluruh kolom GAD (`GAD1`–`GAD7`, `GAD_T`, `GADE`) serta `S. No.`, `Timestamp`, `accept`, `highestleague`, `League`, `Birthplace`, `Residence`, `Reference`, `Residence_ISO3`, dan `Birthplace_ISO3`.

Hasil langkah ini adalah 36 fitur kandidat sebelum rekayasa fitur. Target `GAD_T` hanya digunakan satu kali untuk membentuk `risiko_tinggi` dan tidak ikut ke dalam matriks `X`.

### 5.2 Feature Engineering

Untuk membatasi kardinalitas kategori serta membuat representasi lebih stabil, fitur tekstual direkayasa menjadi berikut:

| Fitur asal | Transformasi | Hasil |
|---|---|---|
| `Game` | Mempertahankan `League of Legends`, `Counter Strike`, `Starcraft 2`, `World of Warcraft`, dan `Other`; kategori lain digabung sebagai `Other`. | `Game_Clean` |
| `Playstyle` | Mempertahankan empat gaya bermain terumum (tiga variasi multiplayer dan `Singleplayer`); sisanya menjadi `Other`. | `Playstyle_Clean` |
| `whyplay` | Mempertahankan `having fun`, `improving`, `winning`, dan `relaxing`; sisanya menjadi `Other`. | `whyplay_Clean` |
| `SPIN_T`, `SWL_T` | Membentuk rasio fobia sosial terhadap kepuasan hidup: `SPIN_T / (SWL_T + 1.0)`. Konstanta 1 mencegah pembagian nol. | `SPIN_SWL_Ratio` |

Kolom teks asal `Game`, `Playstyle`, dan `whyplay` kemudian diganti dengan versi bersihnya. Matriks kandidat setelah rekayasa berisi 37 kolom. Pipeline model memilih tujuh fitur numerik (`Hours`, `streams`, `Age`, `SWL_T`, `SPIN_T`, `Narcissism`, `SPIN_SWL_Ratio`) dan tujuh fitur kategorikal (`Platform`, `Gender`, `Work`, `Degree`, `Game_Clean`, `Playstyle_Clean`, `whyplay_Clean`). Skor agregat `SWL_T` dan `SPIN_T` diprioritaskan agar butir kuesioner individual yang sangat berkorelasi tidak mendominasi representasi.

### 5.3 Data Transformation

Transformasi dipisahkan berdasarkan tipe fitur dan dibungkus dalam `ColumnTransformer`:

| Kelompok | Langkah transformasi | Alasan |
|---|---|---|
| Numerik | `SimpleImputer(strategy='median')` → `RobustScaler()` | Median tahan terhadap pencilan; `RobustScaler` menggunakan median dan IQR sehingga lebih stabil untuk distribusi miring seperti jam bermain. |
| Kategorikal | `SimpleImputer(strategy='most_frequent')` → `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` | Mengisi nilai kosong dengan kategori paling umum dan mengubah kategori nominal tanpa memberi urutan palsu; kategori baru di data uji tidak menyebabkan kegagalan transformasi. |

Penting: `fit_transform()` dilakukan **hanya pada `X_train`**. Parameter imputasi, median/IQR scaler, dan daftar kategori encoder tidak pernah mempelajari `X_test`; data uji hanya menerima `transform()`. Hasilnya berbentuk 36 dimensi: `X_train_proc` berukuran `(10.384, 36)` dan `X_test_proc` berukuran `(2.597, 36)`. Verifikasi notebook menunjukkan tidak ada nilai NaN tersisa pada kedua matriks hasil transformasi.

### 5.4 Pembagian Data

Data dibagi menggunakan `train_test_split` dengan konfigurasi `test_size=0.20`, `stratify=y`, dan `random_state=42`.

| Partisi | Jumlah sampel | Proporsi kelas positif | Penggunaan |
|---|---:|---:|---|
| Data latih | 10.384 | 17,38% | Pelatihan model, *fitting* preprocessing, dan validasi silang/tuning. |
| Data uji hold-out | 2.597 | 17,40% | Evaluasi akhir saja; tidak digunakan untuk *fit*, pemilihan fitur, scaling, tuning, atau balancing. |

Tidak dibuat validation set permanen terpisah; tahap tuning menggunakan `StratifiedKFold` pada data latih. Stratifikasi menjaga prevalensi risiko tinggi hampir sama pada kedua partisi, sedangkan test set tetap disimpan untuk evaluasi akhir pada tahap **[P]**.

### 5.5 Data Balancing (jika diperlukan)

Strategi utama adalah *cost-sensitive learning*, bukan *oversampling* pada data uji. Bobot dihitung hanya dari `y_train` menggunakan `compute_class_weight(class_weight='balanced')` dan menghasilkan:

| Kelas | Makna | Bobot |
|---|---|---:|
| 0 | Risiko rendah/minimal | 0,6052 |
| 1 | Risiko sedang–berat | 2,8765 |

Bobot tersebut digunakan sebagai `class_weight='balanced'`/ekuivalennya pada Logistic Regression dan Random Forest, serta sebagai bobot *Weighted Binary Cross-Entropy* pada ResNet. Notebook juga menyediakan demonstrasi SMOTE sebagai opsi, tetapi pustaka `imblearn` belum tersedia pada eksekusi saat ini; karena itu, hasil pipeline yang dipakai tetap pembobotan kelas. Jika SMOTE dipakai pada eksperimen berikutnya, resampling hanya boleh dilakukan setelah split dan hanya pada data/fold latih.

### 5.6 Ringkasan Data Preparation

Per langkah, keputusan persiapan data dapat dirangkum dengan kerangka **apa–mengapa–bagaimana** berikut.

| Risiko yang ditemukan | Keputusan | Jaminan integritas |
|---|---|---|
| Kebocoran label dari GAD | Keluarkan `GAD1`–`GAD7`, `GAD_T`, dan `GADE` dari `X`. | Model tidak menerima butir pembentuk target. |
| Jam bermain tidak masuk akal | Filter `Hours <= 84`. | Menghilangkan 42 jawaban ekstrem yang tidak kredibel. |
| Missing values | Imputasi median/modus di dalam pipeline. | Parameter imputasi dipelajari dari data latih saja. |
| Skala dan distribusi numerik | `RobustScaler`. | Lebih tahan terhadap nilai ekstrem tersisa. |
| Kategori baru/beragam | Penggabungan kategori langka dan `OneHotEncoder(handle_unknown='ignore')`. | Dimensi fitur konsisten pada data uji. |
| Kelas tidak seimbang | Bobot kelas dari `y_train`. | Kelas positif diberi penalti kesalahan lebih tinggi tanpa menyentuh data uji. |

1. **Apa yang dilakukan:** Memfilter respons valid, menangani jam bermain ekstrem/nilai hilang, mengeluarkan fitur bocor, merekayasa kategori dan rasio psikologis, mentransformasi fitur, membagi data, lalu menghitung bobot kelas.
2. **Mengapa penting:** Langkah tersebut menjaga kualitas sinyal, membuat representasi kategori dan skala numerik konsisten, serta mencegah informasi dari label atau test set memengaruhi pembelajaran.
3. **Bagaimana implementasinya:** Seluruh aturan diterapkan dalam `02_data_preparation.ipynb`; `train_test_split(..., stratify=y, random_state=42)` dilakukan sebelum pipeline `ColumnTransformer` di-*fit* pada `X_train`, sementara `X_test` hanya ditransformasi dan tidak pernah di-*fit* atau diseimbangkan.

Dengan demikian, keluaran Bab 5 adalah dua matriks fitur siap latih yang bersih, konsisten, dan bebas *data leakage*, beserta target serta bobot kelas yang siap dipakai pada Bab 6.

---

## 6. MODELING  **[M + O]**

> Bagian ini menjelaskan perancangan dan optimasi model machine learning mengikuti siklus **Model Design [M]** (sub-bagian .1–.3) dan **Optimization [O]** (sub-bagian .4–.6). Seluruh eksperimen pada bab ini dievaluasi secara ketat pada **validation set** (2.596 sampel), sementara data uji *hold-out* (2.597 sampel) tetap dikunci dan tidak disentuh hingga evaluasi akhir di Bab 7.

---

### 6.1 Model 1 — Baseline Model

#### 6.1.1 Deskripsi Model  **[M]**

**Nama Model:** Logistic Regression (`class_weight='balanced'`)  
**Teori Singkat:**  
Logistic Regression adalah algoritma pembelajaran statistik terawasi (*supervised*) parametrik yang memodelkan probabilitas kemunculan kelas target biner menggunakan fungsi logistik (sigmoid). Model menghitung kombinasi linear terbobot dari vektor fitur masukan `x` dan memetakannya ke dalam interval probabilitas kontinu `[0, 1]`:

```text
P(y = 1 | x) = σ(wᵀx + b) = 1 / (1 + e^(-(wᵀx + b)))
```

Keputusan klasifikasi default menggunakan ambang batas probabilitas 0,50, di mana sampel diprediksi berisiko tinggi (`y = 1`) jika `P(y = 1 | x) >= 0,50`.

**Alasan Pemilihan:**  
1. **Tolok Ukur Standar (*Baseline Standard*):** Berfungsi sebagai fondasi pembanding linear paling sederhana, efisien secara komputasi, dan transparan untuk menilai apakah model non-linear yang lebih kompleks benar-benar memberikan nilai tambah performa.
2. **Karakteristik Data:** Target bersifat biner (`risiko_tinggi` skor GAD-7 ≥ 10) dengan dimensi fitur pasca-encoding yang ringkas (36 dimensi), sehingga model linear dapat berkonvergensi secara cepat dan stabil.
3. **Interpretabilitas Koefisien (*Log-Odds*):** Arah dan besaran bobot koefisien (`w`) dapat diinterpretasikan secara langsung untuk memverifikasi arah pengaruh masing-masing fitur psikologis dan kebiasaan bermain terhadap risiko kecemasan.
4. **Probabilitas Terkalibrasi:** Probabilitas kontinu yang dihasilkan dapat langsung dievaluasi menggunakan metrik pemeringkatan *ROC-AUC* dan *PR-AUC*.

#### 6.1.2 Hypothesis Space & Inductive Bias  **[M]**

- **Model family / arsitektur:** Generalized Linear Model (GLM) / Model Klasifikasi Linear Parametrik.
- **Hypothesis space:** Himpunan seluruh bidang pemisah linear (*decision hyperplanes*) berdimensi-d dalam ruang fitur masukan hasil transformasi:
  `H_LR = { f(x) = σ(wᵀx + b) | w ∈ ℝᵈ, b ∈ ℝ }`
- **Inductive bias / asumsi:**
  1. *Linearitas Log-Odds:* Mengasumsikan log-odds probabilitas kelas target merupakan fungsi linear aditif dari fitur-fitur masukan: `ln(P / (1 - P)) = wᵀx + b`.
  2. *Independensi Efek Fitur:* Setiap fitur diasumsikan memberikan kontribusi independen secara aditif terhadap log-odds tanpa adanya interaksi multiplikatif otomatis (kecuali direkayasa manual seperti `SPIN_SWL_Ratio`).
  3. *Regularisasi L2 (Ridge Penalty):* Mengasumsikan bahwa vektor bobot `w` berdistribusi mendekati nol (Gaussian prior), guna menahan koefisien agar tidak bernilai ekstrem akibat multikolinearitas.
- **Implikasi terhadap dataset Anda:**  
  Asumsi linearitas aditif sangat cocok sebagai pendekatan awal karena korelasi fitur psikologis utama (`SPIN_T` positif, `SWL_T` negatif) terbukti bersifat monoton. Namun, model ini memiliki keterbatasan teoritis: pola batas kritis non-linear (misalnya pengaruh jam bermain tinggi yang hanya memicu kecemasan jika disertai fobia sosial ekstrem) tidak dapat ditangkap secara otomatis oleh model ini tanpa rekayasa fitur interaksi eksplisit.

#### 6.1.4 Optimization: Objective, Hyperparameter & Regularisasi  **[O]**

**Objective/loss yang dioptimalkan:**  
Meminimalkan fungsi rugi *Weighted Binary Cross-Entropy* (Log-Loss) dengan penalti regularisasi L2 (*Ridge regularization*) untuk mengompensasi ketimpangan kelas target:

```text
L_LR(w, b) = -1/N × Σ [w₁·yᵢ·ln(ŷᵢ) + w₀·(1 - yᵢ)·ln(1 - ŷᵢ)] + (1 / 2C) × ||w||₂²
```


**Parameter yang digunakan:**
```
- solver: 'lbfgs' (algoritma quasi-Newton yang efisien dan stabil untuk dataset berdimensi menengah)
- max_iter: 2000 (menjamin konvergensi gradien penuh hingga kriteria toleransi terpenuhi)
- class_weight: 'balanced' (menetapkan bobot w0 = 0,6052 dan w1 = 2,8765 sesuai frekuensi kelas latih)
- C: 1.0 (kekuatan regularisasi L2 standar guna mencegah overfitting tanpa memangkas bobot secara agresif)
- penalty: 'l2' (regularisasi kuadratik bobot fitur)
- random_state: 42 (menjamin reproduktibilitas hasil)
```

#### 6.1.5 Hasil Awal pada Validation Set  **[O → P]**

Evaluasi awal model baseline diuji pada **validation set** (2.596 sampel, dengan 451 kasus positif risiko tinggi) yang diisolasi ketat dari data training:

| Metrik Evaluasi | Skor Validation | Interpretasi Klinis / Praktis |
|---|---:|---|
| **Accuracy** | 0,7211 (72,11%) | Ketepatan klasifikasi agregat secara keseluruhan. |
| **Precision (Kelas Positif)** | 0,3475 (34,75%) | Dari seluruh responden yang diprediksi berisiko, 34,75% terkonfirmasi positif. |
| **Recall (Kelas Positif)** | **0,6896 (68,96%)** | Berhasil mendeteksi **311 dari 451** gamer yang benar-benar berisiko tinggi. |
| **F1-Score (Kelas Positif)** | 0,4621 | Rata-rata harmonik antara presisi dan recall kelas positif. |
| **Macro-F1** | 0,6369 | Keseimbangan performa tanpa didominasi oleh kelas mayoritas. |
| **ROC-AUC** | **0,7825** | Kemampuan diskriminasi pemeringkatan probabilitas sangat baik (> 0,75). |
| **PR-AUC** | **0,4889** | Jauh melampaui garis dasar prevalensi positif alamiah (17,37%). |

**Confusion Matrix pada Validation Set:**
```
                Prediksi Negatif (0)    Prediksi Positif (1)
Aktual Negatif (0)      1.561 (TN)              584 (FP)
Aktual Positif (1)        140 (FN)              311 (TP)
```

**Analisis Hasil Awal Baseline & Tuning (`04_tuning_baseline_ml.ipynb`):**  
Penerapan `class_weight='balanced'` pada Logistic Regression menghasilkan trade-off yang selaras dengan tujuan penapisan awal (*screening*): model memprioritaskan sensitivitas dengan menangkap hampir $69\%$ penderita kecemasan sedang–berat (Recall $0,690$). Sebagai konsekuensi, timbul $584$ alarm palsu (*False Positive*). Dalam domain kesehatan mental, kehilangan responden berisiko (*False Negative*) membawa dampak klinis yang jauh lebih fatal dibanding melakukan pemeriksaan skrining konfirmasi lanjutan (*False Positive*). Capaian ROC-AUC sebesar $0,7825$ menetapkan standar *baseline* yang solid dan menantang bagi model advanced.

Untuk memastikan baseline merupakan pembanding yang adil, dilakukan *hyperparameter tuning* pada `notebooks/04_tuning_baseline_ml.ipynb` menggunakan **GridSearchCV** dengan **Stratified 5-Fold Cross-Validation** (`scoring='f1_macro'`):
- **Search space:** `{'model__C': [0.01, 0.1, 1.0, 10.0, 100.0]}`
- **Best parameters:** `{'model__C': 0.01}` (regularisasi $L_2$ lebih kuat)
- **Best mean CV Macro-F1:** `0,6590` (`mean_train_score = 0,6595`, `std_test_score = 0,0076`; gap train–CV hanya `0,0006`, menandakan tidak ada overfitting).
- **Perbandingan Validation Set (Sebelum `C=1.0` vs Sesudah `C=0.01`):**
  - **Accuracy:** `0,7211` $\to$ `0,7396` (`+0,0185`)
  - **Precision (positif):** `0,3475` $\to$ `0,3636` (`+0,0162`)
  - **Recall (positif):** `0,6896` $\to$ `0,6652` (`-0,0244`)
  - **F1 (positif):** `0,4621` $\to$ `0,4702` (`+0,0081`)
  - **Macro-F1:** `0,6369` $\to$ **`0,6488`** (`+0,0119`)
  - **ROC-AUC:** `0,7825` $\to$ `0,7812` (`-0,0014`)
  - **PR-AUC:** `0,4889` $\to$ `0,4884` (`-0,0005`)

---

### 6.2 Model 2 — ML / Advanced Model

#### 6.2.1 Deskripsi Model  **[M]**

**Nama Model:** Random Forest Classifier (`class_weight='balanced_subsample'`)  
**Teori Singkat:**  
Random Forest (Breiman, 2001) adalah algoritma *ensemble learning* berbasis *bagging* (Bootstrap Aggregating) yang mengombinasikan ratusan pohon keputusan (*decision trees*) yang saling didekorelasikan. Setiap pohon dibangun secara independen menggunakan subset sampel acak dengan pengembalian (*bootstrap sample*). Pada setiap titik pemecahan (*split node*), algoritma hanya mengevaluasi subset acak dari fitur masukan (`√d` fitur). Prediksi akhir ditentukan melalui agregasi rata-rata probabilitas atau pemungutan suara terbanyak (*majority voting*):

```text
ŷ = argmax_{c ∈ {0, 1}} ( 1/B × Σ_{b=1..B} P_b(y = c | x) )
```


**Alasan Pemilihan:**  
1. **Penanganan Hubungan Non-Linear & Interaksi Otomatis:** Mampu memodelkan hubungan non-linear kompleks serta interaksi multivariat antara durasi bermain, alasan bermain, dan fobia sosial tanpa memerlukan spesifikasi interaksi matematis manual.
2. **Kekokohan terhadap Outliers & Skala:** Sifat partisi pohon keputusan berbasis peringkat urutan membuatnya kebal secara alami terhadap nilai pencilan jam bermain yang tersisa serta perbedaan skala antarfitur.
3. **Mereduksi Variansi Pohon Tunggal:** Mekanisme agregasi ensemble secara drastis menekan variansi dan risiko *overfitting* yang umum terjadi pada *single Decision Tree*.
4. **Interpretabilitas Ensemble:** Menyediakan metrik *Feature Importance* berbasis reduksi *Gini Impurity* untuk membedah variabel determinan kecemasan.

**Keunggulan:**
- Mampu memodelkan relasi non-linear dan ambang batas diskrit (*threshold rules*) dengan presisi tinggi.
- Sangat tangguh pada data tabular heterogen yang memadukan fitur kategorikal hasil encoding dan numerik kontinu.
- Tahan terhadap multikolinearitas antarfitur berkat mekanisme *feature subsampling*.

**Kelemahan:**
- Struktur pohon bersifat *black-box*, sehingga penjelasan kontribusi individual tidak sesederhana koefisien regresi linear.
- Memerlukan alokasi memori dan waktu komputasi yang lebih besar saat pelatihan dan inferensi dibanding model linear.
- Cenderung menghasilkan probabilitas yang terlalu terkonsentrasi di sekitar pusat distribusi, sehingga estimasi probabilitas ekstrem terkadang memerlukan kalibrasi lanjutan.

#### 6.2.2 Hypothesis Space & Inductive Bias  **[M]**

- **Model family / arsitektur:** Non-parametric Decision Tree Ensemble / Bagged Tree Classifier.
- **Hypothesis space:** Ruang fungsi konstan sepotong-sepotong (*piecewise-constant functions*) yang dibentuk oleh partisi ruang fitur masukan menjadi hiper-persegi panjang (*hyperrectangles*) melalui pemisahan ortogonal sumbu:
  `H_RF = { f(x) = 1/B × Σ_{b=1..B} T_b(x; Θ_b) }`
  di mana setiap pohon T_b memetakan ruang fitur ke probabilitas kelas melalui partisi daun (*leaves*).
- **Inductive bias / asumsi:**
  1. *Struktur Partisi Ambang Berulang:* Mengasumsikan ruang data dapat dipisahkan secara efektif oleh serangkaian aturan ambang batas biner sejajar sumbu (`x_j <= θ`).
  2. *Dekorelasi Menekan Variansi:* Mengasumsikan bahwa kesalahan dari pohon-pohon individual bersifat independen atau berkorelasi rendah, sehingga rata-rata dari ratusan pohon akan mereduksi komponen variansi dari *generalization error* tanpa meningkatkan *bias*.
  3. *Lokalisasi Sampel:* Responden yang jatuh pada partisi daun yang sama memiliki probabilitas kecemasan yang identik.
- **Perbandingan dengan baseline:**  
  Model baseline (Logistic Regression) hanya mampu membentuk satu bidang datar pemisah linear di ruang 36 dimensi. Sebaliknya, Random Forest dapat membentuk batas keputusan non-linear yang sangat fleksibel (misalnya: gamer dengan `Hours > 40` HANYA diklasifikasikan berisiko tinggi JIKA `SWL_T < 15` dan `SPIN_T > 25`). Pola interaksi bersyarat semacam ini tidak dapat dipelajari oleh model linear tanpa rekayasa fitur polinomial manual.

#### 6.2.4 Optimization: Hyperparameter Tuning  **[O]**

**Parameter yang digunakan:**
- **Sebelum tuning (`03_model_design_advanced_m1.ipynb` / baseline RF di `04_tuning_advanced_ml.ipynb`):**
```
- n_estimators: 400
- max_depth: None
- min_samples_split: 2
- min_samples_leaf: 2
- max_features: 'sqrt'
- class_weight: 'balanced_subsample'
- random_state: 42
```
- **Sesudah tuning (`best_params_` dari `04_tuning_advanced_ml.ipynb`):**
```
- n_estimators: 700
- max_depth: 25
- min_samples_split: 11
- min_samples_leaf: 1
- max_features: 'sqrt'
- class_weight: 'balanced_subsample'
- random_state: 42
```

**Hyperparameter Tuning (`04_tuning_advanced_ml.ipynb`):**
- **Metode:** `RandomizedSearchCV` (`n_iter=20`, `scoring='f1_macro'`, total `100` kali pelatihan *fit*).
- **Search space:**
  - `model__n_estimators`: `[300, 500, 700]`
  - `model__max_depth`: `[None, 8, 12, 18, 25]`
  - `model__min_samples_split`: `randint(2, 21)` (rentang integer 2–20)
  - `model__min_samples_leaf`: `randint(1, 11)` (rentang integer 1–10)
  - `model__max_features`: `['sqrt', 0.5, 0.75]`
  - `model__class_weight`: `['balanced', 'balanced_subsample']`
- **Skema validasi:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` pada `X_train` (`7.788` sampel), dengan `ColumnTransformer` dibungkus di dalam `Pipeline` agar bebas *data leakage*. Evaluasi perbandingan dilakukan pada validation set (`2.596` sampel); hold-out test (`2.597` sampel) tetap tersegel.
- **Best parameters:** `{'model__class_weight': 'balanced_subsample', 'model__max_depth': 25, 'model__max_features': 'sqrt', 'model__min_samples_leaf': 1, 'model__min_samples_split': 11, 'model__n_estimators': 700}`
- **Best mean CV Macro-F1:** `0,6751` (`mean_train_score = 0,9257`, `std_test_score = 0,0088`).
- **Skor validasi sebelum vs sesudah tuning (`2.596` sampel validation set):**

| Metrik Evaluasi | Sebelum Tuning | Sesudah Tuning | Perubahan |
|---|---:|---:|---:|
| **Accuracy** | 0,8351 | 0,8209 | -0,0143 |
| **Precision positif** | 0,5385 | 0,4827 | -0,0558 |
| **Recall positif** | 0,3570 | **0,4324** | **+0,0754** |
| **F1 positif** | 0,4293 | **0,4561** | **+0,0268** |
| **Macro-F1** | 0,6665 | **0,6745** | **+0,0080** |
| **ROC-AUC** | 0,7747 | **0,7764** | **+0,0018** |
| **PR-AUC** | 0,4664 | 0,4575 | -0,0089 |

#### 6.2.5 Kontrol Overfitting  **[O]**

Untuk membatasi kompleksitas ensemble pohon agar tidak sekadar menghafal sampel data latih, diterapkan kontrol berikut:
1. **Pembatasan Kedalaman Pohon (`max_depth=25`) & Minimum Sampel Split (`min_samples_split=11`):** Mencegah pohon membelah cabang hingga sangat dalam pada node dengan jumlah sampel yang terlalu sedikit.
2. **Subsampling Fitur Acak (`max_features='sqrt'`):** Setiap percabangan hanya mengevaluasi `√36 = 6` fitur acak, sehingga menurunkan korelasi antarpohon dan menekan variansi.
3. **Bagging 700 Pohon (`n_estimators=700`) & `class_weight='balanced_subsample'`:** Merata-ratakan prediksi ratusan pohon bootstrap yang diseimbangkan bobotnya untuk menjaga stabilitas keputusan.
4. **Diagnosis Gap Train–CV:** Pada kandidat terbaik (`min_samples_leaf=1`), *Train-CV Macro-F1 gap* masih tercatat sebesar **`0,2506`** (`mean_train_score = 0,9257` vs `mean_test_score = 0,6751`, dengan `std_test_score = 0,0088`). Hal ini menunjukkan masih adanya *overfitting* moderat terhadap data latih (kandidat dengan `min_samples_leaf` lebih besar dan `max_depth` lebih dangkal memiliki gap lebih kecil ≈ 0,10, dengan CV Macro-F1 ≈ 0,6725). Catatan ini menjadi acuan kontrol regularisasi lebih ketat atau *threshold tuning* pada tahap evaluasi.

#### 6.2.6 Hasil Model  **[O → P]**

Hasil evaluasi **Random Forest (Tuned)** pada **validation set** (2.596 sampel) dibandingkan dengan **Logistic Regression (Tuned)** dari `04_tuning_baseline_ml.ipynb` (semua pada split validation yang identik):

| Model (Sesudah Tuning) | Accuracy | Precision Positif | Recall Positif | F1 Positif | Macro-F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression (Baseline, `C=0.01`)** | 0,7396 | 0,3636 | **0,6652** | **0,4702** | 0,6488 | **0,7812** | **0,4884** |
| **Random Forest (Advanced, Tuned)** | **0,8209** | **0,4827** | 0,4324 | 0,4561 | **0,6745** | 0,7764 | 0,4575 |

**Ringkasan Temuan pada Validation Set:**  
Setelah tuning, Random Forest mengalami peningkatan **Recall positif sebesar +7,54%** (dari 0,3570 menjadi 0,4324), **F1 positif (+0,0268)**, dan **Macro-F1 (+0,0080 hingga mencapai 0,6745)** dibandingkan sebelum tuning. Meski demikian, tetap terlihat *trade-off* yang konsisten: Random Forest unggul pada **Macro-F1 (0,6745)**, **Accuracy (82,09%)**, dan **Precision (48,27%)**, sedangkan Logistic Regression tetap jauh lebih sensitif menangkap kasus risiko tinggi (**Recall 66,52%**, **ROC-AUC 0,7812**, dan **PR-AUC 0,4884**). Hold-out test set tetap belum disentuh pada tahap ini.

---

### 6.3 Model 3 — Deep Learning Model (WAJIB)

#### 6.3.1 Deskripsi Model  **[M]**

**Nama Model:** Tabular ResNet (MLP dengan *Residual Skip Connections*)

**Jenis Deep Learning:**
- [x] Multilayer Perceptron (MLP) - untuk tabular *(dengan arsitektur Residual Neural Network / Tabular ResNet)*
- [ ] Convolutional Neural Network (CNN) - untuk image
- [ ] Recurrent Neural Network (LSTM/GRU) - untuk sequential/text
- [ ] Transfer Learning - untuk image
- [ ] Transformer-based - untuk NLP
- [ ] Autoencoder - untuk unsupervised
- [ ] Neural Collaborative Filtering - untuk recommender

**Alasan Pemilihan:**  
Dataset penelitian berbentuk **data tabular heterogen** (gabungan numerik kontinu dan kategorikal hasil *one-hot encoding* menjadi 36 fitur), bukan data citra spasial maupun urutan deret waktu. Oleh karena itu, dipilih arsitektur **Tabular ResNet** (MLP dengan dua blok *residual skip connections*, Gorishniy et al., 2021; He et al., 2016). Sambungan lewati identitas (*skip connection*) menjaga aliran gradien dan mempertahankan informasi fitur awal tetap mengalir mulus ketika jaringan bertambah dalam, sekaligus berperan sebagai pembanding *deep learning* yang adil terhadap model *ensemble* berbasis pohon (Random Forest).

#### 6.3.2 Arsitektur Model, Hypothesis Space & Inductive Bias  **[M]**

- **Inductive bias arsitektur:** Mengasumsikan representasi fitur *dense* dan komposisi fungsi non-linear bertingkat dengan koreksi aditif terhadap identitas (`x + F(x)`) dapat mempelajari interaksi antarvariabel psikologis dan kebiasaan bermain secara stabil; model tidak memaksakan asumsi lokalitas spasial (seperti CNN) maupun ketergantungan sekuensial waktu (seperti LSTM/RNN).
- **Hypothesis space:** Jaringan `TabularResNet` memiliki kapasitas total **`72.193` parameter** yang seluruhnya dapat dilatih (*trainable*), tersusun atas 1 lapisan proyeksi awal (*stem*), 2 *ResidualBlock* (masing-masing 2 *hidden layer* Linear berlebar 128 unit), dan 1 lapisan keluaran (*classification head*) berupa 1 logit biner.

**Deskripsi Layer (`TabularResNet` di `04_deep_learning_design.ipynb`):**
```
1. Input Layer       : shape (batch, 36) [float32]
2. Stem              : Linear(36 -> 128) -> BatchNorm1d(128) -> ReLU()
3. ResidualBlock 1   : Linear(128 -> 128) -> BatchNorm1d(128) -> ReLU() -> Dropout(0.25)
                       -> Linear(128 -> 128) -> BatchNorm1d(128)
                       + Skip Connection: ReLU(x + F1(x))
4. ResidualBlock 2   : Linear(128 -> 128) -> BatchNorm1d(128) -> ReLU() -> Dropout(0.25)
                       -> Linear(128 -> 128) -> BatchNorm1d(128)
                       + Skip Connection: ReLU(x + F2(x))
5. Output Head       : Linear(128 -> 1) -> 1 logit (dipasangkan dengan BCEWithLogitsLoss)

Total parameters     : 72,193
Trainable parameters : 72,193
```

#### 6.3.3 Input & Preprocessing Khusus  **[M]**

**Input shape:** `(36,)` per sampel, diproses dalam mini-batch berbentuk `(batch_size, 36)` (pada versi awal `batch_size = 256`; menghasilkan tensor latih `(7788, 36)` dan validasi `(2596, 36)`).

**Preprocessing khusus untuk DL (`04_deep_learning_design.ipynb`):**
- **Partisi identik bebas leakage:** Split tetap 60% train (`7.788`), 20% validation (`2.596`), dan 20% hold-out test (`2.597`) dengan `random_state=42`.
- **Imputasi & Normalisasi Numerik:** `SimpleImputer(strategy='median')` diikuti `RobustScaler()` yang di-fit **hanya pada `X_train`**, agar skala fitur stabil untuk optimasi gradien dan bebas pengaruh nilai ekstrem.
- **Encoding Kategorikal:** `SimpleImputer(strategy='most_frequent')` diikuti `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` pada 7 fitur kategorikal.
- **Konversi Tensor & Validasi NaN:** Hasil matriks ditransformasikan menjadi `np.float32` lalu ke tensor PyTorch `torch.float32` dengan verifikasi `0` nilai `NaN`.
- **DataLoader:** Menggunakan `TensorDataset` dan `DataLoader(..., batch_size=256, shuffle=True, drop_last=True)` agar statistik `BatchNorm1d` tidak error pada batch terakhir yang berukuran 1.
- **Augmentasi:** Tidak diterapkan karena dataset merupakan data survei psikometrik tabular terstruktur (bukan citra/audio).

#### 6.3.4 Optimization: Konfigurasi Training  **[O]**

**Training Configuration (Konfigurasi Terpilih — Exp-D di `05_deep_learning_optimization.ipynb`):**
```
- Framework        : PyTorch 2.15.0+cpu (device: cpu)
- Optimizer        : AdamW
- Learning rate    : 1e-4 (0.0001) [diuji: 1e-3, 5e-4, 3e-4, 1e-4]
- Weight decay     : 2e-3 (0.002)  [diuji: 1e-4, 5e-4, 1e-3, 2e-3]
- Loss function    : BCEWithLogitsLoss(pos_weight=positive_weight)
                     [positive_weight = (N_neg / N_pos) dari y_train untuk menangani imbalance]
- Metrics          : Train & Validation BCE Loss, Macro-F1, Accuracy, Precision positif,
                     Recall positif, ROC-AUC, dan PR-AUC (threshold 0.5)
- Batch size       : 256 [diuji: 128, 256]
- Epochs           : Maksimal 40, minimal 10 (Exp-D berjalan 17 epoch; best epoch = 10)
- Validation split : Validation set terpisah (2.596 sampel)
- Callbacks        : ReduceLROnPlateau (factor=0.5, patience=3), EarlyStopping (patience=7,
                     min_epochs=10), dan ModelCheckpoint (berdasarkan best validation loss)
- Regularisasi     : Dropout(0.40), BatchNorm1d(128), dan AdamW weight_decay=2e-3
```

**Eksperimen optimasi (4 konfigurasi dibandingkan pada validation set):**

| Eksperimen | Learning Rate | Batch Size | Regularisasi | Epoch (Best) | Val Loss (Best → Akhir) | Val Metric (pada Best Epoch) |
|---|---|---|---|---|---|---|
| **Exp-A (`A: baseline`)** | `1e-3` | `256` | `Dropout(0.25) + BatchNorm1d + WD(1e-4)` | `10` (`1`) | `0,9522 → 1,0239` (+7,52%) | `Macro-F1: 0,6330` \| `Recall: 0,6674` \| `ROC-AUC: 0,7649` \| `PR-AUC: 0,4731` |
| **Exp-B (`B: regularisasi lebih kuat`)** | `5e-4` | `128` | `Dropout(0.40) + BatchNorm1d + WD(5e-4)` | `11` (`4`) | `0,9530 → 0,9900` (+3,89%) | `Macro-F1: 0,6132` \| `Recall: 0,6851` \| `ROC-AUC: 0,7713` \| `PR-AUC: 0,4809` |
| **Exp-C (`C: learning rate moderat`)** | `3e-4` | `128` | `Dropout(0.30) + BatchNorm1d + WD(1e-3)` | `11` (`4`) | `0,9530 → 0,9967` (+4,58%) | `Macro-F1: 0,6117` \| `Recall: 0,6896` \| `ROC-AUC: 0,7710` \| `PR-AUC: 0,4812` |
| **Exp-D (`D: regularisasi bertahap`) ★** | `1e-4` | `256` | `Dropout(0.40) + BatchNorm1d + WD(2e-3)` | `17` (`10`) | `0,9542 → 0,9581` (+0,41%) | `Macro-F1: 0,6280` \| `Recall: 0,6763` \| `ROC-AUC: 0,7690` \| `PR-AUC: 0,4737` |

*Catatan pemilihan:* Hanya **Exp-D (`D: regularisasi bertahap`)** yang memenuhi kriteria keseimbangan *sweet spot* (`|final_macro_f1_gap| ≤ 0,05` sebesar `0,0292` dan kenaikan *validation loss* `≤ 2%` sebesar `+0,41%`).

#### 6.3.6 Training Process & Diagnosis Optimasi  **[O]**

**Training Time:**  
- **Exp-D (model final terpilih, 17 epoch):** `9,05 detik` (atau `9,19 detik` termasuk *fit preprocessor* `0,15 detik` di notebook evaluasi).
- **Total waktu seluruh 4 eksperimen (A, B, C, D):** `29,21 detik` (`5,02s + 7,42s + 7,73s + 9,05s`).

**Computational Resource:**  
- **Perangkat:** CPU (`CPU - AMD64 Family 23 Model 24 Stepping 1, AuthenticAMD`), PyTorch `2.15.0+cpu`
- **Platform:** Local machine (Windows)

**Training History Visualization:**

![Sanity Check Loss Awal Tabular ResNet](reports/figures/dl_sanity_check_loss.png)

![Perbandingan Kurva Loss dan Macro-F1 Seluruh Eksperimen DL](reports/figures/dl_all_experiments_curves.png)

![Training & Validation Loss serta Macro-F1 Konfigurasi Terpilih Exp-D](reports/figures/dl_best_training_history.png)

**Analisis Training (Konfigurasi Terpilih — Exp-D):**
- **Apakah model mengalami overfitting?** **Tidak.** Pada Exp-D, *validation loss* turun dari `1,0115` (epoch 1) menjadi minimum `0,9542` (epoch 10), dan pada akhir training (epoch 17) hanya berada di `0,9581` (kenaikan `+0,41%`, jauh di bawah ambang `5%`). Selisih *Macro-F1* train–validation pada epoch akhir tercatat sangat kecil (`0,0292`: train `0,6542` vs validation `0,6250`), dan pada epoch validation Macro-F1 terbaik gap-nya `-0,0045`. Sebaliknya, Exp-A (`lr=1e-3`) mengalami *overfitting* cepat setelah epoch 1 (kenaikan *val loss* `+7,52%`).
- **Apakah model sudah converge?** **Ya.** *Train loss* turun konsisten dari `1,1327` ke `0,8870`, sementara *validation loss* membaik stabil dari `1,0115` hingga mencapai titik optimal `0,9542` di epoch 10 lalu melandai (*plateau*).
- **Apakah perlu lebih banyak epoch?** **Tidak.** *Early stopping* (`patience=7`, minimal `10` epoch) secara otomatis menghentikan pelatihan pada epoch 17 karena *validation loss* tidak lagi membaik selama 7 epoch berturut-turut, dan `ReduceLROnPlateau` sudah menurunkan *learning rate* dari `1e-4` menjadi `5e-5` sejak epoch 15.
- **Apakah learning rate sesuai?** **Ya.** *Learning rate* `1e-4` pada Exp-D menghasilkan kurva *loss* yang stabil tanpa osilasi tajam maupun divergensi *validation loss* prematur seperti pada `lr=1e-3` (Exp-A) dan `5e-4`/`3e-4` (Exp-B/C).

#### 6.3.7 Model Summary
```text
TabularResNet(
  (stem): Sequential(
    (0): Linear(in_features=36, out_features=128, bias=True)
    (1): BatchNorm1d(128, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
    (2): ReLU()
  )
  (blocks): Sequential(
    (0): ResidualBlock(
      (layers): Sequential(
        (0): Linear(in_features=128, out_features=128, bias=True)
        (1): BatchNorm1d(128, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        (2): ReLU()
        (3): Dropout(p=0.4, inplace=False)
        (4): Linear(in_features=128, out_features=128, bias=True)
        (5): BatchNorm1d(128, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
      )
      (activation): ReLU()
    )
    (1): ResidualBlock(
      (layers): Sequential(
        (0): Linear(in_features=128, out_features=128, bias=True)
        (1): BatchNorm1d(128, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        (2): ReLU()
        (3): Dropout(p=0.4, inplace=False)
        (4): Linear(in_features=128, out_features=128, bias=True)
        (5): BatchNorm1d(128, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
      )
      (activation): ReLU()
    )
  )
  (head): Linear(in_features=128, out_features=1, bias=True)
)

Selected experiment            : D: regularisasi bertahap
Input dimension                : 36
Hidden width                   : 128
Residual blocks                : 2
Trainable parameters           : 72,193
Best epoch (validation loss)   : 10
Validation Macro-F1 (best ep.) : 0.6280
Checkpoint                     : outputs/deep_learning/tabular_resnet_best.pt
Preprocessor                   : outputs/deep_learning/tabular_resnet_preprocessor.joblib
```

---

## 7. EVALUATION  **[P]**

### 7.1 Metrik Evaluasi

Tugas ini merupakan **klasifikasi biner (*supervised binary classification*)** dengan distribusi kelas yang tidak seimbang (`~17,4%` positif `GAD_T >= 10` pada test set). Metrik yang digunakan:

- **Macro-F1** *(utama)*: Rata-rata F1-Score kedua kelas (`0` dan `1`) dengan bobot setara, sehingga kegagalan pada kelas minoritas langsung menurunkan skor.
- **PR-AUC (Average Precision)**: Mengukur kualitas peringkat probabilitas dengan fokus pada kelas positif minoritas.
- **ROC-AUC**: Mengukur kemampuan diskriminasi model di seluruh rentang *threshold*.
- **Recall Positif (`y = 1`)**: Proporsi gamer berisiko kecemasan sedang–berat yang berhasil terdeteksi (`TP / (TP + FN)`).
- **Precision Positif (`y = 1`)**: Proporsi prediksi positif yang benar-benar berisiko (`TP / (TP + FP)`).
- **F1-Score Positif** & **Accuracy**, dilengkapi **Confusion Matrix**.

**Justifikasi pemilihan metrik:**  
Pemilihan **Macro-F1**, **Recall positif**, **PR-AUC**, dan **ROC-AUC** selaras langsung dengan Objective pada Bab 3.2 (meminimalkan *Weighted Binary Cross-Entropy* / *Weighted Gini Impurity* serta mencapai target Macro-F1 ≥ 0,65, Recall ≥ 0,70, dan ROC-AUC ≥ 0,78). **Accuracy saja tidak cukup** karena kelas negatif mendominasi (~82,6% data): model naif yang selalu memprediksi kelas `0` tetap memperoleh Accuracy ~82,6% tetapi memiliki Recall `0,00` dan gagal total sebagai alat penapisan dini (*screening*).

### 7.2 Hasil Evaluasi Model (pada Test Set)

> Semua prediksi dievaluasi **satu kali** pada **hold-out test set** (`2.597` sampel, threshold tetap `0,5`) yang tidak pernah digunakan saat training maupun tuning (`notebooks/06_predict_evaluate_finalization.ipynb`).

#### 7.2.1 Model 1 (Baseline — Logistic Regression)

**Metrik:**
```
- Accuracy           : 0.7493
- Precision positif  : 0.3797
- Recall positif     : 0.6947
- F1-Score positif   : 0.4910
- Macro-F1           : 0.6624
- ROC-AUC            : 0.7887
- PR-AUC             : 0.4713
- Confusion Matrix   : TN = 1632, FP = 513, FN = 138, TP = 314
```

#### 7.2.2 Model 2 (Advanced/ML — Random Forest Tuned)

**Metrik:**
```
- Accuracy           : 0.8221
- Precision positif  : 0.4877
- Recall positif     : 0.4381
- F1-Score positif   : 0.4615
- Macro-F1           : 0.6775
- ROC-AUC            : 0.7879
- PR-AUC             : 0.4684
- Confusion Matrix   : TN = 1937, FP = 208, FN = 254, TP = 198
```

**Feature Importance (Top-5 dari `outputs/evaluation/random_forest_feature_importance.csv`):**
1. `num__SPIN_SWL_Ratio` (`0,2389`)
2. `num__SWL_T` (`0,1677`)
3. `num__SPIN_T` (`0,1547`)
4. `num__Hours` (`0,0755`)
5. `num__streams` (`0,0689`)

![Top 20 Feature Importance Random Forest](reports/figures/rf_top20_feature_importance.png)

#### 7.2.3 Model 3 (Deep Learning — Tabular ResNet)

**Metrik:**
```
- Accuracy           : 0.7274
- Precision positif  : 0.3549
- Recall positif     : 0.6925
- F1-Score positif   : 0.4693
- Macro-F1           : 0.6429
- ROC-AUC            : 0.7837
- PR-AUC             : 0.4623
- Confusion Matrix   : TN = 1576, FP = 569, FN = 139, TP = 313
```

**Confusion Matrix Ketiga Model pada Hold-Out Test:**  
![Confusion Matrix pada Hold-Out Test](reports/figures/test_confusion_matrices.png)

**Training History:**  
Sudah disajikan pada Bab 6.3.6 (`dl_all_experiments_curves.png` dan `dl_best_training_history.png`).

**Test Set Predictions (5 contoh prediksi benar dan 5 contoh prediksi salah pada `Tabular ResNet` dari `outputs/evaluation/test_predictions.csv`):**

| Indeks Test | `y_true` | Prob. LR (`Pred`) | Prob. RF (`Pred`) | Prob. ResNet (`Pred`) | Status Prediksi ResNet |
|---:|---:|---:|---:|---:|---|
| 1 | 1 | 0,7645 (`1`) | 0,5365 (`1`) | 0,8136 (`1`) | **Benar (TP)** |
| 5 | 0 | 0,3393 (`0`) | 0,2442 (`0`) | 0,2982 (`0`) | **Benar (TN)** |
| 7 | 0 | 0,2861 (`0`) | 0,1662 (`0`) | 0,3186 (`0`) | **Benar (TN)** |
| 9 | 1 | 0,9217 (`1`) | 0,6032 (`1`) | 0,9098 (`1`) | **Benar (TP)** |
| 10 | 1 | 0,7380 (`1`) | 0,5023 (`1`) | 0,7169 (`1`) | **Benar (TP)** |
| 2 | 0 | 0,5698 (`1`) | 0,4052 (`0`) | 0,5418 (`1`) | **Salah (FP)** |
| 3 | 1 | 0,3271 (`0`) | 0,0838 (`0`) | 0,2118 (`0`) | **Salah (FN)** |
| 4 | 0 | 0,4726 (`0`) | 0,3698 (`0`) | 0,6071 (`1`) | **Salah (FP)** |
| 29 | 1 | 0,3095 (`0`) | 0,1471 (`0`) | 0,3376 (`0`) | **Salah (FN)** |
| 34 | 1 | 0,1950 (`0`) | 0,0913 (`0`) | 0,1756 (`0`) | **Salah (FN)** |

### 7.3 Perbandingan Ketiga Model

**Tabel Perbandingan (dari `outputs/evaluation/test_metrics.csv`):**

| Model | Accuracy | Precision Positif | Recall Positif | F1 Positif | Macro-F1 | ROC-AUC | PR-AUC | Training Time | Inference Time (Total / per Sampel) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest (Model 2)** | **0,8221** | **0,4877** | 0,4381 | 0,4615 | **0,6775** | 0,7879 | 0,4684 | 5,16 s | 0,4125 s (0,1589 ms/sampel) |
| **Logistic Regression (Model 1)** | 0,7493 | 0,3797 | **0,6947** | **0,4910** | 0,6624 | **0,7887** | **0,4713** | **0,18 s** | **0,0382 s (0,0147 ms/sampel)** |
| **Tabular ResNet (Model 3)** | 0,7274 | 0,3549 | 0,6925 | 0,4693 | 0,6429 | 0,7837 | 0,4623 | 9,19 s | 0,0436 s (0,0168 ms/sampel) |

**Visualisasi Perbandingan:**  
![Perbandingan Metrik Ketiga Model pada Hold-Out Test](reports/figures/test_metrics_comparison.png)

### 7.4 Analisis Hasil

1. **Model Terbaik:**  
   Berdasarkan metrik utama **Macro-F1**, **Random Forest** menjadi model terbaik dengan skor `0,6775` (unggul pada Accuracy `82,21%` dan Precision positif `48,77%`). Namun, jika prioritas skenario *screening* klinis adalah meminimalkan kasus berisiko yang terlewat (*False Negative*), **Logistic Regression** tampil lebih unggul dengan **Recall positif `69,47%`**, **F1 positif `0,4910`**, **ROC-AUC `0,7887`**, dan **PR-AUC `0,4713`**.

2. **Perbandingan dengan Baseline:**  
   Random Forest meningkatkan **Macro-F1** sebesar `+0,0151` dibandingkan baseline Logistic Regression (`0,6775` vs `0,6624`) dan **Accuracy** sebesar `+7,28%`, namun mengorbankan **Recall positif** yang turun dari `69,47%` menjadi `43,81%`. Sementara itu, Tabular ResNet mencapai **Recall positif** yang hampir menyamai Logistic Regression (`69,25%` vs `69,47%`) serta **ROC-AUC `0,7837`**, tetapi memiliki *Precision positif* lebih rendah (`35,49%`) sehingga Macro-F1-nya berada di `0,6429`.

3. **Trade-off:**  
   - **Logistic Regression** paling efisien secara komputasi (`0,18 s` latih, `0,0147 ms/sampel` inferensi), paling transparan, dan sangat sensitif mendeteksi kelas positif, namun menghasilkan *False Positive* tinggi (`513` sampel).
   - **Random Forest** memberikan keseimbangan Macro-F1 terbaik dan *False Positive* terendah (`208`), tetapi waktu inferensinya ~10× lebih lambat (`0,1589 ms/sampel`) dan melewatkan lebih dari separuh kasus positif (`FN = 254`).
   - **Tabular ResNet** membutuhkan waktu latih paling lama (`9,19 s` untuk 17 epoch di CPU) namun inferensinya sangat cepat (`0,0168 ms/sampel`), dengan profil *trade-off* mirip Logistic Regression (*recall* tinggi, *precision* moderat).

4. **Error Analysis:**  
   - **Random Forest** mencatat `FN = 254` dan `FP = 208` (`TP = 198`, `TN = 1937`). Pada ambang batas `0,5`, probabilitas prediksi RF cenderung konservatif sehingga banyak kasus positif berprobabilitas `0,35–0,49` terklasifikasi negatif.
   - **Logistic Regression** (`FN = 138`, `FP = 513`) dan **Tabular ResNet** (`FN = 139`, `FP = 569`) jauh lebih agresif menangkap kelas positif (`TP = 314` dan `313`), namun konsekuensinya lebih banyak responden non-risiko yang ikut terjaring sebagai positif semu.
   - Pada contoh kasus sulit seperti indeks test `3`, `29`, dan `34`, ketiga model serentak memprediksi negatif (`0`) padahal label aktualnya positif (`1`), menandakan adanya kasus kecemasan yang tidak tercermin kuat melalui skor SWL/SPIN maupun durasi bermain saja.

5. **Overfitting/Underfitting & Generalization Gap:**  
   - **Random Forest:** `Train Macro-F1 = 0,9234` vs `Test Macro-F1 = 0,6775` → **Generalization gap `0,2459`**, menandakan *overfitting* moderat pada data latih akibat `min_samples_leaf=1` dan `max_depth=25`.
   - **Logistic Regression:** `Train Macro-F1 = 0,6591` vs `Test Macro-F1 = 0,6624` → **Generalization gap `-0,0033`**, menunjukkan generalisasi yang sangat stabil tanpa *overfitting*.
   - **Tabular ResNet:** `Train Macro-F1 = 0,6533` vs `Test Macro-F1 = 0,6429` → **Generalization gap `0,0104`**, membuktikan bahwa konfigurasi Exp-D (*Dropout 0.4*, *Weight Decay 2e-3*, *Early Stopping*) berhasil menekan *overfitting* secara efektif.

6. **Kesesuaian Inductive Bias:**  
   - Data psikometrik tabular ini didominasi oleh tiga fitur numerik utama (`SPIN_SWL_Ratio`, `SWL_T`, `SPIN_T`) yang menyumbang `>56%` total *importance* pada Random Forest dan memiliki hubungan monotonik/linear yang kuat dengan risiko kecemasan. Hal ini menjelaskan mengapa *inductive bias* linear pada **Logistic Regression** sudah sangat kompetitif (`ROC-AUC 0,7887`) dan **Random Forest** unggul dalam mempartisi ambang batas non-linear pada fitur-fitur dominan tersebut.
   - **Tabular ResNet** dengan kapasitas `72.193` parameter pada ukuran data `7.788` sampel tidak mengungguli model berbasis pohon maupun model linear, sesuai dengan literatur data tabular (Gorishniy et al., 2021) bahwa pada dataset tabular berukuran menengah dengan sinyal dominan berdimensi rendah, arsitektur berbasis pohon dan model linear terregularisasi sering kali lebih efisien daripada jaringan saraf dalam.

### 7.5 Umpan Balik Lifecycle (Iterasi L → M → O)

| Temuan dari Evaluasi [P] | Tahap yang Diperbaiki | Tindakan | Dampak / Rencana Terukur |
|---|---|---|---|
| **Random Forest** memiliki *Recall positif* rendah (`0,4381`, `FN = 254`) serta *generalization gap* besar (`0,2459`) | **[O]** Optimasi & **[M]** Desain | Penyetelan *decision threshold* pada **validation set** (tidak pada test set) serta pembatasan kompleksitas pohon (`min_samples_leaf` lebih besar / `max_depth` lebih dangkal) | Menurunkan *gap* train–test dari `~0,25` menuju `~0,10` serta meningkatkan *Recall positif* agar seimbang dengan *Precision* |
| **Tabular ResNet** & **Logistic Regression** memiliki *Precision positif* rendah (`0,3549` & `0,3797`) dengan *FP* tinggi (`569` & `513`) | **[O]** Optimasi & **[L]** Data | Kalibrasi probabilitas / penalaan `pos_weight` atau *threshold* pada **validation set**, serta eksplorasi fitur interaksi perilaku bermain tambahan | Mengurangi *False Positive* tanpa mengorbankan sensitivitas *screening* |
| Ketiga model gagal serentak pada sebagian kasus positif tertentu (mis. indeks test 3, 29, 34) | **[L]** Learning Problem / Data | Mengumpulkan variabel konteks non-gaming (riwayat stres akademik/kerja, kualitas tidur) untuk iterasi data berikutnya | Meningkatkan batas atas separabilitas kelas (`PR-AUC` & `ROC-AUC`) |

---

## 8. CONCLUSION

### 8.1 Kesimpulan Utama

**Model Terbaik:**  
- **Random Forest (Tuned)** meraih **Macro-F1 tertinggi (`0,6775`)** dan **Accuracy tertinggi (`82,21%`)** pada hold-out test set.
- **Logistic Regression (`C=0.01`)** meraih **Recall positif tertinggi (`69,47%`)**, **F1 positif tertinggi (`0,4910`)**, **ROC-AUC tertinggi (`0,7887`)**, dan **PR-AUC tertinggi (`0,4713`)** dengan generalisasi paling stabil (*gap* `-0,0033`).

**Alasan:**  
Dominasi fitur psikometrik kontinu (`SPIN_SWL_Ratio`, `SWL_T`, `SPIN_T`) menjadikan pemisahan linear terregularisasi (Logistic Regression) dan partisi berbasis pohon (Random Forest) sangat efektif pada data tabular berukuran menengah (`13.050` sampel), sementara Tabular ResNet membutuhkan lebih banyak data untuk melampaui model tabular klasik meski tetap mampu menyamai sensitivitas Recall baseline (`69,25%`).

**Pencapaian Goals (Bab 3.3):**  
- **Macro-F1 ≥ 0,65:** **Tercapai** oleh Random Forest (`0,6775`) dan Logistic Regression (`0,6624`).
- **ROC-AUC ≥ 0,78:** **Tercapai** oleh ketiga model (LR `0,7887`, RF `0,7879`, ResNet `0,7837`).
- **Recall kelas risiko tinggi ≥ 0,70:** **Hampir tercapai** oleh Logistic Regression (`0,6947`) dan Tabular ResNet (`0,6925`).
- **Identifikasi Top-5 Features & Integritas *Leakage-Free*:** **Tercapai** sepenuhnya tanpa melibatkan item `GAD1`–`GAD7` maupun `GAD_T`.

### 8.2 Key Insights

**Insight dari Data:**
- Faktor psikologis eksternal (**`SPIN_SWL_Ratio`**, **`SWL_T`**, dan **`SPIN_T`**) menyumbang lebih dari **56%** total *feature importance* Random Forest, jauh lebih dominan dibandingkan durasi jam bermain (`Hours`, `7,55%`) maupun usia (`Age`, `5,12%`).
- Pembersihan pencilan ekstrem (`Hours ≤ 84`) dan rekayasa rasio `SPIN_SWL_Ratio` membantu model menangkap risiko kecemasan tanpa kebocoran label.

**Insight dari Modeling:**
- Pada dataset tabular berukuran menengah dengan sinyal utama berdimensi rendah, model linear ber-regularisasi (`Logistic Regression`) dan *ensemble* pohon (`Random Forest`) tetap sangat kompetitif terhadap *Deep Learning* (`Tabular ResNet`).
- Penambahan `Dropout(0.4)`, `Weight Decay(2e-3)`, `ReduceLROnPlateau`, dan `Early Stopping` pada `05_deep_learning_optimization.ipynb` terbukti krusial untuk memangkas *overfitting* Tabular ResNet (*gap* turun menjadi `0,0104` pada test set).

### 8.3 Ringkasan per Tahap Lifecycle

| Tahap | Keputusan Kunci | Pelajaran |
|---|---|---|
| **L – Learning Problem** | Memfilter `accept == 'Accept'` & `Hours ≤ 84` (`13.050` sampel), menghapus `GAD1–GAD7`/`GAD_T`/`GADE`, membuat `SPIN_SWL_Ratio`, split stratified 60/20/20 (`seed=42`) | Pencegahan *label leakage* sejak awal membuat metrik evaluasi realistis dan dapat dipercaya untuk penapisan dini |
| **M – Model Design** | Membandingkan 3 paradigma kontras: Logistic Regression (linear), Random Forest (tree ensemble), dan Tabular ResNet (`72.193` parameter) | Perbedaan *inductive bias* menghasilkan profil *precision–recall* yang saling melengkapi |
| **O – Optimization** | `RandomizedSearchCV` 5-fold untuk ML; eksperimen 4 konfigurasi LR/BS/Dropout/WD + `ReduceLROnPlateau` + `EarlyStopping` untuk ResNet | Regularisasi bertahap (`Exp-D`) menjaga stabilitas konvergensi DL; `min_samples_leaf=1` pada RF menyebabkan *gap* latih–uji tinggi |
| **P – Predict & Evaluate** | Evaluasi satu kali pada hold-out test (`2.597` sampel) menggunakan Macro-F1, PR-AUC, ROC-AUC, Recall, dan *confusion matrix* | Memilih model terbaik tidak cukup hanya dari satu metrik; *trade-off* FN vs FP harus disesuaikan dengan kebutuhan *screening* |

### 8.4 Kontribusi Proyek

**Manfaat praktis:**  
Menyediakan prototipe penapisan awal (*early screening dashboard* melalui `app.py` berbasis Streamlit) yang cepat, non-invasif, dan membandingkan prediksi tiga model sekaligus untuk mendeteksi indikasi risiko kecemasan sedang–berat pada gamer online.

**Kontribusi terhadap SDGs:**  
Mendukung **SDG 3 Target 3.4** (*kesehatan mental dan kesejahteraan*) melalui instrumen edukasi dan pemantauan dini berbasis bukti. **Keterbatasan:** dataset berasal dari survei daring yang didominasi pemain PC/League of Legends di wilayah Barat, dan prediksi model (`GAD_T >= 10`) bersifat estimasi statistik untuk penapisan awal, **bukan diagnosis klinis**.

**Pembelajaran yang didapat:**  
Penerapan disiplin *ML Lifecycle (L-M-O-P)*—terutama isolasi *preprocessing* dari *validation/test set*, penanganan *class imbalance*, dan verifikasi *generalization gap*—jauh lebih menentukan keandalan model daripada sekadar mengejar arsitektur yang paling kompleks.

---

## 9. FUTURE WORK (Opsional)

**Data:**
- [x] Mengumpulkan lebih banyak data (khususnya responden lokal/beragam genre di luar PC & *League of Legends*)
- [x] Menambah variasi data (variabel kualitas tidur, dukungan sosial, dan beban akademik/pekerjaan)
- [ ] Feature engineering lebih lanjut

**Model:**
- [ ] Mencoba arsitektur DL yang lebih kompleks
- [x] Hyperparameter tuning lebih ekstensif (termasuk *threshold tuning* berbasis *validation set* dan kontrol *leaf* pada Random Forest)
- [x] Ensemble methods (combining models / *soft voting* terkalibrasi antara LR, RF, dan ResNet)
- [ ] Transfer learning dengan model yang lebih besar

**Deployment:**
- [ ] Membuat API (Flask/FastAPI)
- [x] Membuat web application (Streamlit sudah tersedia di `app.py`, dapat dikembangkan dengan *logging* versi model & kalibrasi probabilitas)
- [ ] Containerization dengan Docker
- [ ] Deploy ke cloud (Heroku, GCP, AWS)

**Optimization:**
- [ ] Model compression (pruning, quantization)
- [ ] Improving inference speed
- [ ] Reducing model size

---

## 10. REPRODUCIBILITY (WAJIB)

### 10.1 GitHub Repository

**Link Repository:** https://github.com/akbrvdv/kel2_datascience_uasproject

**Kelengkapan Repository:**
- ✅ Notebook Jupyter dengan hasil eksekusi lengkap (`notebooks/01` s.d. `06`)
- ✅ Aplikasi interaktif Streamlit (`app.py`)
- ✅ `requirements.txt` dengan versi pustaka terpin
- ✅ `README.md` dokumentasi lengkap siklus L-M-O-P
- ✅ Struktur folder terorganisir (`data/`, `notebooks/`, `outputs/`, `reports/figures/`)
- ✅ `.gitignore` untuk mengecualikan artefak sementara/environment

**Struktur folder proyek:**
```text
kel2_datascience_uasproject/
├── .streamlit/
│   └── config.toml
├── artikel/
│   └── 1782-Article Text-7428-1-10-20240504.pdf
├── data/
│   └── GamingStudy_data.csv
├── notebooks/
│   ├── 01_learning_problem_eda.ipynb          # [L]
│   ├── 02_data_preparation.ipynb              # [L]
│   ├── 03_model_design_baseline_m1.ipynb      # [M]
│   ├── 03_model_design_advanced_m1.ipynb      # [M]
│   ├── 04_deep_learning_design.ipynb          # [M]
│   ├── 04_tuning_baseline_ml.ipynb            # [O]
│   ├── 04_tuning_advanced_ml.ipynb            # [O]
│   ├── 05_deep_learning_optimization.ipynb    # [M+O]
│   └── 06_predict_evaluate_finalization.ipynb # [P]
├── outputs/
│   ├── deep_learning/                         # checkpoint .pt, preprocessor, riwayat & ringkasan DL
│   ├── evaluation/                            # test_metrics.csv, confusion_matrices.json, feature importance
│   └── models/                                # logistic_regression.joblib, random_forest.joblib
├── reports/
│   └── figures/                               # visualisasi kurva training, confusion matrix, perbandingan & feature importance
├── app.py                                     # aplikasi Streamlit untuk demo prediksi & evaluasi
├── requirements.txt
├── .gitignore
└── README.md
```

### 10.2 Environment & Dependencies

**Main Libraries & Versions (sesuai `requirements.txt`):**
```text
numpy==2.5.5
pandas==3.1.2
scikit-learn==1.9.1
joblib==1.6.0
matplotlib==3.11.2
streamlit==1.68.0
--extra-index-url https://download.pytorch.org/whl/cpu
torch==2.15.0+cpu
nbformat==5.11.1
nbclient==0.11.0
ipykernel==7.4.0
```

### 10.3 Reproducibility Checklist
- [x] Random seed ditetapkan (`42`) di seluruh proses (`numpy`, `random`, `torch`, `train_test_split`, `StratifiedKFold`, model ML)
- [x] Seluruh notebook (`01`–`06`) telah dijalankan dengan output tersimpan
- [x] Test set (`2.597` sampel) terisolasi dan hanya dipakai satu kali pada evaluasi akhir di `06_predict_evaluate_finalization.ipynb`
- [x] Versi library tercatat di `requirements.txt`

---

### Demo Aplikasi Streamlit (`app.py`)

**Cara mencoba dengan data nyata:**
1. Jalankan aplikasi dengan perintah `streamlit run app.py`.
2. Di sidebar, pilih **Baris validation nyata**, pilih baris, lalu klik **Prediksi risiko**. Fitur baris ditampilkan, sedangkan label dan identitas responden tidak ditampilkan.
3. Hasil menampilkan kategori tiap model dan kategori akhir dari rata-rata probabilitas ketiga model. Label 1 berarti `GAD_T >= 10`, bukan skor diagnosis.
4. Pilih **Isi manual** untuk memasukkan fitur pemain usia 18–63, atau **Unggah CSV** untuk memprediksi beberapa baris. Kolom yang diperlukan mencakup `Hours`, `streams`, `Age`, `SWL_T`, `SPIN_T`, `Narcissism`, `Platform`, `Gender`, `Work`, `Degree`, `Game`/`Game_Clean`, `Playstyle`/`Playstyle_Clean`, dan `whyplay`/`whyplay_Clean`. Jangan sertakan item GAD atau kolom target.
5. Tab **Penjelasan** menampilkan koefisien Logistic Regression dan feature importance Random Forest. Tab **Evaluasi Model** menampilkan metrik test set, confusion matrix, kurva ROC, dan loss ResNet dari notebook 06. Evaluasi test set hanya untuk pelaporan akhir.

## DAFTAR PUSTAKA

Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324

Divyansh22. (n.d.). *Online gaming anxiety data* [Data set]. Kaggle. https://www.kaggle.com/datasets/divyansh22/online-gaming-anxiety-data

Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.

Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). Revisiting deep learning models for tabular data. *Advances in Neural Information Processing Systems (NeurIPS 2021)*, 34, 18932–18943.

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 770–778).

Karthik, M. A., & Ashokkumar, S. (2023). Predicting the link between online gaming and mental disorders in youth: RNN vs J48 decision tree. *Proceedings of the International Conference on Health Informatics*, 403–408. SciTePress. https://doi.org/10.5220/0012504900003739

Latubessy, A., Wardoyo, R., Musdholifah, A., & Kusrohmaniah, S. (2024). Fine tuning attribute weighted naïve Bayes model for detecting anxiety disorder levels of online gamers. *International Journal of Electrical and Computer Engineering*, 14(3), 3277–3286. https://doi.org/10.11591/ijece.v14i3.pp3277-3286

Latubessy, A., Wardoyo, R., Musdholifah, A., & Kusrohmaniah, S. (2025). Fine-tuned attribute weighted naïve Bayes with modified partial instances reduction for gaming disorder classification. *HighTech and Innovation Journal*, 6(1), 1–14. https://doi.org/10.28991/HIJ-2025-06-01-05

Spitzer, R. L., Kroenke, K., Williams, J. B. W., & Löwe, B. (2006). A brief measure for assessing generalized anxiety disorder: The GAD-7. *Archives of Internal Medicine*, 166(10), 1092–1097. https://doi.org/10.1001/archinte.166.10.1092
