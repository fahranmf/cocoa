# PRODUCT REQUIREMENTS DOCUMENT (PRD)

# Pengembangan Minority-Aware Channel-Spatial Disagreement Regularization pada MobileNetV2-CBAM untuk Klasifikasi Penyakit Buah Kakao

**Versi:** 1.0  
**Status:** Draft – Research Development  
**Framework:** PyTorch  
**Environment:** Kaggle Notebook  
**Hardware:** NVIDIA Tesla T4  
**Bahasa Pemrograman:** Python

---

## 1. Pendahuluan

### 1.1 Latar Belakang

Penelitian ini berfokus pada pengembangan model klasifikasi citra untuk mengidentifikasi kondisi kesehatan buah kakao ke dalam tiga kategori, yaitu Healthy, Black Pod Rot, dan Monilia.

Model dasar yang digunakan adalah MobileNetV2, sebuah arsitektur Convolutional Neural Network (CNN) yang dirancang agar efisien dari sisi komputasi. Untuk meningkatkan kemampuan model dalam memperhatikan informasi visual yang relevan, penelitian ini mengintegrasikan Convolutional Block Attention Module (CBAM) ke dalam arsitektur MobileNetV2.

Selain penggunaan mekanisme attention, penelitian ini mengusulkan pendekatan Minority-Aware Channel-Spatial Disagreement Regularization (MCSDR). Pendekatan tersebut dirancang untuk mengatur tingkat perbedaan antara representasi perhatian channel dan spatial dengan mempertimbangkan ketidakseimbangan jumlah data antar kelas.

Penelitian dilakukan melalui perbandingan beberapa konfigurasi model untuk mengetahui pengaruh integrasi CBAM dan MCSDR terhadap performa klasifikasi penyakit buah kakao.

### 1.2 Tujuan Penelitian

Tujuan pengembangan penelitian ini adalah:

1. Mengimplementasikan MobileNetV2 untuk klasifikasi penyakit buah kakao.
2. Mengintegrasikan CBAM pada MobileNetV2 untuk memanfaatkan mekanisme channel dan spatial attention.
3. Mengembangkan MCSDR sebagai pendekatan regularisasi yang mempertimbangkan ketidakseimbangan kelas.
4. Mengevaluasi pengaruh MCSDR terhadap performa klasifikasi, khususnya pada kelas minoritas.
5. Membandingkan performa model berdasarkan metrik evaluasi klasifikasi dan efisiensi komputasi.

### 1.3 Ruang Lingkup

Penelitian dibatasi pada:

- Klasifikasi citra buah kakao ke dalam tiga kelas.
- Penggunaan arsitektur MobileNetV2 sebagai backbone.
- Integrasi CBAM sebagai mekanisme attention.
- Pengembangan MCSDR sebagai komponen regularisasi tambahan.
- Penggunaan dataset citra yang telah dikumpulkan dari beberapa sumber.
- Eksperimen menggunakan PyTorch pada Kaggle Notebook.
- Evaluasi menggunakan data training, validation, dan testing yang dipisahkan secara terstruktur.

Penelitian ini tidak mencakup pengembangan aplikasi diagnosis penyakit, deteksi lokasi penyakit pada citra, segmentasi lesi, maupun implementasi sistem produksi.

---

## 2. Dataset

### 2.1 Sumber Dataset

Dataset merupakan gabungan citra buah kakao dari beberapa sumber. Informasi sumber asli setiap gambar perlu dipertahankan apabila dapat ditelusuri melalui metadata atau dokumentasi dataset.

Struktur direktori:

```text
cocoa-dataset/
├── healthy/
├── black_pod_rot/
└── monilia/
```

### 2.2 Distribusi Dataset Awal

Berdasarkan pemeriksaan awal, dataset memiliki distribusi sebagai berikut:

| Kelas | Jumlah Citra |
|---|---:|
| Healthy | 1.807 |
| Black Pod Rot | 1.694 |
| Monilia | 770 |
| **Total** | **4.271** |

Kondisi distribusi tersebut menunjukkan adanya ketidakseimbangan kelas, dengan Monilia sebagai kelas yang memiliki jumlah citra paling sedikit.

### 2.3 Pemeriksaan dan Pembersihan Dataset

Tahapan pembersihan dataset meliputi:

1. Pemeriksaan struktur direktori dan jumlah citra.
2. Identifikasi pola nama file untuk membantu audit dataset.
3. Identifikasi duplikasi menggunakan SHA-256.
4. Pemeriksaan kemungkinan konflik label.
5. Pemeriksaan duplikasi visual menggunakan perceptual hashing (pHash).
6. Penghapusan duplikasi yang telah diverifikasi.

Hasil pemeriksaan SHA-256:

| Keterangan | Jumlah |
|---|---:|
| Total file awal | 4.271 |
| Gambar unik | 3.890 |
| File duplikat berlebih | 381 |
| Kelompok duplikat | 376 |
| Konflik label | 0 |

### 2.4 Distribusi Dataset Setelah Deduplikasi SHA-256

| Kelas | Jumlah Citra |
|---|---:|
| Healthy | 1.642 |
| Black Pod Rot | 1.478 |
| Monilia | 770 |
| **Total** | **3.890** |

Jumlah tersebut merupakan hasil sementara setelah deduplikasi SHA-256. Pemeriksaan pHash dan validasi akhir dataset masih menjadi tahapan lanjutan.

### 2.5 Pembagian Dataset

Dataset direncanakan dibagi menggunakan rasio:

- Training: 70%
- Validation: 15%
- Testing: 15%

Pembagian dilakukan dengan mempertahankan proporsi setiap kelas melalui stratified splitting.

Ketentuan:

- Dataset yang sudah dibersihkan menjadi dasar pembagian.
- Manifest pembagian disimpan agar dapat digunakan kembali pada seluruh eksperimen.
- Data validation digunakan untuk pemilihan konfigurasi dan pemantauan proses training.
- Data testing hanya digunakan untuk evaluasi akhir.
- Gambar yang diketahui berasal dari objek atau sesi pengambilan yang sama harus dipertimbangkan sebagai satu kelompok untuk mencegah data leakage.
- Apabila informasi sumber tersedia, distribusinya perlu diaudit pada setiap subset.

---

## 3. Teknologi dan Lingkungan Pengembangan

### 3.1 Bahasa dan Framework

| Komponen | Teknologi |
|---|---|
| Bahasa pemrograman | Python |
| Deep learning framework | PyTorch |
| Computer vision | Torchvision |
| Image processing | Pillow |
| Dataset processing | Pandas, NumPy |
| Evaluasi model | Scikit-learn |
| Visualisasi | Matplotlib |
| Experiment environment | Kaggle Notebook |

### 3.2 Spesifikasi Lingkungan

Spesifikasi environment yang telah teridentifikasi:

| Komponen | Spesifikasi |
|---|---|
| PyTorch | 2.11.0+cu130 |
| Torchvision | 0.26.0+cu130 |
| CUDA | 13.0 |
| GPU | NVIDIA Tesla T4 |
| Environment | Kaggle Notebook |

### 3.3 Reproducibility

Penelitian menggunakan random seed 42 sebagai konfigurasi awal untuk mengontrol proses randomisasi.

Pengaturan reproducibility mencakup:

- Python random seed.
- NumPy random seed.
- PyTorch CPU seed.
- PyTorch CUDA seed.
- Pengaturan deterministic pada cuDNN.
- Penyimpanan konfigurasi dan manifest dataset.

Eksperimen akhir direncanakan menggunakan beberapa random seed untuk memperoleh hasil yang lebih representatif.

---

## 4. Arsitektur Model

### 4.1 Model Utama

Penelitian menggunakan tiga konfigurasi model utama:

**E1 – MobileNetV2**

Model baseline yang menggunakan arsitektur MobileNetV2 tanpa CBAM dan MCSDR.

**E2 – MobileNetV2-CBAM**

Model MobileNetV2 yang telah diintegrasikan dengan Convolutional Block Attention Module.

**E3 – MobileNetV2-CBAM-MCSDR**

Model utama yang diusulkan, yaitu MobileNetV2 dengan CBAM dan tambahan Minority-Aware Channel-Spatial Disagreement Regularization.

### 4.2 MobileNetV2

MobileNetV2 digunakan sebagai backbone utama untuk mengekstraksi fitur citra.

Model menggunakan pretrained weights dari ImageNet sebagai inisialisasi parameter awal.

Tahapan utama:

1. Input citra berukuran 224 × 224.
2. Ekstraksi fitur menggunakan MobileNetV2.
3. Global Average Pooling.
4. Dropout.
5. Fully Connected Layer.
6. Output klasifikasi tiga kelas.

### 4.3 Convolutional Block Attention Module

CBAM digunakan untuk meningkatkan representasi fitur melalui dua mekanisme perhatian:

**Channel Attention**

Mengidentifikasi tingkat kepentingan setiap channel fitur berdasarkan informasi global dari feature map.

**Spatial Attention**

Mengidentifikasi lokasi spasial yang dianggap relevan berdasarkan informasi channel.

CBAM diterapkan setelah feature extraction MobileNetV2, sebelum tahap Global Average Pooling.

Output CBAM digunakan sebagai representasi fitur untuk proses klasifikasi.

---

## 5. Proposed Method: MCSDR

### 5.1 Konsep MCSDR

Minority-Aware Channel-Spatial Disagreement Regularization merupakan pendekatan regularisasi yang diusulkan untuk mengatur perbedaan antara informasi spasial yang dihasilkan melalui representasi channel dan spatial attention.

Pendekatan ini juga mempertimbangkan distribusi kelas dengan memberikan bobot regularisasi lebih besar kepada kelas yang memiliki jumlah sampel lebih sedikit.

MCSDR tidak menggantikan classification loss, melainkan digunakan sebagai komponen tambahan dalam fungsi loss model.

### 5.2 Channel-Induced Spatial Activation

Misalkan feature map setelah channel attention adalah:

\[
F_c \in \mathbb{R}^{B \times C \times H \times W}
\]

Peta aktivasi spasial yang berasal dari representasi channel dihitung menggunakan rata-rata nilai absolut pada dimensi channel:

\[
A_c(h,w)=\frac{1}{C}\sum_{k=1}^{C}|F_c(k,h,w)|
\]

### 5.3 Spatial Attention Map

Peta perhatian spasial diperoleh dari mekanisme spatial attention CBAM:

\[
A_s=M_s(F_c)
\]

Kedua peta kemudian diubah menjadi distribusi probabilitas spasial menggunakan softmax:

\[
P_c=Softmax(Flatten(A_c))
\]

\[
P_s=Softmax(Flatten(A_s))
\]

### 5.4 Jensen-Shannon Divergence

Perbedaan antara distribusi channel-induced spatial activation dan spatial attention dihitung menggunakan Jensen-Shannon Divergence.

Distribusi rata-rata:

\[
M=\frac{P_c+P_s}{2}
\]

Jensen-Shannon Divergence:

\[
JSD(P_c,P_s)=
\frac{1}{2}KL(P_c\|M)
+
\frac{1}{2}KL(P_s\|M)
\]

Normalisasi disagreement:

\[
D=\frac{JSD(P_c,P_s)}{\ln 2}
\]

Nilai D secara teoritis berada pada rentang 0 hingga 1.

### 5.5 Bounded Disagreement Penalty

MCSDR menggunakan batas bawah dan batas atas untuk mengatur disagreement agar berada pada rentang yang ditentukan.

\[
L_{dis}=
\max(0,\delta_{min}-D)^2
+
\max(0,D-\delta_{max})^2
\]

Dengan demikian, regularisasi memberikan penalti ketika disagreement terlalu rendah atau terlalu tinggi.

Nilai batas awal yang direncanakan:

- δ_min = 0,05
- δ_max = 0,25

Nilai tersebut masih berupa hipotesis awal dan perlu dievaluasi melalui eksperimen pada data training dan validation.

### 5.6 Minority-Aware Class Weighting

Bobot kelas dihitung berdasarkan jumlah sampel training:

\[
w_c=
\frac{N_c^{-\alpha}}
{\frac{1}{K}\sum_{j=1}^{K}N_j^{-\alpha}}
\]

Keterangan:

- \(N_c\): jumlah sampel kelas c.
- \(K\): jumlah kelas.
- \(\alpha\): parameter pengendali pengaruh ketidakseimbangan kelas.

Nilai awal alpha:

\[
\alpha=0,5
\]

### 5.7 MCSDR Loss

Regularisasi MCSDR dihitung berdasarkan bobot kelas setiap sampel:

\[
L_{MCSDR}=
\frac{1}{B}
\sum_{i=1}^{B}
w_{y_i}L_{dis}^{(i)}
\]

### 5.8 Total Loss

Fungsi loss keseluruhan menggunakan kombinasi Cross Entropy Loss dan MCSDR:

\[
L_{total}=L_{CE}+\lambda L_{MCSDR}
\]

Keterangan:

- \(L_{CE}\): Cross Entropy Loss.
- \(L_{MCSDR}\): Minority-Aware Channel-Spatial Disagreement Regularization.
- \(\lambda\): koefisien pengendali kontribusi regularisasi.

Nilai awal lambda:

\[
\lambda=0,05
\]

Nilai lambda akan dievaluasi melalui eksperimen dan tuning berdasarkan performa validation.

---

## 6. Konfigurasi Training

Konfigurasi awal eksperimen:

| Parameter | Nilai |
|---|---|
| Input image size | 224 × 224 |
| Batch size | 32 |
| Epoch maksimum | 50 |
| Optimizer | Adam |
| Learning rate | 0,0001 |
| Weight decay | 0,0001 |
| Dropout | 0,2 |
| Random seed awal | 42 |
| Early stopping patience | 8 |
| Scheduler | ReduceLROnPlateau |
| Pretrained weights | ImageNet |
| Classification loss | Cross Entropy Loss |

### 6.1 Data Augmentation

Augmentasi hanya diterapkan pada data training.

Konfigurasi awal:

- Resize 224 × 224.
- Random Horizontal Flip dengan probabilitas 0,5.
- Random Rotation maksimal 15 derajat.
- Color Jitter brightness 0,15.
- Color Jitter contrast 0,15.
- Color Jitter saturation 0,10.
- Color Jitter hue 0,02.
- Normalisasi menggunakan mean dan standard deviation ImageNet.

Validation dan testing tidak menggunakan augmentasi acak.

---

## 7. Rancangan Eksperimen

### 7.1 Eksperimen Utama

| Kode | Model | Keterangan |
|---|---|---|
| E1 | MobileNetV2 | Baseline |
| E2 | MobileNetV2-CBAM | Baseline dengan attention |
| E3 | MobileNetV2-CBAM-MCSDR | Model usulan |

Seluruh model menggunakan dataset split yang sama, preprocessing yang konsisten, serta inisialisasi pretrained weights yang setara.

### 7.2 Ablation Study

Untuk mengetahui kontribusi masing-masing komponen MCSDR, dilakukan eksperimen tambahan:

| Kode | Konfigurasi | Tujuan |
|---|---|---|
| A1 | MobileNetV2-CBAM | Baseline CBAM |
| A2 | CBAM + Minority Weighting | Menguji pengaruh bobot kelas |
| A3 | CBAM + Disagreement | Menguji pengaruh disagreement regularization |
| A4 | CBAM + MCSDR lengkap | Menguji kombinasi seluruh komponen |

Ablation study dilakukan menggunakan pengaturan eksperimen yang konsisten agar kontribusi setiap komponen dapat dianalisis.

### 7.3 Hyperparameter Tuning

Parameter yang direncanakan untuk dievaluasi:

**Alpha:**
- 0,25
- 0,50
- 0,75

**Lambda:**
- 0,01
- 0,05
- 0,10
- 0,50

**Batas disagreement:**
- Dievaluasi berdasarkan distribusi disagreement pada training dan validation.
- Tidak ditentukan menggunakan informasi dari test set.

Konfigurasi akhir dipilih berdasarkan performa validation, terutama Macro F1-Score dan performa kelas minoritas.

---

## 8. Evaluasi Model

### 8.1 Metrik Evaluasi

Evaluasi model menggunakan:

1. Accuracy
2. Precision
3. Recall
4. F1-Score
5. Macro Precision
6. Macro Recall
7. Macro F1-Score
8. Confusion Matrix
9. Inference Time

### 8.2 Fokus Evaluasi

Karena dataset memiliki ketidakseimbangan kelas, Macro F1-Score menjadi salah satu metrik utama.

Selain itu, performa kelas Monilia perlu dianalisis secara khusus untuk mengetahui apakah pendekatan minority-aware memberikan peningkatan pada kelas minoritas.

### 8.3 Evaluasi Efisiensi

Efisiensi model dievaluasi melalui:

- Jumlah parameter model.
- Waktu inference.
- Ukuran model.
- Penggunaan perangkat komputasi.

Pengukuran inference dilakukan dengan prosedur yang konsisten, termasuk warm-up dan sinkronisasi CUDA ketika menggunakan GPU.

### 8.4 Repeated Experiments

Eksperimen akhir direncanakan menggunakan minimal tiga random seed.

Hasil evaluasi disajikan dalam bentuk rata-rata dan standar deviasi untuk mengetahui kestabilan performa model.

---

## 9. Struktur Proyek

Struktur direktori yang direncanakan:

```text
cocoa-mcsdr/
│
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_dataset_preprocessing.ipynb
│   ├── 03_model_development.ipynb
│   ├── 04_main_experiments.ipynb
│   └── 05_ablation_study.ipynb
│
├── configs/
│   └── experiment_config.py
│
├── src/
│   ├── datasets/
│   │   ├── cocoa_dataset.py
│   │   └── transforms.py
│   │
│   ├── models/
│   │   ├── mobilenetv2.py
│   │   └── cbam.py
│   │
│   ├── losses/
│   │   └── mcsdr_loss.py
│   │
│   ├── training/
│   │   ├── trainer.py
│   │   └── metrics.py
│   │
│   └── evaluation/
│       ├── evaluator.py
│       └── visualization.py
│
├── data/
│   └── manifests/
│       ├── train.csv
│       ├── val.csv
│       └── test.csv
│
├── experiments/
│   ├── checkpoints/
│   ├── histories/
│   ├── metrics/
│   └── figures/
│
├── PRD.md
└── README.md
```

Struktur tersebut merupakan rancangan organisasi kode. Dataset asli tetap dikelola melalui Kaggle Input dan tidak perlu disalin seluruhnya ke repository.

---

## 10. Kriteria Keberhasilan

Penelitian dianggap berhasil dilaksanakan apabila:

1. Seluruh dataset telah melalui proses pemeriksaan dan pembersihan.
2. Dataset terbagi menjadi training, validation, dan testing tanpa kebocoran data yang diketahui.
3. Model MobileNetV2 dan MobileNetV2-CBAM berhasil diimplementasikan.
4. MCSDR berhasil diintegrasikan ke dalam proses training.
5. Seluruh eksperimen utama dan ablation study berhasil dijalankan.
6. Hasil evaluasi tersedia untuk seluruh konfigurasi model.
7. Performa kelas minoritas dapat dianalisis secara terukur.
8. Hasil eksperimen dapat direproduksi melalui konfigurasi dan manifest yang disimpan.

Peningkatan performa model usulan terhadap baseline merupakan hipotesis penelitian yang harus dibuktikan melalui hasil eksperimen, bukan diasumsikan sebagai hasil yang pasti.

---

## 11. Risiko dan Mitigasi

| Risiko | Mitigasi |
|---|---|
| Ketidakseimbangan kelas | Menggunakan minority-aware weighting pada MCSDR |
| Duplikasi gambar | SHA-256 dan perceptual hashing |
| Data leakage | Audit sumber, objek, dan kelompok gambar |
| Overfitting | Data augmentation, dropout, early stopping |
| Ketidakstabilan regularisasi | Evaluasi distribusi disagreement dan tuning parameter |
| Keterbatasan GPU | Batch size dan optimasi penggunaan memori |
| Hasil eksperimen tidak konsisten | Repeated experiments dengan beberapa seed |
| Performa kelas minoritas rendah | Analisis Macro F1 dan metrik per kelas |

---

## 12. Status Pengembangan

| Tahapan | Status |
|---|---|
| Pemeriksaan environment Kaggle | Selesai |
| Pemeriksaan struktur dataset | Selesai |
| Identifikasi pola nama file | Selesai |
| Pemeriksaan duplikasi SHA-256 | Selesai |
| Deduplikasi dataset | Selesai |
| Pemeriksaan duplikasi pHash | Belum dilakukan |
| Finalisasi dataset | Menunggu |
| Dataset splitting | Belum dilakukan |
| Implementasi MobileNetV2 | Belum dilakukan |
| Implementasi CBAM | Belum dilakukan |
| Implementasi MCSDR | Belum dilakukan |
| Training eksperimen utama | Belum dilakukan |
| Ablation study | Belum dilakukan |
| Evaluasi akhir | Belum dilakukan |

---

## 13. Catatan Penelitian

MCSDR merupakan metode yang diusulkan dalam penelitian ini. Formulasi, parameter, dan mekanisme regularisasinya masih perlu divalidasi melalui studi literatur dan eksperimen.

Klaim mengenai efektivitas, keunggulan, maupun kontribusi metode tidak boleh ditetapkan sebelum hasil pengujian diperoleh.

Seluruh hasil penelitian harus dilaporkan berdasarkan eksperimen aktual, termasuk apabila metode yang diusulkan tidak memberikan peningkatan performa terhadap model baseline.