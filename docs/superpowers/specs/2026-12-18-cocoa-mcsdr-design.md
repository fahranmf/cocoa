# Desain Proyek: Minority-Aware Channel-Spatial Disagreement Regularization pada MobileNetV2-CBAM untuk Klasifikasi Penyakit Buah Kakao

**Tanggal:** 18 Desember 2026  
**Status:** Disetujui untuk masuk tahap implementation plan  
**Framework:** PyTorch  
**Environment utama:** Kaggle Notebook (NVIDIA Tesla T4)  
**Bahasa:** Python  
**Dokumen acuan:** `PRD.md`

---

## 1. Ringkasan dan Tujuan

Proyek ini membangun pipeline riset end-to-end dari nol untuk membandingkan tiga konfigurasi model pada klasifikasi citra buah kakao ke dalam tiga kelas: `healthy`, `black_pod_rot`, dan `monilia`.

Konfigurasi utama:

| Kode | Model | Loss |
|---|---|---|
| E1 | MobileNetV2 | Cross Entropy |
| E2 | MobileNetV2-CBAM | Cross Entropy |
| E3 | MobileNetV2-CBAM | Cross Entropy + MCSDR |

Pipeline mencakup audit dataset, deduplikasi, pembentukan grup anti-leakage, split train/validation/test, implementasi model dan loss, training, hyperparameter tuning, ablation study, repeated experiments, evaluasi metrik, dan benchmark efisiensi.

Tujuan akhirnya bukan membuktikan bahwa MCSDR lebih baik, melainkan menyediakan eksperimen yang adil, reproducible, dan dapat diaudit untuk menguji hipotesis tersebut. Hasil negatif tetap dilaporkan.

### 1.1 Non-goals

- Tidak membangun aplikasi diagnosis, API produksi, atau antarmuka pengguna.
- Tidak melakukan deteksi lokasi penyakit, segmentasi lesi, atau object detection.
- Tidak menambah dataset eksternal di luar dataset yang sudah tersedia.
- Tidak mengeksplorasi arsitektur lain di luar E1, E2, E3, dan ablation A1-A4.
- Tidak menggunakan test set untuk pemilihan model, tuning, atau keputusan desain.

---

## 2. Kondisi Awal dan Keputusan yang Sudah Disepakati

### 2.1 Kondisi awal

- Folder proyek belum merupakan git repository dan belum memiliki kode implementasi.
- `cocoa_dataset/` berisi 4.271 file mentah:
  - `healthy`: 1.807
  - `black_pod_rot`: 1.694
  - `monilia`: 770
- Angka 3.890 gambar unik di PRD adalah hasil deduplikasi SHA-256 sebelumnya, tetapi belum terwujud sebagai manifest atau folder bersih di proyek ini. Dataset mentah akan diproses ulang dari nol.
- Prefix sumber yang terlihat dari nama file: `bryan`, `cocoa3`, `nyarko`, `serrano`, `ID`, dan `monilia`.
- Tidak ada metadata objek/sesi tambahan. Grup anti-leakage akan dibentuk secara heuristic dari nama file dan pHash.

### 2.2 Keputusan yang disepakati

1. **Cakupan rilis pertama:** full end-to-end, termasuk E1-E3, ablation A1-A4, tuning, repeated seeds, evaluasi, dan benchmark efisiensi.
2. **Kaggle:** internet aktif untuk mengunduh pretrained ImageNet weights; kode modular di `src/` diunggah sebagai Kaggle Dataset; notebook 01-05 menjadi thin runner.
3. **Anti-leakage:** heuristic nama file + pHash; tidak memakai metadata grup eksternal.
4. **Eksekusi:** boleh lintas sesi Kaggle, dengan checkpoint dan resume.
5. **Ablation A2:** `CBAM + weighted CE`, memakai bobot kelas minority-aware.
6. **Arsitektur kode:** modular package + config-driven runner + resumable experiment registry.

---

## 3. Prinsip Desain

1. **Raw data immutable.** File di `cocoa_dataset/` tidak pernah dihapus atau ditimpa. Pembersihan diwujudkan sebagai manifest dan daftar exclusion.
2. **Satu sumber kebenaran.** Semua eksperimen memakai manifest split yang sama dan checksum yang sama.
3. **Test set terkunci.** Hanya tahap evaluasi final yang boleh membaca `test.csv`.
4. **Semua run dapat dilacak.** Config, seed, versi kode, checksum manifest, metrik, dan artefak tersimpan per run.
5. **Notebook tipis.** Logic inti ada di package yang dapat diuji lokal di CPU; notebook untuk orkestrasi dan visualisasi.
6. **Gagal cepat dan jelas.** Input tidak valid, split bocor, atau loss tidak stabil harus menghasilkan error yang dapat ditindaklanjuti.
7. **Tidak ada klaim tanpa hasil.** Pemilihan konfigurasi hanya memakai validation; test hanya untuk laporan akhir.

---

## 4. Arsitektur dan Struktur Proyek

```text
cocoa/
├── configs/
│   ├── base.yaml
│   ├── experiments/
│   │   ├── e1_mobilenetv2.yaml
│   │   ├── e2_mobilenetv2_cbam.yaml
│   │   ├── e3_mobilenetv2_cbam_mcsdr.yaml
│   │   ├── a2_weighted_ce.yaml
│   │   └── a3_uniform_disagreement.yaml
│   ├── sweeps/
│   │   ├── tuning_alpha_lambda.yaml
│   │   └── tuning_bounds.yaml
│   └── final/
│       └── final_seeds.yaml
│
├── src/cocoa_mcsdr/
│   ├── __init__.py
│   ├── config.py
│   ├── data/
│   │   ├── audit.py
│   │   ├── dedupe.py
│   │   ├── grouping.py
│   │   ├── split.py
│   │   ├── dataset.py
│   │   └── transforms.py
│   ├── models/
│   │   ├── mobilenetv2.py
│   │   └── cbam.py
│   ├── losses/
│   │   └── mcsdr.py
│   ├── training/
│   │   ├── engine.py
│   │   ├── metrics.py
│   │   └── checkpoint.py
│   ├── evaluation/
│   │   ├── evaluator.py
│   │   ├── efficiency.py
│   │   └── visualization.py
│   ├── experiments/
│   │   ├── registry.py
│   │   ├── runner.py
│   │   └── aggregate.py
│   └── utils/
│       ├── seed.py
│       ├── workspace.py
│       ├── io.py
│       └── logging.py
│
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_dataset_preprocessing.ipynb
│   ├── 03_model_development.ipynb
│   ├── 04_main_experiments.ipynb
│   └── 05_ablation_study.ipynb
│
├── tests/
│   ├── test_audit_dedupe.py
│   ├── test_grouping_split.py
│   ├── test_dataset_transforms.py
│   ├── test_cbam.py
│   ├── test_mcsdr.py
│   ├── test_models.py
│   ├── test_metrics.py
│   ├── test_engine_registry.py
│   └── test_pipeline_smoke.py
│
├── docs/superpowers/specs/
├── artifacts/                # runtime, gitignored
│   ├── manifests/
│   ├── runs/
│   └── reports/
│
├── pyproject.toml
├── .gitignore
├── PRD.md
└── README.md
```

Catatan:

- Package diberi namespace `cocoa_mcsdr` agar tidak bentrok dengan modul umum seperti `models` atau `datasets`.
- `artifacts/` dan `cocoa_dataset/` tidak masuk git.
- `notebooks/` tidak menyimpan checkpoint atau output besar; semua artefak ke `artifacts/`.

### 4.1 Pembagian tanggung jawab notebook

| Notebook | Tanggung jawab |
|---|---|
| `01_dataset_exploration.ipynb` | Audit raw dataset, statistik kelas/sumber, deteksi duplikat SHA-256 dan pHash, analisis sensitivitas threshold, plot sampel. |
| `02_dataset_preprocessing.ipynb` | Cleaning berbasis manifest, pembentukan grup, split 70/15/15, validasi anti-leakage, penulisan manifest. |
| `03_model_development.ipynb` | Smoke test model E1/E2/E3, CBAM, MCSDR, metrics, satu mini-epoch di GPU, cek checkpoint. |
| `04_main_experiments.ipynb` | Tuning alpha/lambda/bounds, pemilihan konfigurasi final, E1-E3 repeated seeds, evaluasi test final, benchmark efisiensi, tabel/plot utama. |
| `05_ablation_study.ipynb` | A1-A4, reuse run E2/E3 sebagai A1/A4, run A2/A3, agregasi dan plot ablation. |

---

## 5. Data Pipeline

### 5.1 Audit dataset

Audit dijalankan oleh `data/audit.py` dan ditampilkan di notebook 01.

Untuk setiap file:

- Path relatif, nama file, ukuran file.
- Label dari nama folder.
- Source dari prefix nama file.
- Hash SHA-256.
- pHash 64-bit.
- Dimensi gambar.
- Status dapat dibaca/tidak.
- Pola nama file yang dikenali.

pHash dihitung dengan langkah deterministik:

1. Konversi ke grayscale.
2. Resize ke 32×32 dengan LANCZOS.
3. DCT-II.
4. Ambil blok low-frequency 8×8; koefisien DC diabaikan dengan menetapkannya ke 0.
5. Bandingkan koefisien dengan median.
6. Simpan sebagai 64-bit integer.

Output audit:

- `artifacts/manifests/audit_samples.csv`
- `artifacts/manifests/sha_groups.csv`
- `artifacts/manifests/phash_clusters.csv`
- `artifacts/manifests/audit_summary.json`
- Tabel/plot di `artifacts/reports/01_exploration/`

Audit juga menampilkan jumlah cluster duplikat pada threshold Hamming `0, 2, 4, 6, 8` agar threshold final dapat diperiksa sebelum split.

### 5.2 Aturan deduplikasi

Default threshold pHash untuk deduplikasi adalah **Hamming distance ≤ 4**. Nilai ini berada di config dan dicatat pada manifest akhir.

Aturan:

1. **Duplikat SHA-256 dengan label sama:** simpan satu file kanonik; file lain masuk `excluded.csv` dengan alasan `exact_duplicate`.
2. **Duplikat SHA-256 dengan label berbeda:** seluruh cluster dikarantina dengan alasan `label_conflict`; tidak ada file dari cluster itu yang masuk split.
3. **pHash cluster dengan label sama:** simpan satu representatif; file lain masuk `excluded.csv` dengan alasan `near_duplicate`.
4. **pHash cluster dengan label berbeda:** seluruh cluster dikarantina dengan alasan `label_conflict`; cluster dilaporkan untuk audit.
5. **File tidak dapat dibaca:** masuk `excluded.csv` dengan alasan `unreadable`.

Pemilihan file kanonik dilakukan deterministik:

1. Resolusi terbesar (`width × height`).
2. Jika seri, ukuran file terbesar.
3. Jika masih seri, path relatif terkecil secara leksikografis.

Pembersihan tidak menghapus file mentah. Outputnya adalah:

- `clean_manifest.csv`
- `excluded.csv`

`clean_manifest.csv` berisi kolom minimal:

```text
sample_id, rel_path, class_name, class_idx, source, group_id, sha256, phash, width, height
```

### 5.3 Pembentukan grup anti-leakage

Group ID dibentuk dengan union-find dari aturan berikut.

| Prefix | Aturan grup |
|---|---|
| `nyarko` | `nyarko:<base_id>` dari pola `nyarko_<base_id>_jpg.rf...` |
| `cocoa3` | `cocoa3:<base_id>` dari pola `cocoa3_<base_id>_jpg.rf...` |
| `serrano` | `serrano:<base_name>` dari pola `serrano_<base_name>_<index>.jpg` |
| `ID` | `ID:<base_id>` dari pola `ID_<base_id>_<index>.jpg` |
| `bryan` dengan timestamp | Sesi per source/series/hari; gap antar-foto > 10 menit memulai sesi baru |
| `bryan` dengan UUID | Singleton, kecuali tergabung oleh aturan lain |
| `monilia` dengan timestamp | Sesi per source/series/hari; gap antar-foto > 10 menit memulai sesi baru |
| Pola tidak dikenali | Singleton, dicatat sebagai warning di audit |

Timestamp yang dikenali:

- `bryan_IMG_YYYYMMDD_HHMMSS...`
- `bryan_Image YYYY-MM-DD H.MM.SS...`
- `monilia_m3_IMG_YYYYMMDD_HHMMSSmmm_HDR.jpg`

Satu grup boleh berisi lebih dari satu kelas. Ini penting karena sesi `bryan` dapat memuat Black Pod Rot dan Monilia sekaligus. Karena itu, split memakai vektor jumlah kelas per grup, bukan satu label mayoritas.

Group ID dan komposisi kelas per grup dicatat di manifest dan `split_summary.json`.

### 5.4 Split train/validation/test

Target split:

- Training: 70%
- Validation: 15%
- Test: 15%

Split dilakukan pada level grup dan deterministik dengan seed split 42.

Algoritma:

1. Hitung target jumlah per kelas per split menggunakan pembulatan largest-remainder, sehingga total target tiap split sesuai proporsi 70/15/15.
2. Setiap grup memiliki vektor jumlah sampel per kelas.
3. Urutkan grup secara deterministik (ukuran total menurun, lalu `group_id`).
4. Lakukan greedy multi-label assignment: masukkan grup ke split yang paling mengurangi defisit target kelasnya, dengan objective normalized squared deviation dari target.
5. Lakukan local swap refinement antar-split untuk mengurangi deviasi tanpa memecah grup.
6. Catat hasil aktual dan deviasi per kelas/split.

Validasi wajib:

- Tidak ada `group_id` yang muncul di lebih dari satu split.
- Ketiga split tidak kosong.
- Setiap split memuat ketiga kelas.
- Total proporsi split berada dalam toleransi ±2 percentage points dari target.
- Proporsi tiap kelas per split berada dalam toleransi ±5 percentage points dari target.
- Jika toleransi tidak tercapai setelah refinement, pipeline gagal dengan laporan deviasi, bukan diam-diam menghasilkan split yang tidak seimbang.

Distribusi source per split dihitung dan dilaporkan. Source tidak dijadikan constraint stratifikasi karena source sangat berkorelasi dengan kelas; memaksanya seimbang dapat membuat split tidak mungkin.

Output split:

- `artifacts/manifests/train.csv`
- `artifacts/manifests/val.csv`
- `artifacts/manifests/test.csv`
- `artifacts/manifests/split_summary.json`

Setiap manifest menyimpan checksum. Split bersifat immutable untuk seluruh eksperimen.

### 5.5 Dataset dan transformasi

`CocoaDataset` membaca manifest dan mengakses gambar langsung dari raw dataset tanpa menyalin file.

Aturan pemrosesan:

- EXIF transpose.
- Konversi ke RGB.
- Train transform:
  - `Resize((224, 224))`
  - `RandomHorizontalFlip(p=0.5)`
  - `RandomRotation(degrees=15)`
  - `ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02)`
  - `ToTensor()`
  - `Normalize(mean=ImageNet mean, std=ImageNet std)`
- Validation/test transform:
  - `Resize((224, 224))`
  - `ToTensor()`
  - `Normalize(mean=ImageNet mean, std=ImageNet std)`
- Tidak ada random augmentation pada validation/test.

Label mapping tetap dan disimpan di manifest:

```text
healthy = 0
black_pod_rot = 1
monilia = 2
```

DataLoader memakai seed eksplisit dan `worker_init_fn` agar urutan/augmentasi dapat direproduksi untuk seed yang sama.

---

## 6. Model

### 6.1 MobileNetV2Classifier

Satu implementasi model dengan switch varian:

```text
MobileNetV2Classifier(
    variant: "baseline" | "cbam",
    pretrained: bool,
    num_classes: int = 3,
    dropout: float = 0.2,
    cbam_reduction: int = 16,
    cbam_kernel_size: int = 7
)
```

Backbone memakai `torchvision.models.mobilenet_v2` dengan bobot ImageNet1K (`MobileNet_V2_Weights.IMAGENET1K_V1`). Seluruh layer di-fine-tune; tidak ada layer yang dibekukan.

Alur:

- E1: `features → AdaptiveAvgPool2d(1) → Dropout(0.2) → Linear(1280, 3)`.
- E2/E3: `features → CBAM → AdaptiveAvgPool2d(1) → Dropout(0.2) → Linear(1280, 3)`.

E2 dan E3 memakai arsitektur identik. E3 hanya mengaktifkan loss MCSDR dan meminta output atensi dari CBAM. Jumlah parameter E2 dan E3 harus sama.

Untuk fairness:

- Backbone pretrained dimuat dengan bobot yang sama untuk semua varian.
- Inisialisasi modul baru memakai generator terpisah agar classifier E1/E2/E3 dapat dibuat identik untuk seed yang sama.
- Seed training, split, dan urutan data dicatat per run.

### 6.2 CBAM

**Channel attention:**

- Global average pooling dan global max pooling pada feature map `F`.
- Shared MLP: `Linear(C, C/reduction) → ReLU → Linear(C/reduction, C)`.
- Kedua output dijumlahkan, lalu sigmoid menghasilkan `M_c`.
- `F_c = M_c ⊙ F`.

**Spatial attention:**

- Channel average dan channel max dari `F_c`.
- Concatenate menjadi 2 channel.
- `Conv2d(2, 1, kernel_size=7, padding=3)`.
- Sigmoid menghasilkan `A_s`.
- `F_out = A_s ⊙ F_c`.

Nilai default: `reduction=16`, `kernel_size=7`.

CBAM mengembalikan:

- `F_out` untuk classifier.
- `F_c` untuk perhitungan `A_c` di MCSDR.
- `A_s` berupa peta `B×1×H×W` setelah sigmoid untuk perhitungan MCSDR.

### 6.3 MCSDR

MCSDR dihitung dalam float32 walaupun training memakai AMP.

Langkah:

1. `A_c(h,w) = (1/C) Σ_k |F_c(k,h,w)|`.
2. `A_s` diambil dari spatial attention map CBAM.
3. `P_c = Softmax(Flatten(A_c))`.
4. `P_s = Softmax(Flatten(A_s))`.
5. `M = (P_c + P_s) / 2`.
6. `JSD(P_c, P_s) = 0.5 KL(P_c || M) + 0.5 KL(P_s || M)`.
7. `D = JSD / ln(2)`, di-clamp ke rentang `[0, 1]`.
8. `L_dis = max(0, δ_min - D)^2 + max(0, D - δ_max)^2`.
9. Bobot kelas:

```text
w_c = N_c^(-alpha) / mean_j(N_j^(-alpha))
```

dengan `N_c` = jumlah sampel training kelas `c`, dan `mean_j` dihitung atas semua kelas sehingga rata-rata `w_c` = 1.

10. `L_MCSDR = (1/B) Σ_i w_{y_i} · L_dis_i`.
11. `L_total = CE + lambda · L_MCSDR`.

Ketentuan implementasi:

- `N_c` hanya dihitung dari training split.
- JSD memakai epsilon numerik dan tidak menghasilkan NaN/Inf.
- Gradient mengalir ke `F_c` dan `A_s`; tidak ada `detach`.
- MCSDR tidak dipakai pada E1/E2.
- Bobot kelas untuk weighted CE (A2) memakai formula dan alpha yang sama.

### 6.4 Config loss dan switch ablation

```yaml
loss:
  ce_weighting: none        # none | minority
  mcsdr:
    enabled: false          # false | true
    weighting: minority     # uniform | minority
    lambda: 0.05
    alpha: 0.5
    delta_min: 0.05
    delta_max: 0.25
```

Pemetaan eksperimen:

| Run | CBAM | CE weighting | MCSDR | MCSDR weighting |
|---|---|---|---|---|
| E1 | Tidak | none | Tidak | - |
| E2 / A1 | Ya | none | Tidak | - |
| E3 / A4 | Ya | none | Ya | minority |
| A2 | Ya | minority | Tidak | - |
| A3 | Ya | none | Ya | uniform |

A1 memakai run E2 dan A4 memakai run E3, dengan config dan seed yang sama, untuk menghindari training duplikat.

---

## 7. Training

### 7.1 Konfigurasi awal

| Parameter | Nilai |
|---|---|
| Input size | 224 × 224 |
| Batch size | 32 |
| Epoch maksimum | 50 |
| Optimizer | Adam |
| Learning rate | 1e-4 |
| Weight decay | 1e-4 |
| Dropout | 0.2 |
| AMP | Ya, fp16 di CUDA |
| Early stopping | Val macro F1, patience 8 |
| Scheduler | ReduceLROnPlateau pada val loss |
| Scheduler factor | 0.5 |
| Scheduler patience | 4 |
| Scheduler min LR | 1e-7 |
| Pretrained weights | ImageNet1K |
| Classification loss | Cross Entropy |

### 7.2 Loop training

Setiap epoch:

1. Train pada `train.csv` dengan augmentasi.
2. Evaluasi pada `val.csv` tanpa augmentasi.
3. Hitung loss, accuracy, macro precision/recall/F1, per-class F1, dan confusion matrix validasi.
4. Untuk E3, hitung statistik `D` pada validation: mean, median, q10, q25, q75, q90, dan proporsi sampel di luar bounds.
5. Simpan `last.pt` setiap epoch.
6. Simpan `best.pt` jika val macro F1 membaik; tie-break Monilia F1, lalu val loss lebih rendah.
7. Update scheduler berdasarkan val loss.
8. Hentikan training jika tidak ada peningkatan val macro F1 selama 8 epoch.

Setelah training:

- Load `best.pt`.
- Evaluasi validation sekali lagi untuk metrik final validasi.
- Untuk run final, jalankan evaluasi test satu kali.
- Simpan semua artefak ke folder run.

Loss NaN/Inf menghentikan run dengan status `failed` dan pesan yang jelas.

### 7.3 Reproducibility

- Seed split selalu 42 dan disimpan di `split_summary.json`.
- Seed training final: `42`, `123`, `2024`.
- Seed diatur untuk Python, NumPy, PyTorch CPU, dan CUDA.
- `cudnn.deterministic = True`, `cudnn.benchmark = False`.
- Gunakan deterministic algorithms bila tersedia; warning dicatat.
- Simpan versi Python, PyTorch, Torchvision, CUDA, GPU, dan config final di metadata run.
- Reproducibility bitwise lintas hardware tidak dijanjikan; yang dijamin adalah seed, split, config, dan urutan eksperimen yang tercatat.

---

## 8. Protokol Eksperimen

### 8.1 Hyperparameter tuning

Tuning hanya memakai train dan validation. Test tidak dibaca.

**Tahap A — alpha × lambda:**

- Alpha: `0.25`, `0.50`, `0.75`.
- Lambda: `0.01`, `0.05`, `0.10`, `0.50`.
- Bounds default: `(0.05, 0.25)`.
- Seed: 42.
- Total: 12 run E3.

**Tahap B — bounds:**

1. Setelah E2 seed 42 selesai, hitung distribusi `D` per sampel validation memakai checkpoint terbaik E2.
2. Kandidat bounds:
   - `(0.05, 0.25)` (default).
   - `(q25, q75)` dari distribusi validation.
   - `(q10, q90)` dari distribusi validation.
3. Buang kandidat yang tidak valid (`delta_min < 0`, `delta_max > 1`, `delta_min >= delta_max`) atau identik dengan kandidat lain.
4. Jalankan kandidat baru dengan alpha/lambda terbaik dari Tahap A.
5. Laporkan juga distribusi `D` pada train untuk memastikan bounds tidak degenerate.

**Pemilihan konfigurasi final:**

1. Val macro F1 tertinggi.
2. Jika seri, Monilia F1 tertinggi.
3. Jika masih seri, val loss terendah.

Tabel tuning lengkap disimpan di `artifacts/reports/04_main/tuning_results.csv`.

### 8.2 Main experiment

- E1, E2, E3 dengan konfigurasi final.
- Masing-masing 3 seed: `42`, `123`, `2024`.
- Split manifest sama untuk semua seed.
- Setelah training selesai dan checkpoint terbaik dipilih lewat validation, test dievaluasi satu kali per run final.
- Ringkasan mean ± std antar-seed:
  - Accuracy.
  - Macro precision, recall, F1.
  - Per-class precision, recall, F1.
  - Confusion matrix.
  - Selisih E3−E2 dan E3−E1 per seed.
- Fokus khusus pada Monilia: precision, recall, F1, dan jumlah prediksi.

### 8.3 Ablation study

| Kode | Konfigurasi | Sumber run |
|---|---|---|
| A1 | CBAM + CE | Reuse E2 |
| A2 | CBAM + weighted CE | Run baru, 3 seed |
| A3 | CBAM + disagreement tanpa bobot kelas | Run baru, 3 seed |
| A4 | CBAM + MCSDR lengkap | Reuse E3 |

A2 memakai alpha terpilih. A3 memakai lambda dan bounds terpilih, dengan `mcsdr.weighting=uniform`.

Semua run ablation memakai split, optimizer, scheduler, early stopping, dan jumlah epoch maksimum yang sama.

### 8.4 Jumlah run dan eksekusi lintas sesi

Perkiraan:

- Tuning alpha/lambda: 12 run.
- Tuning bounds: maksimal 2 run baru.
- Main E1-E3 × 3 seed: 9 run.
- Ablation A2/A3 × 3 seed: 6 run.
- A1/A4 reuse run E2/E3.

Total sekitar 29 training run. Runner mendukung `max_runs` per sesi dan resume, sehingga eksperimen dapat dipecah ke beberapa sesi Kaggle.

### 8.5 Larangan penggunaan test

- Tuning dan pemilihan model hanya membaca `val.csv`.
- `test.csv` hanya dibaca oleh `final_evaluate`.
- Evaluasi test disimpan dan tidak dihitung ulang.
- Setiap akses test dicatat di metadata run (`test_evaluated`, waktu, checksum manifest).

---

## 9. Evaluasi

### 9.1 Metrik klasifikasi

Wajib dihitung:

1. Accuracy.
2. Precision per kelas.
3. Recall per kelas.
4. F1 per kelas.
5. Macro precision.
6. Macro recall.
7. Macro F1.
8. Confusion matrix (count dan normalized).
9. Jumlah prediksi per kelas.

Metrik utama untuk pemilihan model adalah macro F1 dan F1 Monilia. Accuracy tetap dilaporkan sebagai pembanding.

### 9.2 Evaluasi efisiensi

Untuk run final:

- Jumlah parameter.
- Ukuran file checkpoint (`best.pt`).
- Inference latency per gambar:
  - Mode `torch.inference_mode()`.
  - Model eval.
  - Warm-up 20 iterasi.
  - 100 iterasi terukur.
  - Sinkronisasi CUDA sebelum dan sesudah pengukuran.
  - Batch size 32 dan batch size 1.
  - Laporkan mean dan standar deviasi ms/gambar.
- Throughput gambar/detik pada batch size 32.
- Nama GPU dan peak GPU memory.
- Versi PyTorch, Torchvision, dan CUDA.

### 9.3 Output laporan

Notebook 04 dan 05 menghasilkan:

- Tabel main experiment (mean ± std).
- Tabel ablation.
- Kurva training loss dan macro F1.
- Confusion matrix per model.
- Bar chart per-class F1, terutama Monilia.
- Histogram distribusi `D` untuk E3/A3.
- Tabel tuning.
- Tabel efisiensi.
- Ringkasan hasil dan catatan keterbatasan.

Semua angka di laporan harus berasal dari artefak run, bukan input manual.

---

## 10. Experiment Registry dan Resume

### 10.1 Struktur artefak run

```text
artifacts/runs/<run_id>/
├── config.json
├── status.json
├── history.csv
├── best.pt
├── last.pt
├── metrics_val.json
├── metrics_test.json
├── predictions_val.csv
├── predictions_test.csv
├── disagreement_val.json
├── efficiency.json
└── log.txt
```

`run_id` terdiri dari label eksperimen yang mudah dibaca + hash dari:

- Config yang sudah di-resolve.
- Checksum manifest train/val/test.
- Hash source code package.
- Seed.

Perubahan pada salah satu komponen menghasilkan run ID baru, sehingga checkpoint lama tidak dipakai dengan konfigurasi yang berbeda.

### 10.2 Status dan resume

State:

```text
pending -> running -> completed
                   -> failed
```

- `completed`: run di-skip saat runner dijalankan ulang.
- `running` tetapi proses terputus: resume dari `last.pt`.
- `failed`: tidak di-retry otomatis; user dapat meminta retry setelah penyebabnya diperbaiki.
- Checkpoint resume memuat model, optimizer, scheduler, epoch, best metric, dan RNG state.
- Status dan artefak ditulis secara atomik (file sementara + rename).
- Jika fingerprint/config/checkpoint tidak cocok, resume ditolak dengan pesan yang jelas.

Runner menerima daftar run, menjalankan yang belum selesai, mencatat kegagalan per run, dan melanjutkan run berikutnya. Parameter `max_runs` membatasi jumlah run per sesi.

### 10.3 Workspace Kaggle

`setup_session()`:

- Mendeteksi environment lokal vs Kaggle.
- Menentukan `COCOA_DATA_ROOT`, `COCOA_CODE_ROOT`, dan `COCOA_WORKSPACE`.
- Menampilkan GPU, versi library, path, dan seed.
- Memvalidasi keberadaan manifest sebelum training.

Alur Kaggle:

1. Raw dataset di-attach sebagai Kaggle Dataset read-only.
2. `src/` dan `configs/` di-attach sebagai Kaggle Dataset kode.
3. Notebook menambahkan `src/` ke `sys.path`.
4. Artefak ditulis ke `/kaggle/working/cocoa-artifacts`.
5. Jika snapshot artefak dari sesi sebelumnya di-attach, notebook menyalinnya ke workspace sebelum runner dijalankan.
6. Setelah sesi selesai, output disimpan sebagai versi Kaggle Dataset baru untuk sesi berikutnya.

Raw dataset dan kode tidak pernah ditulis oleh notebook.

---

## 11. Error Handling

| Kondisi | Perilaku |
|---|---|
| File gambar rusak | Dicatat dan dikecualikan saat audit; pipeline lanjut. |
| Path dataset tidak ada/kosong | Gagal cepat dengan pesan path yang diharapkan. |
| Label folder tidak dikenal | Gagal dengan daftar folder yang valid. |
| Config invalid | Gagal sebelum training; daftar field yang salah ditampilkan. |
| Split bocor / kelas hilang | Gagal dengan ringkasan grup dan distribusi. |
| Manifest checksum berubah | Run baru; resume lama ditolak. |
| Loss NaN/Inf | Run `failed`; checkpoint terakhir tetap aman. |
| CUDA OOM | Run `failed` dengan saran menurunkan batch size; config tidak diubah otomatis. |
| Sesi Kaggle terputus | Status `running`; resume dari `last.pt` di sesi berikutnya. |
| Test diakses saat tuning | Ditolak oleh guard; hanya `final_evaluate` yang diizinkan. |

---

## 12. Testing

### 12.1 Unit test lokal (CPU, tanpa network)

- **Audit/dedupe:** file identik, near-duplicate sintetis, konflik label, file rusak, pemilihan kanonik deterministik.
- **Grouping:** parsing prefix, timestamp session, gap 10 menit, UUID singleton, grup multi-kelas.
- **Split:** tidak ada group overlap, semua kelas ada, determinisme seed, toleransi proporsi, manifest checksum.
- **Dataset/transforms:** shape tensor, normalisasi, train vs eval, EXIF transpose, konversi RGB, seed worker.
- **CBAM:** shape output, rentang atensi `[0,1]`, gradient mengalir ke channel dan spatial branch.
- **MCSDR:** JSD simetris, `D` di `[0,1]`, nilai nol untuk distribusi identik, penalty nol di dalam bounds dan positif di luar bounds, normalisasi bobot kelas, gradient finite, perhitungan float32 di bawah AMP.
- **Model:** forward E1/E2/E3, output attention untuk E2/E3, jumlah parameter E2=E3.
- **Metrics:** accuracy/precision/recall/F1 dari confusion matrix yang sudah diketahui, termasuk kelas dengan nol prediksi.
- **Engine/registry:** satu epoch berjalan, checkpoint save/load, resume melanjutkan epoch yang benar, run completed di-skip, run failed dicatat, deteksi NaN.
- **Pipeline smoke:** dataset sintetis kecil → audit → split → training 1 epoch → evaluasi → artefak lengkap.

### 12.2 Smoke test Kaggle

Notebook 03 menjalankan:

- Cek GPU dan versi environment.
- Forward/backward E1, E2, E3 dengan pretrained weights.
- Satu mini-batch untuk memastikan MCSDR finite.
- Satu mini-epoch pada subset train/val.
- Save checkpoint dan load ulang.
- Cek artefak run dan metrics.

Eksperimen penuh tidak dimulai sebelum smoke test lulus.

---

## 13. Acceptance Criteria

1. Audit menghasilkan `clean_manifest.csv`, `excluded.csv`, dan ringkasan duplikat yang deterministik.
2. Split menghasilkan `train.csv`, `val.csv`, `test.csv` dengan group disjoint, semua kelas terwakili, dan proporsi dalam toleransi yang ditetapkan.
3. Unit test dan integration smoke test lokal lulus.
4. Smoke test GPU di notebook 03 lulus.
5. Tuning alpha/lambda dan bounds selesai; konfigurasi final dipilih hanya dari validation.
6. E1, E2, E3 selesai dengan 3 seed; test dievaluasi satu kali per run final.
7. A2 dan A3 selesai dengan 3 seed; A1/A4 terhubung ke run E2/E3.
8. Semua metrik klasifikasi dan efisiensi tersedia dalam bentuk tabel/plot.
9. Setiap hasil dapat dilacak ke `run_id`, config, seed, checksum manifest, dan versi environment.
10. Run completed di-skip dan run terputus dapat di-resume.
11. Hasil negatif atau tidak signifikan tetap dilaporkan tanpa klaim berlebihan.

---

## 14. Risiko dan Mitigasi

| Risiko | Mitigasi |
|---|---|
| pHash menghapus terlalu banyak atau terlalu sedikit | Audit sensitivitas threshold 0-8, cluster dilaporkan, threshold configurable dan dicatat. |
| Heuristic grup tidak menangkap semua objek/sesi | Grouping konservatif dari source/base ID/timestamp; distribusi grup dan source dilaporkan; keterbatasan didokumentasikan. |
| Data leakage | Split level grup, assertion group disjoint, test terkunci. |
| Kelas minoritas makin sedikit setelah dedupe | Laporkan jumlah final; macro F1 dan F1 Monilia menjadi fokus; class weighting. |
| Ketidakseimbangan kelas | Bobot kelas dari training split; evaluasi per kelas. |
| Overfitting | Augmentasi, dropout, early stopping, repeated seeds. |
| Regularisasi tidak stabil | MCSDR float32, clamp, NaN guard, tuning lambda/bounds. |
| Kuota GPU Kaggle | Registry resumable, `max_runs`, checkpoint per epoch, eksekusi lintas sesi. |
| Tuning overfit ke validation | Test terkunci, protokol tetap, repeated seeds, laporan mean ± std. |
| Hasil tidak konsisten | 3 seed, simpan semua artefak, laporkan variabilitas. |
| Perbedaan environment lokal/Kaggle | Catat versi, gunakan container Kaggle sebagai acuan utama, smoke test sebelum run penuh. |

---

## 15. Urutan Implementasi

1. Scaffold repo, `pyproject.toml`, `.gitignore`, config loader, seed/workspace utilities, dan test harness.
2. Implementasi audit, dedupe, grouping, split, dataset, dan transforms beserta test.
3. Implementasi MobileNetV2, CBAM, MCSDR, dan test matematis/gradient.
4. Implementasi training engine, metrics, checkpoint, registry, resume, dan test.
5. Implementasi evaluator, efficiency benchmark, visualisasi, dan agregasi.
6. Implementasi notebook 01-05 sebagai thin runner.
7. Jalankan test lokal dan smoke test Kaggle.
8. Jalankan tuning, main experiment, dan ablation secara bertahap dengan resume.
9. Hasilkan laporan akhir dan verifikasi acceptance criteria.

---

## 16. Catatan Metodologis

- MCSDR adalah metode yang diusulkan; formulasi, bounds, alpha, dan lambda adalah hipotesis yang harus diuji.
- Pemilihan hyperparameter memakai validation; test tidak boleh memengaruhi keputusan apa pun.
- Perbandingan E1/E2/E3 harus memakai split, transformasi validation/test, optimizer, scheduler, early stopping, dan protokol evaluasi yang sama.
- Peningkatan performa bukan asumsi. Jika tidak terjadi peningkatan, hasil tetap dilaporkan dan dianalisis.
- Keterbatasan heuristic grouping dan ketiadaan metadata objek/sesi harus disebutkan dalam laporan penelitian.
