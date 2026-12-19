# Laporan Hasil Eksperimen

Disusun: 2026-12-19. Sumber angka: laporan Notebook 04 (`report04.md`) dan
Notebook 05 (`report.md`) dari eksekusi Kaggle GPU Tesla T4 x1. Salinan kedua
laporan mentah ada di `docs/experiments/reports/`.

## 1. Dataset dan protokol evaluasi

Dataset final yang dipakai eksperimen adalah `cocoa_dataset/` versi 4.229 file
(3 kelas: `healthy` = 0, `black_pod_rot` = 1, `monilia` = 2). Sebanyak 42 gambar
Monilia berkualitas visual rendah dihapus manual sebelum pipeline final,
sehingga total raw turun dari 4.271 menjadi 4.229 file. Pipeline audit, dedupe,
grouping, dan split tidak mengubah raw dataset.

Manifest resmi dari eksekusi Kaggle (`split_summary.json`):

| Split | File | Persentase | Deviasi total (pp) | Grup | healthy | black_pod_rot | monilia |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 2.539 | 69,5616% | -0,4384 | 1.652 | 1.070 | 978 | 491 |
| val | 565 | 15,4795% | +0,4795 | 142 | 229 | 210 | 126 |
| test | 546 | 14,9589% | -0,0411 | 144 | 229 | 210 | 107 |
| **Total** | **3.650** | 100% | — | **1.938** | **1.528** | **1.398** | **724** |

- Validasi split: `valid=true`, `errors=[]`, tidak ada grup yang muncul di lebih
  dari satu split (`leaking_groups=[]`).
- Deviasi per kelas masih dalam toleransi ±5 pp; deviasi terbesar ada di kelas
  Monilia: train −2,18 pp, val +2,40 pp, test −0,22 pp.
- Distribusi source pada split resmi: source `monilia` seluruhnya berada di
  train (351 file) dan test (10 file), **0 file di validation**. Ini keterbatasan
  distribusi source yang perlu disebut saat membahas generalisasi.
- Checksum manifest resmi (Kaggle):

| File | SHA-256 |
|---|---|
| `clean_manifest.csv` | `3bf9e8bc82290b852dae1c7cf5a71426d447b705dd5ca82a1160b4942017be2e` |
| `train.csv` | `fdec2324d02580e44a6869291d7067eb32ea91326d6c1cf5d1e8a8d85ec62237` |
| `val.csv` | `44d41b906061cee474b4c5dfa9222b5d5a0ec15e718fbcaabecf28c2c942b4f5` |
| `test.csv` | `15c2b1cf1d44bb15b4be029d73b15c9b09e47b00366ce628b8d5d38623460aec` |

Protokol utama:

- Backbone MobileNetV2 pretrained ImageNet, input 224×224, batch size 32.
- E1: MobileNetV2 + CE biasa.
- E2: MobileNetV2 + CBAM + CE biasa.
- E3: MobileNetV2 + CBAM + MCSDR (`weighting=minority`).
- Seed final: 42, 123, 2024 (3 seed). Metrik dilaporkan sebagai mean ± std
  populasi (ddof=0) antar-seed.
- Tuning hanya memakai train/val; test dievaluasi sekali per run final melalui
  test lock (`final_evaluate`).
- Total kandidat tuning E3: 14 run (Tahap A: 12 run grid alpha × lambda seed
  42; Tahap B: 2 kandidat bounds unik).

## 2. Hasil eksperimen utama (E1–E3)

### Test set (mean ± std, n=3)

| Metrik | E1 | E2 | E3 |
|---|---:|---:|---:|
| accuracy | 0,8547 ± 0,0195 | 0,8712 ± 0,0156 | 0,8718 ± 0,0052 |
| macro_f1 | 0,7742 ± 0,0449 | 0,8164 ± 0,0312 | 0,8218 ± 0,0089 |
| macro_precision | 0,8927 ± 0,0090 | 0,8833 ± 0,0096 | 0,8837 ± 0,0021 |
| macro_recall | 0,7687 ± 0,0358 | 0,8033 ± 0,0282 | 0,8066 ± 0,0085 |
| monilia_f1 | 0,5024 ± 0,1173 | 0,6180 ± 0,0776 | 0,6367 ± 0,0221 |
| monilia_precision | 0,9584 ± 0,0346 | 0,9024 ± 0,0244 | 0,9030 ± 0,0037 |
| monilia_recall | 0,3520 ± 0,1158 | 0,4766 ± 0,0900 | 0,4922 ± 0,0268 |
| monilia_predicted | 39,67 ± 14,27 | 56,67 ± 11,47 | 58,33 ± 3,30 |

### Validation set (mean ± std, n=3)

| Metrik | E1 | E2 | E3 |
|---|---:|---:|---:|
| accuracy | 0,8850 ± 0,0101 | 0,9015 ± 0,0123 | 0,9015 ± 0,0118 |
| macro_f1 | 0,8601 ± 0,0162 | 0,8856 ± 0,0171 | 0,8848 ± 0,0174 |
| monilia_f1 | 0,7429 ± 0,0410 | 0,8042 ± 0,0392 | 0,7996 ± 0,0420 |
| monilia_precision | 0,8764 ± 0,0211 | 0,8352 ± 0,0518 | 0,8303 ± 0,0114 |
| monilia_recall | 0,6481 ± 0,0652 | 0,7804 ± 0,0665 | 0,7751 ± 0,0781 |
| monilia_predicted | 93,33 ± 10,66 | 118,33 ± 14,20 | 117,67 ± 12,26 |

Perbandingan ringkas:

- **E1 → E2 (efek CBAM):** macro F1 test +4,22 pp, Monilia F1 +11,56 pp,
  accuracy +1,65 pp, Monilia recall +12,46 pp; di validation macro F1 +2,55 pp
  dan Monilia F1 +6,13 pp. Peningkatan konsisten di kedua split.
- **E2 → E3 (efek MCSDR):** macro F1 test +0,54 pp, Monilia F1 +1,87 pp,
  Monilia recall +1,56 pp, accuracy +0,06 pp. Di validation macro F1 justru
  −0,08 pp dan Monilia F1 −0,46 pp. Rentang std antar-seed tumpang-tindih, jadi
  belum ada bukti kuat MCSDR mengungguli E2; E3 hanya tampak lebih stabil
  (std macro F1 0,0089 vs 0,0312; Monilia F1 0,0221 vs 0,0776).
- **E1 → E3:** macro F1 test +4,76 pp dan Monilia F1 +13,43 pp, terutama
  berasal dari komponen CBAM.

## 3. Tuning MCSDR dan distribusi disagreement `D`

Konfigurasi E3 terpilih hanya dari validation: run `e3-s42-a7d3df6a`,
`alpha=0.5`, `lambda=0.01`, `delta_min=0.05`, `delta_max=0.25`
(`bounds_source=default`). Val macro F1 = 0,9010, Val Monilia F1 = 0,8417,
Val loss = 0,3168. Lima run tuning teratas:

| rank | run_id | alpha | lambda | delta_min | delta_max | bounds_source | val_macro_f1 | val_monilia_f1 | val_loss |
|---:|---|---:|---:|---:|---:|---|---:|---:|---:|
| 1 | `e3-s42-a7d3df6a` | 0,50 | 0,01 | 0,05 | 0,25 | default | 0,9010 | 0,8417 | 0,3168 |
| 2 | `e3-s42-c47df12d` | 0,75 | 0,05 | 0,05 | 0,25 | default | 0,9000 | 0,8352 | 0,3323 |
| 3 | `e3-s42-f4bacf79` | 0,75 | 0,10 | 0,05 | 0,25 | default | 0,8955 | 0,8333 | 0,3137 |
| 4 | `e3-s42-ce2edca9` | 0,25 | 0,50 | 0,05 | 0,25 | default | 0,8948 | 0,8300 | 0,3472 |
| 5 | `e3-s42-1774f4d7` | 0,25 | 0,05 | 0,05 | 0,25 | default | 0,8933 | 0,8264 | 0,3291 |

Distribusi `D` referensi E2 seed 42 (dihitung pada train/val, bukan test):

| stat | val | train |
|---|---:|---:|
| count | 565 | 2.539 |
| mean | 0,0093 | 0,0119 |
| median | 0,0076 | 0,0099 |
| q10 | 0,0043 | 0,0055 |
| q25 | 0,0056 | 0,0072 |
| q75 | 0,0110 | 0,0139 |
| q90 | 0,0156 | 0,0195 |
| outside_bounds_frac | 0,9982 | 0,9949 |
| delta_min | 0,0500 | 0,0500 |
| delta_max | 0,2500 | 0,2500 |

Catatan interpretasi penting:

- Nilai `D` aktual hanya ~0,009, jauh di bawah `delta_min=0,05`. Dengan bounds
  `[0.05, 0.25]`, 99,82% sampel validation (dan 99,49% train) berada di luar
  bounds, hampir seluruhnya di bawah batas bawah. Upper bound tidak pernah
  aktif, sehingga MCSDR pada konfigurasi terpilih praktis menjadi regularizer
  lower-bound yang mendorong `D` naik menuju 0,05, bukan menjaga pita
  disagreement. Dengan `lambda=0,01`, efeknya lemah — konsisten dengan E3 yang
  hampir setara E2.
- Kandidat bounds dari distribusi `D` (q25–q75: 0,0056–0,0110) hanya berada di
  rank 10 dengan val macro F1 0,8892. Seleksi 14 kandidat pada validation yang
  sama membuat nilai 0,9010 cenderung optimistis (selection bias); mean final
  3-seed E3 di validation adalah 0,8848.
- Kedua hal di atas harus ditulis sebagai keterbatasan, bukan diklaim sebagai
  keunggulan MCSDR.

## 4. Efisiensi

Benchmark pada GPU Tesla T4, batch 1 dan 32, warmup 20, iterasi 100:

| Experiment | n_runs | Params | Checkpoint (MB) | Latency b1 (ms) | Latency b32 (ms/img) | Throughput b32 (img/s) | Peak memory (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| E1 | 3 | 2.227.715 | 25,89 | 6,337 ± 0,201 | 1,232 ± 0,106 | 816,58 | 364,83 |
| E2 | 3 | 2.433.974 | 28,26 | 6,952 ± 0,073 | 1,138 ± 0,009 | 877,72 | 365,62 |
| E3 | 3 | 2.433.974 | 28,26 | 6,654 ± 0,007 | 1,113 ± 0,005 | 897,87 | 365,62 |

- CBAM menambah 206.259 parameter (+9,3%) dan 2,37 MB checkpoint; latency
  batch-1 sekitar +0,6 ms, peak memory hampir sama.
- E2 dan E3 memiliki arsitektur inferensi identik; MCSDR hanya aktif saat
  training. Perbedaan angka latency/throughput E2 vs E3 adalah noise benchmark
  (ketergantungan runtime/perangkat), bukan biaya tambahan MCSDR.

## 5. Studi ablasi (A1–A4)

Pemetaan run: A1 = E2 (reuse), A2 = CBAM + weighted CE (`alpha=0.5`,
`ce_weighting=minority`, MCSDR off), A3 = CBAM + disagreement uniform
(`lambda=0.01`, bounds `[0.05, 0.25]`, CE biasa), A4 = E3 (reuse, MCSDR
minority). Semua 3 seed.

### Test (mean ± std, n=3)

| Kode | Konfigurasi | Accuracy | Macro F1 | Monilia F1 | Monilia precision | Monilia recall |
|---|---|---:|---:|---:|---:|---:|
| A1 | CBAM + CE | 0,8712 | 0,8164 ± 0,0312 | 0,6180 ± 0,0776 | 0,9024 | 0,4766 |
| A2 | CBAM + weighted CE | 0,8736 | 0,8196 ± 0,0212 | 0,6214 ± 0,0471 | 0,9095 | 0,4735 |
| A3 | CBAM + disagreement (uniform) | 0,8761 | 0,8290 ± 0,0207 | 0,6535 ± 0,0478 | 0,9093 | 0,5109 |
| A4 | CBAM + MCSDR (minority) | 0,8718 | 0,8218 ± 0,0089 | 0,6367 ± 0,0221 | 0,9030 | 0,4922 |

### Validation (mean ± std, n=3)

| Kode | Konfigurasi | Accuracy | Macro F1 | Monilia F1 | Monilia precision | Monilia recall |
|---|---|---:|---:|---:|---:|---:|
| A1 | CBAM + CE | 0,9015 | 0,8856 ± 0,0171 | 0,8042 ± 0,0392 | 0,8352 | 0,7804 |
| A2 | CBAM + weighted CE | 0,9027 | 0,8843 ± 0,0203 | 0,7927 ± 0,0435 | 0,8507 | 0,7434 |
| A3 | CBAM + disagreement (uniform) | 0,8950 | 0,8764 ± 0,0129 | 0,7811 ± 0,0313 | 0,8130 | 0,7566 |
| A4 | CBAM + MCSDR (minority) | 0,9015 | 0,8848 ± 0,0174 | 0,7996 ± 0,0420 | 0,8303 | 0,7751 |

Catatan ablasi:

- A2 vs A1: weighted CE saja hampir tidak berefek (macro F1 +0,32 pp di test,
  −0,13 pp di validation).
- A4 vs A1: MCSDR minority memberi +0,54 pp macro F1 dan +1,87 pp Monilia F1
  di test, tetapi −0,08 pp / −0,46 pp di validation. Belum cukup untuk klaim
  superioritas.
- A3 paling tinggi di test (macro F1 0,8290; Monilia F1 0,6535) tetapi paling
  rendah di validation (0,8764; 0,7811). Pola ini tidak konsisten dan lebih
  masuk akal dibaca sebagai variasi seed/split daripada bukti uniform weighting
  lebih baik.
- A2/A3 memakai hyperparameter yang diturunkan dari E3 terpilih, bukan tuning
  terpisah untuk masing-masing komponen; perbandingan ablasi karenanya bersifat
  indikatif.

## 6. Analisis kelas minoritas dan generalisasi

- Pada test, support Monilia adalah 107 gambar (validation 126). Dengan
  `monilia_predicted` ~58 (test) dan recall ~0,49, model hanya menemukan sekitar
  53 dari 107 Monilia test dan melewatkan sekitar 54; precision tetap tinggi
  (~0,90). Di validation model memprediksi ~118 Monilia dan menemukan ~98
  (recall ~0,78).
- Jadi model sangat konservatif terhadap Monilia di test: precision tinggi,
  recall rendah. Gap validation → test cukup besar (misalnya Monilia F1 E3
  0,7996 → 0,6367, turun ~16,3 pp), mengindikasikan test set lebih sulit atau
  ada pergeseran distribusi/source antar-split.
- Karena kelompok gambar/grup dibagi utuh antar-split, variasi sulitnya gambar
  antar-split dan jumlah seed yang terbatas (3) membuat selisih kecil antar
  konfigurasi tidak bisa diklaim signifikan tanpa uji statistik tambahan.
- Std yang dilaporkan adalah std populasi (ddof=0); tidak ada klaim signifikansi
  statistik.

## 7. Keterbatasan

- Satu dataset dan satu split grup; generalisasi ke dataset lain belum diuji.
- Grouping memakai heuristik nama file/sesi tanpa metadata objek eksternal;
  grup yang tidak tertangkap dapat menimbulkan kebocoran halus.
- Deduplikasi memakai SHA-256 dan pHash threshold 4; threshold memengaruhi
  jumlah duplikat yang dieksklusi (lihat `docs/data/audit-split-summary.md`).
- Bounds default MCSDR tidak sesuai skala `D` aktual sehingga MCSDR cenderung
  bekerja sebagai lower-bound push yang lemah (lihat Bagian 3).
- E3 dipilih dari 14 kandidat pada validation yang sama (risiko overfit
  validation); test dievaluasi satu kali per run final.
- Source `monilia` tidak ada di validation (0 gambar) dan hanya 10 gambar di
  test; distribusi source antar-split tidak seimbang.
- A2/A3 memakai hyperparameter turunan E3, bukan tuning terpisah.
- Benchmark efisiensi hanya berlaku untuk environment tercatat (Tesla T4,
  warmup 20, iterasi 100) dan angka E2/E3 dibatasi noise runtime.
- 42 gambar Monilia dihapus manual sebelum audit final karena kualitas visual
  rendah; keputusan ini didokumentasikan dan dataset final yang dipakai adalah
  versi 4.229 file.

## 8. Verifikasi kriteria keberhasilan PRD

| # | Kriteria | Status | Bukti |
|---:|---|---|---|
| 1 | Seluruh dataset melalui pemeriksaan dan pembersihan | Terpenuhi | Audit 4.229 file → 3.650 clean; dedupe SHA-256 + pHash; manifest & ringkasan di `docs/data/` |
| 2 | Split train/val/test tanpa kebocoran diketahui | Terpenuhi | `split_summary.json`: `valid=true`, `errors=[]`, `leaking_groups=[]`, group-disjoint 1.652/142/144 |
| 3 | MobileNetV2 dan MobileNetV2-CBAM diimplementasikan | Terpenuhi | Model E1/E2, config, test unit, hasil eksperimen |
| 4 | MCSDR terintegrasi ke training | Terpenuhi | `MCSDRLoss`, E3/A4 dilatih dan dievaluasi; unit test MCSDR |
| 5 | Seluruh eksperimen utama dan ablation study dijalankan | Terpenuhi | E1–E3 dan A1–A4 masing-masing 3 seed; laporan NB04/NB05 |
| 6 | Hasil evaluasi tersedia untuk seluruh konfigurasi | Terpenuhi | Tabel E1–E3 dan A1–A4 (test & validation) di laporan ini |
| 7 | Performa kelas minoritas dapat dianalisis terukur | Terpenuhi | Monilia precision/recall/F1 dan `monilia_predicted` di semua konfigurasi; gap val→test dibahas |
| 8 | Hasil dapat direproduksi via config dan manifest | Terpenuhi dengan catatan | Config, seed, dan checksum manifest resmi Kaggle tercatat; reproduksi lokal pada Windows memberi selisih 1 gambar sehat/black dan split val/test 566/545 vs resmi 565/546 (lihat catatan di `docs/data/audit-split-summary.md`) |

Kesimpulan utama: pipeline dan seluruh eksperimen berhasil dijalankan sesuai
kriteria, dengan temuan ilmiah bahwa **CBAM memberi peningkatan yang jelas,
sedangkan MCSDR belum terbukti secara meyakinkan mengungguli baseline CBAM+CE**.
Hasil dilaporkan apa adanya sesuai PRD.
