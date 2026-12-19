# Catatan Audit dan Split Dataset Nyata

Tanggal eksekusi resmi (Kaggle): 2026-12-19.
Reproduksi lokal: 2026-12-19 (Windows, Python 3.10.6, Pillow 12.3.0,
SciPy 1.15.3, CPU).

Dataset final: `cocoa_dataset/` versi **4.229 file**. Sebelum pipeline final,
**42 gambar Monilia berkualitas visual rendah dihapus manual** atas keputusan
peneliti (dataset awal 4.271 file). Penghapusan dilakukan di luar pipeline;
pipeline audit/split tidak mengubah raw dataset versi final.

Sumber angka:

- Split resmi yang dipakai eksperimen: `docs/data/split_summary.json` (keluaran
  Notebook 02 pada eksekusi Kaggle).
- Audit/dedupe/grouping lokal: `docs/data/audit_summary.json` (hasil eksekusi
  ulang pipeline pada 4.229 file yang sama di lingkungan lokal).
- Manifest CSV lengkap tidak di-commit (berisi path gambar); checksum resmi
  dicatat di bawah.

> **Catatan reproduksi:** eksekusi lokal menghasilkan total clean yang sama
> (3.650) dan distribusi Monilia yang sama (724), tetapi terdapat selisih 1
> gambar antara kelas `healthy` dan `black_pod_rot` dibanding run Kaggle
> (lokal: healthy 1.529, black_pod_rot 1.397; split resmi Kaggle
> mengimplikasikan healthy 1.528, black_pod_rot 1.398). Akibatnya split lokal
> menghasilkan train/val/test = 2.539/566/545 (grup 1.652/142/145), sedangkan
> split resmi Kaggle = 2.539/565/546 (grup 1.652/142/144). Selisih kecil ini
> kemungkinan berasal dari perbedaan versi library (pHash Pillow/SciPy).
> Angka dan checksum **resmi** yang dipakai di laporan eksperimen adalah versi
> Kaggle di bagian 2; angka audit di bagian 1 adalah reproduksi lokal.

## 1. Audit dan Deduplikasi (reproduksi lokal pada 4.229 file)

- Total file: 4.229; readable: 4.229; unreadable: 0.
- Distribusi sebelum cleaning:
  `black_pod_rot` 1.694, `healthy` 1.807, `monilia` 728.
- SHA-256: 376 grup duplikat eksak, 381 kelebihan file duplikat,
  0 konflik label.
- pHash (threshold 4): 3.651 cluster, 495 grup duplikat, 578 kelebihan file,
  1 konflik label.
- Total setelah cleaning: 3.650 file.
- Distribusi setelah cleaning (lokal):
  `black_pod_rot` 1.397, `healthy` 1.529, `monilia` 724.
- Total dieksklusi lokal: 579 file dengan alasan:
  - `exact_duplicate`: 381
  - `near_duplicate`: 196
  - `label_conflict`: 2
- Distribusi source sebelum cleaning (lokal):
  `ID` 192, `bryan` 561, `cocoa3` 661, `monilia` 365, `nyarko` 2.260,
  `serrano` 190.

### Sensitivitas Threshold pHash (lokal)

| Threshold | clusters_total | clusters_with_duplicates | duplicate_excess | largest_cluster |
|---:|---:|---:|---:|---:|
| 0 | 3829 | 392 | 400 | 3 |
| 2 | 3776 | 428 | 453 | 4 |
| 4 | 3651 | 495 | 578 | 6 |
| 6 | 3435 | 577 | 794 | 6 |
| 8 | 3211 | 636 | 1018 | 10 |

Keputusan: threshold 4 dipertahankan sesuai config/spec. Threshold 4
mengeksklusi 578 kelebihan near-duplicate; threshold 6/8 lebih agresif
(794/1018), threshold 0/2 lebih konservatif tetapi menyisakan lebih banyak
duplikat. Sensitivitas dilaporkan apa adanya.

### Grouping Anti-Leakage (lokal)

- Jumlah grup: 1.939; singleton: 1.326; grup terbesar: 172 file.
- Grup multi-kelas: 52.
- Jumlah grup per source: `ID` 157, `bryan` 58, `cocoa3` 612,
  `monilia` 54, `nyarko` 912, `serrano` 146.
- Contoh grup besar:
  - `bryan:bryan_IMG:20240720T140325` — 172 file, kelas
    `black_pod_rot,monilia`.
  - `bryan:bryan_IMG:20240721T102549` — 104 file, kelas
    `black_pod_rot,monilia`.
  - `monilia:monilia_m3_IMG:20240227T103245` — 63 file, kelas `monilia`.

Grouping memakai heuristik prefix nama file + timestamp/sesi (gap > 10 menit
dianggap sesi baru) tanpa metadata objek eksternal; grup multi-kelas digabung
agar tidak bocor antar-split.

## 2. Split Group-Stratified 70/15/15 (resmi Kaggle)

Validasi: `valid=true`, `errors=[]`, tidak ada group overlap antar-split
(`leaking_groups=[]`).

| Split | File | Persentase | Deviasi (pp) | Grup | healthy | black_pod_rot | monilia |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 2.539 | 69,5616% | -0,4384 | 1.652 | 1.070 | 978 | 491 |
| val | 565 | 15,4795% | +0,4795 | 142 | 229 | 210 | 126 |
| test | 546 | 14,9589% | -0,0411 | 144 | 229 | 210 | 107 |
| **Total** | **3.650** | **100%** | — | **1.938** | **1.528** | **1.398** | **724** |

Toleransi: total ±2,0 pp (terpenuhi); per kelas ±5,0 pp (terpenuhi).

| Kelas | Train | Val | Test | Deviasi train (pp) | Deviasi val (pp) | Deviasi test (pp) |
|---|---:|---:|---:|---:|---:|---:|
| black_pod_rot | 978 | 210 | 210 | -0,0429 | +0,0215 | +0,0215 |
| healthy | 1.070 | 229 | 229 | +0,0262 | -0,0131 | -0,0131 |
| monilia | 491 | 126 | 107 | -2,1823 | +2,4033 | -0,2210 |

Distribusi source per split (jumlah file, resmi Kaggle):

| Source | Train | Val | Test |
|---|---:|---:|---:|
| ID | 163 | 20 | 9 |
| bryan | 151 | 208 | 201 |
| cocoa3 | 562 | 28 | 35 |
| monilia | 351 | 0 | 10 |
| nyarko | 1.130 | 304 | 288 |
| serrano | 182 | 5 | 3 |

Catatan: source `monilia` tidak memiliki sampel di validation (0 file) dan
hanya 10 file di test; seluruh sisanya (351) ada di train. Ini keterbatasan
distribusi source yang perlu disebut di laporan eksperimen.

## 3. Checksum Manifest Resmi (Kaggle)

| File | SHA-256 |
|---|---|
| `clean_manifest.csv` | `3bf9e8bc82290b852dae1c7cf5a71426d447b705dd5ca82a1160b4942017be2e` |
| `train.csv` | `fdec2324d02580e44a6869291d7067eb32ea91326d6c1cf5d1e8a8d85ec62237` |
| `val.csv` | `44d41b906061cee474b4c5dfa9222b5d5a0ec15e718fbcaabecf28c2c942b4f5` |
| `test.csv` | `15c2b1cf1d44bb15b4be029d73b15c9b09e47b00366ce628b8d5d38623460aec` |

Checksum hasil reproduksi lokal (berbeda karena selisih 1 gambar di atas):
`clean_manifest.csv` `ddb6d52aafb5ac6f79a450dfde47eb98dbd7a2a88c5b5661e999d49ce67d753d`,
`train.csv` `675e78d63f179932e8556122c05c0dc3efc0b5179496218ba23f2d303e00d2d0`,
`val.csv` `4925bf3b77b4b0082d22ed89973ce2ebc31fcfc73db0e0c654f06692d82a118b`,
`test.csv` `081d2741b8cf9129966cf52581787e98b364dd033b129e6528e2ed2eb1103cd0`.

`test.csv` dibuat pada tahap split tetapi belum dievaluasi; evaluasi test hanya
dilakukan untuk run final melalui test lock di runner/evaluator.
