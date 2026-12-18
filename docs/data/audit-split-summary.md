# Catatan Audit dan Split Dataset Nyata

Tanggal eksekusi: 2026-12-18 (lokal, Python 3.10.6, CPU).
Dataset: `cocoa_dataset/` (read-only, tidak diubah). Seed split: 42.
Sumber angka: `artifacts/manifests/audit_summary.json` dan
`artifacts/manifests/split_summary.json`; salinan JSON ada di folder ini.
Manifest CSV lengkap tidak di-commit (berisi path gambar); checksum tercatat
di bawah.

## 1. Audit dan Deduplikasi

- Total file: 4.271; readable: 4.271; unreadable: 0.
- Distribusi sebelum cleaning:
  `black_pod_rot` 1.694, `healthy` 1.807, `monilia` 770.
- SHA-256: 376 grup duplikat eksak, 381 kelebihan file duplikat,
  0 konflik label.
- pHash (threshold 4): 496 grup duplikat, 579 kelebihan file, 1 konflik label.
- Total setelah cleaning: 3.691 file.
- Distribusi setelah cleaning:
  `black_pod_rot` 1.397, `healthy` 1.529, `monilia` 765.
- Total dieksklusi: 580 file dengan alasan:
  - `exact_duplicate`: 381
  - `near_duplicate`: 197
  - `label_conflict`: 2

### Sensitivitas Threshold pHash

| Threshold | clusters_total | clusters_with_duplicates | duplicate_excess | largest_cluster |
|---:|---:|---:|---:|---:|
| 0 | 3871 | 392 | 400 | 3 |
| 2 | 3817 | 429 | 454 | 4 |
| 4 | 3692 | 496 | 579 | 6 |
| 6 | 3476 | 578 | 795 | 6 |
| 8 | 3252 | 637 | 1019 | 10 |

Keputusan: threshold 4 dipertahankan sesuai config/spec. Threshold 4
mengeksklusi 579 kelebihan near-duplicate (~15,7% dari file readable sebelum
cleaning) dan menghasilkan 1 konflik label. Threshold 6/8 jauh lebih agresif
(795/1019 kelebihan file); threshold 0/2 lebih konservatif tetapi
meninggalkan lebih banyak duplikat. Sensitivitas ini dilaporkan apa adanya.

### Grouping Anti-Leakage

- Jumlah grup: 1.940; singleton: 1.326; grup terbesar: 185 file.
- Grup multi-kelas: 52.
- Jumlah grup per source: `ID` 157, `bryan` 59, `cocoa3` 612,
  `monilia` 54, `nyarko` 912, `serrano` 146.
- Distribusi file per source sebelum cleaning: `ID` 192, `bryan` 597,
  `cocoa3` 661, `monilia` 371, `nyarko` 2260, `serrano` 190.
- Contoh grup besar:
  - `bryan:bryan_IMG:20240720T140325` — 185 file, kelas
    `black_pod_rot,monilia`.
  - `bryan:bryan_IMG:20240721T102549` — 120 file, kelas
    `black_pod_rot,monilia`.
  - `monilia:monilia_m3_IMG:20240227T103245` — 65 file, kelas `monilia`.

Grouping memakai heuristik prefix nama file + timestamp/sesi (gap > 10 menit
dianggap sesi baru) tanpa metadata objek eksternal; grup multi-kelas
digabung agar tidak bocor antar-split.

## 2. Split Group-Stratified 70/15/15

Validasi: `valid=true`, `errors=[]`, tidak ada group overlap antar-split
(diverifikasi ulang di notebook 02).

| Split | File | Persentase | Deviasi (pp) | Grup |
|---|---:|---:|---:|---:|
| train | 2561 | 69.3850% | -0.6150 | 1654 |
| val | 555 | 15.0366% | +0.0366 | 143 |
| test | 575 | 15.5784% | +0.5784 | 143 |

Toleransi: total ±2.0 pp (terpenuhi); per kelas ±5.0 pp (terpenuhi).

| Kelas | Train | Val | Test | Deviasi train (pp) | Deviasi val (pp) | Deviasi test (pp) |
|---|---:|---:|---:|---:|---:|---:|
| black_pod_rot | 978 | 210 | 209 | +0.0072 | +0.0322 | -0.0394 |
| healthy | 1070 | 230 | 229 | -0.0196 | +0.0425 | -0.0229 |
| monilia | 513 | 115 | 137 | -2.9412 | +0.0327 | +2.9085 |

Distribusi source per split (jumlah file):

| Source | Train | Val | Test |
|---|---:|---:|---:|
| ID | 162 | 23 | 7 |
| bryan | 175 | 226 | 194 |
| cocoa3 | 576 | 27 | 23 |
| monilia | 367 | 0 | 0 |
| nyarko | 1100 | 277 | 344 |
| serrano | 181 | 2 | 7 |

Catatan: seluruh file source `monilia` (367) masuk ke train karena constraint
grup; deviasi kelas Monilia masih dalam toleransi (±5 pp). Ini keterbatasan
distribusi source yang perlu disebut di laporan eksperimen.

## 3. Checksum Manifest

| File | SHA-256 |
|---|---|
| `clean_manifest.csv` | `3bd18e5389ef72391a1fa2dc6e9806cc6b30670fec9074a76d1f4623f8a45558` |
| `train.csv` | `5969a386bbb5556a813c16e2512f4ac0e0866e79ff7fa983a9dfbb9d68bf925a` |
| `val.csv` | `3e8470c36ee0862d6baf703b8856111e00fe6feddf6ba82fc893dc20d155ecd2` |
| `test.csv` | `d9691712ab8d568549e4e336c23ce952e6886e3a3b3fa4ebd71503efdd651a13` |

`test.csv` dibuat pada tahap ini tetapi belum dievaluasi; evaluasi test hanya
dilakukan untuk run final melalui test lock di runner/evaluator.
