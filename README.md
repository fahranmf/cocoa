# Cocoa MCSDR — Klasifikasi Penyakit Buah Kakao

Pipeline riset end-to-end untuk klasifikasi 3 kelas kondisi buah kakao
(`healthy` = 0, `black_pod_rot` = 1, `monilia` = 2) dengan MobileNetV2, CBAM,
dan regularisasi *Minority-Aware Channel-Spatial Disagreement Regularization*
(MCSDR).

Proyek ini mencakup audit kualitas dataset dan anti-leakage grouping,
split group-stratified, eksperimen utama (E1 baseline MobileNetV2, E2 + CBAM,
E3 + CBAM + MCSDR), hyperparameter tuning berbasis validation, studi ablasi
A1–A4, evaluasi test terkunci satu kali per run final, benchmark efisiensi,
dan laporan otomatis.

## Struktur Proyek

```text
cocoa/
├── configs/
│   ├── base.yaml                         # default model/training/loss
│   ├── data.yaml                         # path, split, threshold pHash
│   ├── experiments/                      # E1, E2, E3, A2, A3
│   ├── sweeps/                           # tuning alpha×lambda dan bounds
│   └── final/final_seeds.yaml            # daftar run final dan seed
├── src/cocoa_mcsdr/
│   ├── config.py                         # loader + validasi config
│   ├── data/                             # audit, dedupe, grouping, split, dataset
│   ├── models/                           # MobileNetV2, CBAM
│   ├── losses/                           # MCSDR (JSD, boundary penalty, bobot)
│   ├── training/                         # metrics, checkpoint, engine
│   ├── experiments/                      # registry, runner, aggregate
│   ├── evaluation/                       # evaluator (test lock), efisiensi, plot
│   ├── utils/                            # seed, workspace, atomic IO, logging
│   └── cli.py                            # CLI `python -m cocoa_mcsdr`
├── notebooks/
│   ├── _bootstrap.py                     # bootstrap lokal/Kaggle + restore snapshot
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_dataset_preprocessing.ipynb
│   ├── 03_model_development.ipynb
│   ├── 04_main_experiments.ipynb
│   └── 05_ablation_study.ipynb
├── tests/                                # unit + smoke test lokal (tanpa network)
├── docs/
│   ├── superpowers/specs/                # spesifikasi desain
│   ├── superpowers/plans/                # rencana implementasi
│   └── data/                             # catatan audit + split data nyata
├── cocoa_dataset/                        # raw dataset (tidak di-commit/diubah)
├── artifacts/                            # workspace lokal (di-ignore git)
├── pyproject.toml
└── README.md
```

Raw dataset `cocoa_dataset/` tidak diubah oleh pipeline. Semua manifest,
checkpoint, metrik, tabel, dan plot ditulis ke workspace (`artifacts/` secara
lokal atau `/kaggle/working/cocoa-artifacts` di Kaggle) dan tidak di-commit.

## Setup Lokal

Prasyarat: Python 3.10+ (dikembangkan dengan 3.10.6). Contoh di PowerShell
Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Jika PowerShell memblokir aktivasi script, panggil interpreter secara langsung:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Di Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Dependensi utama: PyTorch, TorchVision, NumPy, pandas, scikit-learn, Pillow,
SciPy, Matplotlib, PyYAML. Dataset mentah diletakkan di `cocoa_dataset/` pada
root repo dengan tiga subfolder kelas: `healthy/`, `black_pod_rot/`,
`monilia/`.

## Menjalankan Test

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Test lokal berjalan di CPU tanpa network dan memakai data sintetis. Test
mencakup audit/SHA/pHash, grouping/split, dataset/transformasi, CBAM, MCSDR,
model E1–E3, metrik, engine/checkpoint/registry, evaluator/test lock,
agregasi, serta pipeline smoke end-to-end.

## Audit dan Split Dataset Lokal

Jalankan dari root repo setelah raw dataset tersedia:

```powershell
.\.venv\Scripts\python.exe -m cocoa_mcsdr audit --config configs/data.yaml
.\.venv\Scripts\python.exe -m cocoa_mcsdr split --config configs/data.yaml
```

Atau melalui notebook `01_dataset_exploration.ipynb` lalu
`02_dataset_preprocessing.ipynb`. Output ditulis ke
`artifacts/manifests/`:

- `audit_summary.json`, `audit_samples.csv`
- `clean_manifest.csv`, `excluded.csv`
- `train.csv`, `val.csv`, `test.csv`
- `split_summary.json` (berisi proporsi, deviasi, jumlah grup, checksum)

Audit bersifat idempotent dan tidak menulis apa pun ke raw dataset. Split
memakai seed 42, target 70/15/15, grup anti-leakage (SHA-256, pHash threshold
4, heuristik prefix/sesi nama file dengan gap 10 menit), serta toleransi
deviasi total ±2 pp dan per kelas ±5 pp. `test.csv` dibuat tetapi tidak dibaca
sampai evaluasi final.

Ringkasan hasil audit/split data nyata yang dipakai di proyek ini ada di
`docs/data/audit-split-summary.md` beserta salinan JSON ringkasannya.

## Hasil Penelitian

Ringkasan hasil akhir E1–E3, tuning, efisiensi, ablasi A1–A4, keterbatasan,
dan verifikasi kriteria keberhasilan PRD ada di
`docs/experiments/results.md`. Penjelasan sederhana perbandingan MobileNetV2,
+CBAM, dan +CBAM+MCSDR untuk pembaca umum ada di
`docs/experiments/penjelasan-model.md`. Laporan mentah Notebook 04 dan 05
disalin ke `docs/experiments/reports/`.

Dataset final yang dipakai eksperimen adalah versi 4.229 file (42 gambar
Monilia berkualitas visual rendah dihapus manual sebelum pipeline final,
menyisakan 3.650 file clean). Split resmi dari eksekusi Kaggle: train 2.539,
validation 565, test 546.

### Smoke Test Lokal (CPU)

Smoke test bukan hasil penelitian dan tidak boleh mengotori workspace utama.
Gunakan workspace terpisah:

```powershell
.\.venv\Scripts\python.exe -m cocoa_mcsdr train `
  --config configs/experiments/e1_mobilenetv2.yaml `
  --seed 42 --max-epochs 1 --limit-train 64 --limit-val 32 `
  --workspace artifacts_smoke
```

Atau jalankan `notebooks/03_model_development.ipynb` dari atas ke bawah.
Notebook 03 memakai run mini seed 999 dengan subset train/val dan
`image_size=64`, lalu memeriksa save/load checkpoint. Smoke test tidak membuat
atau membaca artefak test.

## Alur Kaggle

### 1. Siapkan dua Kaggle Dataset

1. **Raw dataset** — upload folder `cocoa_dataset/` (berisi `healthy/`,
   `black_pod_rot/`, `monilia/`) sebagai Kaggle Dataset, misalnya bernama
   `cocoa-raw`. Dataset boleh berisi folder `cocoa_dataset` di root atau
   langsung tiga folder kelas; bootstrap mendeteksi keduanya.
2. **Kode** — upload folder `src/`, `configs/`, dan `notebooks/` dari repo
   (tanpa `.venv`, `artifacts/`, atau `cocoa_dataset/`) sebagai Kaggle Dataset,
   misalnya bernama `cocoa-code`.

### 2. Buat Notebook Kaggle

- Buat notebook Python baru di Kaggle.
- Attach dataset `cocoa-raw` dan `cocoa-code` melalui tombol **Add Input**.
- Set **Settings → Accelerator → GPU T4 x1** dan **Internet → On**
  (diperlukan untuk mengunduh bobot ImageNet pretrained).
- Import notebook `01`–`05` dari repo (misalnya melalui **File → Import
  Notebook**) atau salin selnya ke notebook Kaggle, lalu jalankan berurutan.
- Sel bootstrap pada notebook mencari `notebooks/_bootstrap.py` di
  `/kaggle/input` hingga 4 level (mendukung `/kaggle/input/<dataset>/...`
  maupun mount bertingkat `/kaggle/input/datasets/<user>/<dataset>/...`) dan
  menambahkan `src/` ke `sys.path`. Workspace otomatis menjadi
  `/kaggle/working/cocoa-artifacts`, dan lokasi raw dataset di-set lewat
  `COCOA_DATA_ROOT` (secara otomatis atau manual lewat environment variable).

### 3. Urutan Notebook

| Urutan | Notebook | Isi | Output utama (workspace) |
|---|---|---|---|
| 1 | `01_dataset_exploration.ipynb` | Audit, dedupe, grouping, distribusi kelas/source, sensitivitas pHash, sample grid | `manifests/audit_*`, `manifests/clean_manifest.csv`, `manifests/excluded.csv`, `reports/01_exploration/` |
| 2 | `02_dataset_preprocessing.ipynb` | Split group-stratified + assertion anti-leakage dan toleransi | `manifests/train.csv`, `val.csv`, `test.csv`, `split_summary.json`, `reports/02_preprocessing/` |
| 3 | `03_model_development.ipynb` | Cek GPU/environment, unit check CBAM/MCSDR/metrik, forward/backward E1–E3 pretrained, mini training 1 epoch, save/load checkpoint | run smoke seed 999 di `runs/`, `smoke_checks/notebook03_smoke_summary.json` |
| 4 | `04_main_experiments.ipynb` | Tuning Tahap A (alpha×lambda, 12 run), referensi E2 seed 42 + distribusi D train/val, tuning Tahap B (bounds), ranking validation, `e3_selected.json`, run final E1/E2/E3 × 3 seed, benchmark efisiensi, agregasi + plot + laporan | `configs/e3_selected.json`, `reports/04_main/` (termasuk `tuning_results.csv`, `summary.csv`, `per_run.csv`, `report.md`) |
| 5 | `05_ablation_study.ipynb` | Derivasi config A2/A3 dari `e3_selected.json`, run final A2/A3 × 3 seed, reuse E2/E3 sebagai A1/A4, agregasi + plot + laporan | `reports/05_ablation/` (`ablation_val.csv`, `ablation_test.csv`, `report.md`) |

Jangan lanjut dari notebook 03 ke 04 sebelum seluruh smoke check lulus. Jangan
lanjut ke 05 sebelum notebook 04 selesai dan `artifacts/configs/e3_selected.json`
terbentuk.

### 4. Resume dan Snapshot Antar-Sesi Kaggle

Notebook dapat dijalankan ulang dari atas kapan pun; run yang sudah
`completed` otomatis di-skip dan run yang terputus (`running`) dilanjutkan dari
`last.pt` (jika config, seed, code hash, dan checksum manifest sama).

Langkah membawa artefak ke sesi berikutnya:

1. Di akhir sesi, pastikan folder `/kaggle/working/cocoa-artifacts` tersimpan
   di output notebook. Cara paling sederhana: unduh folder tersebut (atau
   zip-nya) dari panel output Kaggle, lalu unggah sebagai Kaggle Dataset baru,
   misalnya `cocoa-artifacts-v1`. Alternatifnya, gunakan fitur Kaggle untuk
   membuat dataset dari output/versi notebook.
2. Pada sesi berikutnya, attach dataset `cocoa-raw`, `cocoa-code`, dan
   snapshot `cocoa-artifacts-vN` ke notebook.
3. Sel bootstrap notebook 02–05 memanggil `restore_snapshot()` yang mencari
   folder snapshot di `/kaggle/input` hingga 4 level (termasuk
   `/kaggle/input/datasets/<user>/<dataset>/{manifests,runs}`), lalu menyalin
   file ke `/kaggle/working/cocoa-artifacts` tanpa menimpa file yang sudah ada.
   Jika posisi snapshot berbeda, set environment variable `COCOA_SNAPSHOT_DIR`
   ke folder yang berisi `manifests/`, `runs/`, `configs/`, dan `reports/`.
4. Jalankan notebook dari atas. Notebook 04/05 akan melanjutkan run yang belum
   selesai.

Jika sesi terputus di tengah tuning, isi `MAX_RUNS_PER_SESSION` di notebook 04
dengan angka (misalnya `4`) untuk membatasi jumlah run per sesi, simpan
snapshot, lalu lanjutkan di sesi berikutnya. Default `None` berarti semua run
dijalankan dalam satu sesi. Notebook akan menghentikan sel dengan pesan jelas
bila Tahap A atau Tahap B belum lengkap.

## Test Lock dan Aturan Evaluasi

- Tuning (Tahap A dan B) selalu `final=false`; hanya membaca `train.csv` dan
  `val.csv`.
- `test.csv` hanya boleh dibaca oleh `final_evaluate` untuk run final
  (`final=true`). `evaluate_disagreement_split` hanya mengizinkan split
  `train`/`val`.
- Setelah test dievaluasi, status `test_evaluated=true` dan hasilnya tidak
  dihitung ulang; menjalankan ulang runner akan men-skip run final tersebut.
- Pemilihan config final E3 hanya memakai validation dengan urutan: macro F1
  tertinggi, lalu F1 Monilia tertinggi, lalu validation loss terendah.
- Config A2 dan A3 di notebook 05 diturunkan dari `e3_selected.json` (alpha,
  lambda, dan bounds terpilih tetap terbawa):
  - A2: CBAM + CE dengan `ce_weighting=minority`, MCSDR nonaktif.
  - A3: CBAM + MCSDR `weighting=uniform`, CE biasa (`ce_weighting=none`).
- A1 memakai ulang run final E2 dan A4 memakai ulang run final E3 pada seed
  yang sama (tanpa training duplikat).

## Perkiraan Jumlah Run dan Waktu

- Tuning Tahap A (alpha × lambda, seed 42): 12 run E3.
- Tuning Tahap B (bounds dari distribusi D validation E2): maksimal 2 run baru
  karena kandidat bounds default dengan alpha/lambda terbaik sudah selesai di
  Tahap A.
- Main experiment E1, E2, E3 × seed 42, 123, 2024: 9 run.
- Ablasi A2, A3 × seed 42, 123, 2024: 6 run.
- A1/A4 memakai ulang E2/E3; total sekitar 29 training run.

Di Kaggle GPU T4 dengan batch size 32 dan `image_size=224`, satu run dibatasi
maksimal 50 epoch dengan early stopping (patience 8) dan ReduceLROnPlateau;
perkiraan kasar 5–10 menit per run tergantung kapan early stopping berhenti,
sehingga total eksperimen sekitar 3–5 jam GPU ditambah benchmark efisiensi dan
waktu menulis artefak. Waktu aktual dapat berbeda; pecah ke beberapa sesi
dengan snapshot bila diperlukan. Notebook 03 smoke test hanya beberapa detik
di CPU lokal dan jauh lebih cepat di T4.

## Troubleshooting

- **Raw dataset tidak ditemukan** — pastikan `cocoa_dataset/` berada di root
  repo lokal atau dataset raw sudah di-attach di Kaggle dengan subfolder
  `healthy/`, `black_pod_rot/`, `monilia/`. Alternatif: set `COCOA_DATA_ROOT`
  ke path folder dataset.
- **Manifest train/val/test belum ada** — jalankan audit + split (notebook
  01–02 atau CLI), atau attach snapshot yang berisi `manifests/`. Pastikan
  `COCOA_WORKSPACE` (default `/kaggle/working/cocoa-artifacts` di Kaggle,
  `artifacts/` lokal) menunjuk workspace yang benar.
- **GPU tidak terdeteksi** — cek Settings notebook Kaggle: Accelerator GPU T4,
  lalu restart sesi dan jalankan `setup_session`/notebook 03 untuk melihat
  `cuda_available: True`.
- **Gagal mengunduh pretrained ImageNet** — aktifkan Internet di Settings
  Kaggle. Notebook 03 sengaja punya fallback `pretrained=False` dengan
  peringatan agar smoke test tetap jalan offline, tetapi eksperimen final
  harus memakai `model.pretrained: true` dengan bobot pretrained yang berhasil
  dimuat.
- **CUDA out of memory** — turunkan `training.batch_size` (misalnya 16) atau
  `data.image_size` di config terkait; pipeline tidak mengubah config otomatis.
  Perbaiki penyebabnya lalu jalankan ulang run yang gagal dengan `--retry`
  (CLI) atau `retry=True` pada runner.
- **Run failed tidak di-retry otomatis** — status `failed` di-skip oleh runner
  agar kegagalan tidak berulang tanpa perbaikan. Setelah memperbaiki config,
  jalankan ulang dengan `retry=True`, misalnya:

  ```powershell
  .\.venv\Scripts\python.exe -m cocoa_mcsdr train `
    --config configs/experiments/e3_mobilenetv2_cbam_mcsdr.yaml `
    --seed 42 --workspace artifacts --retry
  ```

- **Fingerprint mismatch / resume ditolak** — pastikan kode, config, manifest,
  dan seed sama dengan run yang tersimpan. Mengubah file di `src/`,
  `configs/`, atau isi manifest akan menghasilkan fingerprint/run ID baru.
  Jangan mengubah kode atau config di tengah rangkaian eksperimen.
- **Split gagal memenuhi toleransi** — jangan longgarkan toleransi secara
  diam-diam. Periksa distribusi ukuran grup, grup multi-kelas, dan deviasi per
  kelas; bila tetap gagal, laporkan deviasi sebelum melanjutkan eksperimen.
- **Notebook tidak menemukan `_bootstrap.py`** — jalankan dari root repo atau
  attach dataset kode yang berisi `notebooks/_bootstrap.py`, `src/`, dan
  `configs/`. Di Kaggle, pastikan dataset kode ter-attach dengan struktur
  folder tersebut.
