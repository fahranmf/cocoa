# Implementation Plan — Cocoa MCSDR Research Pipeline

**Spec:** `docs/superpowers/specs/2026-12-18-cocoa-mcsdr-design.md`  
**Status:** Ready for execution  
**Target environment:** local CPU for development/tests, Kaggle T4 for full experiments  
**Working directory:** `C:\Users\Fahran\Downloads\cocoa`

---

## 1. Goal

Bangun pipeline riset end-to-end yang:

- Mengaudit dan membersihkan dataset mentah tanpa mengubah file asli.
- Membentuk grup anti-leakage dan split 70/15/15 yang reproducible.
- Mengimplementasikan E1, E2, E3, serta ablation A1-A4.
- Menjalankan tuning, repeated seeds, evaluasi, dan benchmark efisiensi di Kaggle.
- Menyimpan setiap run secara resumable dan dapat diaudit.

Plan ini mengikuti spec yang sudah disetujui. Tidak ada perubahan scope: full research package, modular `src/`, notebook tipis, dan eksekusi lintas sesi.

---

## 2. Aturan Eksekusi

1. **TDD:** tulis test yang gagal, implementasi minimum, test lulus, lalu refactor.
2. **Test lokal tidak boleh butuh GPU atau internet.** Gunakan `pretrained=False` dan dataset sintetis di `tmp_path`.
3. **Jangan commit** `cocoa_dataset/`, `artifacts/`, checkpoint, atau output notebook.
4. **Satu phase = satu commit** setelah semua test phase tersebut lulus.
5. **Jangan menjalankan eksperimen penuh** sebelum smoke test notebook 03 lulus.
6. **Test set terkunci.** Jangan membuat kode tuning yang membaca `test.csv`.
7. **Semua path artefak** harus bisa di-override lewat config/env; jangan hardcode path Kaggle.
8. **Semua angka laporan** berasal dari registry, bukan input manual.

---

## 3. Dependensi dan Environment

### 3.1 `pyproject.toml`

Buat project metadata:

```toml
[project]
name = "cocoa-mcsdr"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = [
  "torch>=2.0",
  "torchvision>=0.15",
  "numpy>=1.24",
  "pandas>=2.0",
  "scikit-learn>=1.3",
  "Pillow>=10.0",
  "scipy>=1.10",
  "matplotlib>=3.7",
  "PyYAML>=6.0",
]

[project.optional-dependencies]
dev = ["pytest>=8.0", "pytest-cov>=5.0"]

[project.scripts]
cocoa-mcsdr = "cocoa_mcsdr.cli:main"

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q"
```

### 3.2 Verifikasi awal

```powershell
python --version
python -c "import torch, torchvision, PIL, numpy, pandas, sklearn, scipy, yaml; print('deps ok')"
```

Kalau dependensi belum ada:

```powershell
python -m pip install -e ".[dev]"
```

### 3.3 Catatan Kaggle

- Kaggle sudah menyediakan PyTorch, Torchvision, NumPy, pandas, scikit-learn, Pillow, SciPy, Matplotlib.
- Notebook menambahkan folder `src/` dari Kaggle Input ke `sys.path`; tidak perlu `pip install`.
- Pretrained weights diunduh saat runtime; internet harus aktif.

---

## 4. Struktur File yang Akan Dibuat

```text
configs/
  base.yaml
  data.yaml
  experiments/e1_mobilenetv2.yaml
  experiments/e2_mobilenetv2_cbam.yaml
  experiments/e3_mobilenetv2_cbam_mcsdr.yaml
  experiments/a2_weighted_ce.yaml
  experiments/a3_uniform_disagreement.yaml
  sweeps/tuning_alpha_lambda.yaml
  sweeps/tuning_bounds.yaml
  final/final_seeds.yaml

src/cocoa_mcsdr/
  __init__.py
  __main__.py
  cli.py
  config.py
  data/
    __init__.py
    audit.py
    dedupe.py
    grouping.py
    split.py
    dataset.py
    transforms.py
  models/
    __init__.py
    cbam.py
    mobilenetv2.py
  losses/
    __init__.py
    mcsdr.py
  training/
    __init__.py
    metrics.py
    checkpoint.py
    engine.py
  evaluation/
    __init__.py
    evaluator.py
    efficiency.py
    visualization.py
  experiments/
    __init__.py
    registry.py
    runner.py
    aggregate.py
  utils/
    __init__.py
    seed.py
    workspace.py
    io.py
    logging.py

notebooks/
  _bootstrap.py
  01_dataset_exploration.ipynb
  02_dataset_preprocessing.ipynb
  03_model_development.ipynb
  04_main_experiments.ipynb
  05_ablation_study.ipynb

tests/
  test_config.py
  test_seed.py
  test_audit_dedupe.py
  test_grouping_split.py
  test_dataset_transforms.py
  test_cbam.py
  test_mcsdr.py
  test_models.py
  test_metrics.py
  test_engine_registry.py
  test_evaluation_aggregate.py
  test_pipeline_smoke.py

README.md
```

### 4.1 Config contracts

`configs/base.yaml` menyimpan default lintas eksperimen:

```yaml
project:
  name: cocoa-mcsdr
  class_names: [healthy, black_pod_rot, monilia]

data:
  raw_root: null
  manifest_dir: artifacts/manifests
  image_size: 224
  num_workers: 2
  phash_threshold: 4
  session_gap_minutes: 10
  split_ratio: [0.70, 0.15, 0.15]
  split_seed: 42
  tolerance_total_pp: 2.0
  tolerance_class_pp: 5.0

model:
  variant: baseline
  pretrained: true
  dropout: 0.2
  cbam_reduction: 16
  cbam_kernel_size: 7

training:
  epochs: 50
  batch_size: 32
  optimizer: adam
  lr: 0.0001
  weight_decay: 0.0001
  amp: true
  early_stopping:
    monitor: val_macro_f1
    patience: 8
    min_delta: 0.0
  scheduler:
    name: reduce_lr_on_plateau
    monitor: val_loss
    factor: 0.5
    patience: 4
    min_lr: 1.0e-7

loss:
  ce_weighting: none
  mcsdr:
    enabled: false
    weighting: minority
    lambda: 0.05
    alpha: 0.5
    delta_min: 0.05
    delta_max: 0.25
```

`configs/data.yaml` adalah overlay untuk tahap data:

```yaml
data:
  phash_threshold: 4
  session_gap_minutes: 10
  split_ratio: [0.70, 0.15, 0.15]
  split_seed: 42
  tolerance_total_pp: 2.0
  tolerance_class_pp: 5.0
```

Experiment config memakai overlay `base.yaml`:

```yaml
experiment:
  id: E3
  name: mobilenetv2_cbam_mcsdr

model:
  variant: cbam

loss:
  ce_weighting: none
  mcsdr:
    enabled: true
    weighting: minority
    lambda: 0.05
    alpha: 0.5
    delta_min: 0.05
    delta_max: 0.25
```

Sweep config memakai `base_config` + grid dotted keys:

```yaml
base_config: configs/experiments/e3_mobilenetv2_cbam_mcsdr.yaml
seeds: [42]
grid:
  loss.mcsdr.alpha: [0.25, 0.50, 0.75]
  loss.mcsdr.lambda: [0.01, 0.05, 0.10, 0.50]
```

Final seed config:

```yaml
base_configs:
  - configs/experiments/e1_mobilenetv2.yaml
  - configs/experiments/e2_mobilenetv2_cbam.yaml
  - configs/experiments/e3_mobilenetv2_cbam_mcsdr.yaml
seeds: [42, 123, 2024]
final: true
```

Config loader harus mendukung merge bertingkat untuk dotted keys pada sweep dan menolak key yang tidak dikenal.

---

## 5. Phase 0 — Scaffold, Config, Seed, Workspace

### Task 0.1 — Buat package skeleton

**Files:**
- `src/cocoa_mcsdr/__init__.py`
- `src/cocoa_mcsdr/__main__.py`
- semua `__init__.py` di subpackage
- `pyproject.toml`

**Steps:**
1. Buat folder dan file kosong sesuai struktur.
2. Pastikan `python -c "import cocoa_mcsdr"` berhasil setelah editable install.
3. Tambahkan versi package `__version__ = "0.1.0"`.

**Verification:**
```powershell
python -m pip install -e ".[dev]"
python -c "import cocoa_mcsdr; print(cocoa_mcsdr.__version__)"
```

---

### Task 0.2 — Implementasi config loader dan validasi

**Files:**
- `src/cocoa_mcsdr/config.py`
- `configs/base.yaml`
- `configs/data.yaml`
- `tests/test_config.py`

**Behavior:**
- Load YAML base, lalu deep-merge dengan experiment YAML.
- Resolve path relatif terhadap root proyek/workspace.
- Validasi field wajib dan nilai:
  - `class_names` tepat tiga kelas.
  - `split_ratio` berjumlah 1.0.
  - `phash_threshold >= 0`.
  - `delta_min < delta_max` dan keduanya di `[0, 1]`.
  - `alpha > 0`, `lambda >= 0`.
  - `ce_weighting` hanya `none`/`minority`.
  - `mcsdr.weighting` hanya `uniform`/`minority`.
- Simpan config yang sudah di-resolve sebagai dict canonical (sorted keys, JSON).
- Sediakan fungsi hash canonical config.

**TDD:**
1. Test load base + override.
2. Test invalid values ditolak dengan pesan field yang jelas.
3. Test canonical hash stabil terhadap urutan key.
4. Test path resolution lokal dan override env.

**Verification:**
```powershell
pytest tests/test_config.py -q
```

---

### Task 0.3 — Seed dan reproducibility helper

**Files:**
- `src/cocoa_mcsdr/utils/seed.py`
- `tests/test_seed.py`

**Behavior:**
- `set_seed(seed)` mengatur Python, NumPy, PyTorch CPU/CUDA.
- `configure_determinism()` mengatur `cudnn.deterministic=True`, `cudnn.benchmark=False`, dan deterministic algorithms dengan `warn_only=True`.
- `seed_worker(worker_id)` deterministik.
- `make_generator(seed)` untuk DataLoader.

**TDD:**
- Dua pemanggilan `set_seed(42)` menghasilkan angka random yang sama.
- Generator DataLoader dengan seed sama menghasilkan urutan yang sama.
- Setting determinism tidak error di CPU.

**Verification:**
```powershell
pytest tests/test_seed.py -q
```

---

### Task 0.4 — Workspace/path helper dan atomic IO

**Files:**
- `src/cocoa_mcsdr/utils/workspace.py`
- `src/cocoa_mcsdr/utils/io.py`
- `src/cocoa_mcsdr/utils/logging.py`
- `tests/test_config.py` (tambahan path test)

**Behavior:**
- `resolve_workspace()`:
  - Prioritas `COCOA_WORKSPACE`.
  - Default lokal: `<repo>/artifacts`.
  - Default Kaggle: `/kaggle/working/cocoa-artifacts`.
- `resolve_data_root()`:
  - Prioritas `COCOA_DATA_ROOT`.
  - Cari folder `cocoa_dataset` di root repo atau `/kaggle/input/*/cocoa_dataset`.
  - Error jelas jika tidak ditemukan.
- `resolve_code_root()`:
  - Prioritas `COCOA_CODE_ROOT`.
  - Cari folder yang berisi `src/cocoa_mcsdr` atau `cocoa_mcsdr`.
- `setup_session(config)`:
  - Set seed, determinism, device.
  - Print environment: Python, PyTorch, Torchvision, CUDA, GPU, path.
- `write_json_atomic`, `write_csv_atomic`, `sha256_file`, `sha256_text`.

**TDD:**
- Override env menghasilkan path yang benar.
- Atomic write tidak meninggalkan file sementara.
- Missing data root menghasilkan error yang menyebut path yang dicari.

**Verification:**
```powershell
pytest tests/test_config.py -q
```

---

## 6. Phase 1 — Data Audit, Dedupe, Grouping, Split

### Task 1.1 — Audit gambar dan pHash

**Files:**
- `src/cocoa_mcsdr/data/audit.py`
- `tests/test_audit_dedupe.py`

**Behavior:**
- `parse_source(filename)` mengembalikan prefix sumber.
- `inspect_image(path)` mengembalikan `width`, `height`, `readable`.
- `compute_sha256(path)`.
- `compute_phash(path)`:
  - Grayscale, resize 32×32 LANCZOS.
  - DCT-II, ambil 8×8 low-frequency.
  - DC = 0; threshold median; simpan `uint64`.
- `audit_dataset(raw_root, class_names)` menghasilkan DataFrame dengan kolom:
  ```text
  sample_id, rel_path, class_name, class_idx, source, sha256, phash,
  width, height, readable
  ```
- File corrupt tetap masuk DataFrame dengan `readable=False`.
- `find_phash_clusters(phash_values, threshold)` memakai union-find dan chunked pairwise Hamming.
- `write_audit_outputs(df, workspace)` menulis:
  - `audit_samples.csv`
  - `sha_groups.csv`
  - `phash_clusters.csv`
  - `audit_summary.json`

**TDD:**
1. Dua file identik punya SHA dan pHash sama.
2. Dua file berbeda menghasilkan pHash yang valid (range 64-bit).
3. File corrupt terdeteksi tanpa exception.
4. Cluster pHash terbentuk pada threshold yang ditentukan.
5. Source parsing untuk keenam prefix.

**Verification:**
```powershell
pytest tests/test_audit_dedupe.py -q
```

---

### Task 1.2 — Deduplikasi dan exclusion manifest

**Files:**
- `src/cocoa_mcsdr/data/dedupe.py`
- `tests/test_audit_dedupe.py` (tambahan)

**Behavior:**
- `select_canonical(group)`:
  1. Resolusi terbesar.
  2. Ukuran file terbesar.
  3. Path relatif terkecil.
- `build_clean_manifest(audit_df, phash_threshold)`:
  - Quarantine cluster SHA/pHash yang beda label.
  - Collapse duplikat exact/near-duplicate berlabel sama.
  - Exclude file unreadable.
  - Hasilkan `clean_manifest` dan `excluded` dengan alasan:
    - `exact_duplicate`
    - `near_duplicate`
    - `label_conflict`
    - `unreadable`
- `excluded.csv` memuat `rel_path`, `reason`, `canonical_rel_path`, `group_key`.
- Jumlah per kelas dan total dilaporkan.

**TDD:**
- Exact duplicate same-label → satu file tersisa.
- Exact duplicate cross-label → semua file cluster ter-exclude.
- pHash near-duplicate same-label → satu file tersisa.
- Unreadable → exclude.
- Canonical selection deterministik.

**Verification:**
```powershell
pytest tests/test_audit_dedupe.py -q
```

---

### Task 1.3 — Grouping heuristic anti-leakage

**Files:**
- `src/cocoa_mcsdr/data/grouping.py`
- `tests/test_grouping_split.py`

**Behavior:**
- `parse_timestamp(filename)` untuk tiga pola timestamp.
- `session_group_key(source, filename, gap_minutes)`:
  - Urutkan timestamp per source/series/hari.
  - Gap > 10 menit → group baru.
  - Group ID memakai waktu awal sesi, mis. `bryan:20240720T125436`.
- `assign_group_ids(clean_manifest)`:
  - `nyarko:<base_id>`
  - `cocoa3:<base_id>`
  - `serrano:<base_name>`
  - `ID:<base_id>`
  - `bryan` timestamp → session group.
  - `monilia` timestamp → session group.
  - UUID/singleton → `source:<stem>`.
  - Unknown pattern → singleton + warning.
- Simpan `group_id` di manifest.
- `summarize_groups(df)` menghasilkan jumlah grup, ukuran grup, komposisi kelas, dan distribusi source.

**TDD:**
- Parse tiga format timestamp.
- Gap 10 menit memisahkan sesi; gap ≤ 10 menit menyatukan.
- Base ID `nyarko`/`cocoa3`/`serrano`/`ID` benar.
- UUID menjadi singleton.
- Grup multi-kelas dapat terbentuk.

**Verification:**
```powershell
pytest tests/test_grouping_split.py -q
```

---

### Task 1.4 — Group-stratified split 70/15/15

**Files:**
- `src/cocoa_mcsdr/data/split.py`
- `tests/test_grouping_split.py` (tambahan)

**Behavior:**
- `compute_targets(class_counts, ratios)` dengan largest-remainder.
- `group_class_vectors(df)`.
- `assign_groups(groups, targets, seed=42)`:
  - Multi-start greedy deterministik (minimal 20 restart).
  - Urutkan grup berdasarkan ukuran total menurun; tie-break dengan seed.
  - Pilih split dengan defisit kelas terbesar.
  - Local swap refinement untuk mengurangi squared deviation.
  - Objective: normalized squared deviation + penalti split/kelas kosong.
- `validate_split(df, tolerance_total_pp=2.0, tolerance_class_pp=5.0)`:
  - Group disjoint.
  - Semua split/kelas ada.
  - Proporsi total dan per kelas dalam toleransi.
- `write_split_manifests(df, workspace)`:
  - `train.csv`, `val.csv`, `test.csv`
  - `split_summary.json` dengan counts, percentages, group counts, source distribution, checksum.

**TDD:**
- Tidak ada group yang muncul di dua split.
- Semua split dan kelas terisi.
- Seed sama menghasilkan split sama; seed berbeda boleh berbeda.
- Proporsi dalam toleransi pada dataset sintetis yang seimbang.
- Dataset sintetis dengan grup besar tetap tidak memecah grup.
- Checksum manifest stabil.

**Verification:**
```powershell
pytest tests/test_grouping_split.py -q
```

---

### Task 1.5 — Dataset dan transforms

**Files:**
- `src/cocoa_mcsdr/data/transforms.py`
- `src/cocoa_mcsdr/data/dataset.py`
- `tests/test_dataset_transforms.py`

**Behavior:**
- `build_train_transform(image_size=224)` sesuai spec.
- `build_eval_transform(image_size=224)` tanpa augmentasi.
- `CocoaDataset(manifest_path, raw_root, transform)`:
  - Baca CSV.
  - Return `(image_tensor, class_idx, sample_id)`.
  - EXIF transpose + RGB.
  - Error jelas jika file hilang/rusak.
- `build_dataloaders(train_csv, val_csv, batch_size, num_workers, seed)`:
  - Shuffle hanya train.
  - Generator + worker_init_fn deterministik.

**TDD:**
- Shape output `(3, 224, 224)`.
- Normalisasi ImageNet benar untuk gambar konstan.
- Train transform stokastik; eval transform deterministik.
- EXIF orientation dan RGB conversion.
- DataLoader batch shape dan label mapping.
- File hilang menghasilkan error yang menyebut sample.

**Verification:**
```powershell
pytest tests/test_dataset_transforms.py -q
```

---

### Task 1.6 — Audit/split CLI

**Files:**
- `src/cocoa_mcsdr/cli.py`
- `src/cocoa_mcsdr/__main__.py`
- `tests/test_config.py` (CLI smoke)

**Commands:**
```powershell
python -m cocoa_mcsdr audit --config configs/data.yaml
python -m cocoa_mcsdr split --config configs/data.yaml
```

**Behavior:**
- `audit` menjalankan audit + dedupe + grouping, menulis manifest audit.
- `split` membaca hasil audit, menjalankan split, menulis manifest split.
- Print ringkasan counts dan path output.
- Exit code non-zero jika validasi gagal.

**Verification:**
```powershell
python -m cocoa_mcsdr audit --config configs/data.yaml --dry-run
pytest tests/test_config.py -q
```

---

## 7. Phase 2 — Model, CBAM, MCSDR

### Task 2.1 — CBAM

**Files:**
- `src/cocoa_mcsdr/models/cbam.py`
- `tests/test_cbam.py`

**Behavior:**
- `ChannelAttention(channels, reduction=16)`:
  - AvgPool + MaxPool → shared MLP → sigmoid.
- `SpatialAttention(kernel_size=7)`:
  - Channel avg + max → concat → Conv2d(2,1,k) → sigmoid.
- `CBAM(channels, reduction=16, kernel_size=7)`:
  - Input `(B,C,H,W)`.
  - Return `(F_out, F_c, A_s)` bila `return_attention=True`, selain itu `F_out`.
  - `A_s` shape `(B,1,H,W)`.
- Gunakan `padding=kernel_size//2`.

**TDD:**
- Output shape sama dengan input.
- `A_s` di `[0,1]`.
- Channel/spatial branch menerima gradient.
- `return_attention=False` mengembalikan tensor.
- `return_attention=True` mengembalikan tiga tensor dengan shape benar.

**Verification:**
```powershell
pytest tests/test_cbam.py -q
```

---

### Task 2.2 — MobileNetV2 classifier E1/E2/E3

**Files:**
- `src/cocoa_mcsdr/models/mobilenetv2.py`
- `tests/test_models.py`

**Behavior:**
- `MobileNetV2Classifier(variant, pretrained, num_classes, dropout, cbam_reduction, cbam_kernel_size)`.
- Backbone torchvision MobileNetV2.
- `variant="baseline"`: tanpa CBAM.
- `variant="cbam"`: dengan CBAM.
- `forward(x, return_attention=False)`:
  - Baseline + `return_attention=True` → error.
  - CBAM + `return_attention=True` → `ModelOutput(logits, channel_refined, spatial_attention)`.
- `count_parameters(model)`.
- `load_pretrained_backbone` terpisah agar test bisa `pretrained=False`.

**TDD:**
- Forward E1 shape `(2,3)`.
- Forward E2/E3 shape `(2,3)`.
- E2/E3 mengembalikan attention maps dengan shape benar.
- Parameter count E2 == E3.
- E1 tanpa attention; error jika diminta.
- Gradient mengalir ke classifier dan CBAM.

**Verification:**
```powershell
pytest tests/test_models.py -q
```

---

### Task 2.3 — MCSDR loss

**Files:**
- `src/cocoa_mcsdr/losses/mcsdr.py`
- `tests/test_mcsdr.py`

**Behavior:**
- `compute_class_weights(class_counts, alpha)` → tensor mean 1.
- `jsd_divergence(p, q, eps=1e-8)` → tensor per sampel.
- `normalized_disagreement(p, q)` → `D` di `[0,1]`.
- `bounded_penalty(d, delta_min, delta_max)`.
- `MCSDRLoss(alpha, delta_min, delta_max, weighting, class_counts)`:
  - `forward(channel_refined, spatial_attention, targets)`.
  - Return `MCSDRLossOutput(loss, disagreement, penalty, sample_weights)`.
  - Cast input ke float32.
- `compute_total_loss(logits, targets, ce_weight, mcsdr_loss, mcsdr_output, lambda_)`.

**TDD:**
- Distribusi identik → `D=0`, penalty 0 jika bounds mencakup 0.
- Distribusi sangat berbeda → `D` mendekati 1.
- `D` selalu `[0,1]`.
- Penalty 0 di dalam bounds, positif di luar.
- Bobot Monilia > bobot kelas mayoritas; mean bobot = 1.
- Weighted vs uniform menghasilkan loss berbeda.
- Gradient finite dan mengalir ke kedua attention branch.
- Tidak ada NaN untuk input nol/konstan.

**Verification:**
```powershell
pytest tests/test_mcsdr.py -q
```

---

### Task 2.4 — Config eksperimen E1/E2/E3/A2/A3

**Files:**
- `configs/base.yaml`
- `configs/experiments/*.yaml`

**Isi config:**
- E1: `variant: baseline`, `ce_weighting: none`, MCSDR disabled.
- E2: `variant: cbam`, `ce_weighting: none`, MCSDR disabled.
- E3: `variant: cbam`, `ce_weighting: none`, MCSDR enabled, weighting minority, alpha 0.5, lambda 0.05, bounds 0.05/0.25.
- A2: `variant: cbam`, `ce_weighting: minority`, MCSDR disabled.
- A3: `variant: cbam`, MCSDR enabled, weighting uniform, lambda 0.05, bounds 0.05/0.25.
- Semua memakai training config yang sama.

**Verification:**
```powershell
python -m cocoa_mcsdr config-check --config configs/experiments/e1_mobilenetv2.yaml
python -m cocoa_mcsdr config-check --config configs/experiments/e3_mobilenetv2_cbam_mcsdr.yaml
pytest tests/test_config.py -q
```

---

## 8. Phase 3 — Metrics, Registry, Training Engine

### Task 3.1 — Metrics

**Files:**
- `src/cocoa_mcsdr/training/metrics.py`
- `tests/test_metrics.py`

**Behavior:**
- `compute_classification_metrics(y_true, y_pred, class_names)`:
  - accuracy
  - per-class precision/recall/F1/support
  - macro precision/recall/F1
  - confusion matrix counts
  - normalized confusion matrix
  - prediction counts per class
- Zero-division → 0, tanpa warning yang mengganggu.
- Return dict JSON-serializable dan DataFrame report.

**TDD:**
- Confusion matrix yang sudah diketahui menghasilkan nilai yang diharapkan.
- Kelas tanpa prediksi menghasilkan precision 0, bukan NaN.
- Macro F1 dihitung benar.
- Label mapping konsisten.

**Verification:**
```powershell
pytest tests/test_metrics.py -q
```

---

### Task 3.2 — Registry dan run fingerprint

**Files:**
- `src/cocoa_mcsdr/experiments/registry.py`
- `tests/test_engine_registry.py`

**Behavior:**
- `compute_code_hash(src_root)`.
- `compute_run_fingerprint(config, manifest_checksums, code_hash, seed)`.
- `RunContext`:
  - `run_id` = slug + 8-char hash.
  - `run_dir`.
  - `write_config`, `write_status`, `read_status`.
  - `mark_running`, `mark_completed`, `mark_failed`.
  - `mark_final` untuk run yang sudah selesai dan dipilih sebagai konfigurasi final; tidak mengubah fingerprint/run_id.
  - Atomic write.
- `registry.list_runs`, `registry.skip_completed`.
- Status JSON minimal:
  ```json
  {
    "run_id": "...",
    "experiment": "E1",
    "seed": 42,
    "status": "running",
    "started_at": "...",
    "finished_at": null,
    "error": null,
    "fingerprint": "...",
    "final": false,
    "test_evaluated": false
  }
  ```

**TDD:**
- Run ID stabil untuk config/manifest/code/seed yang sama.
- Perubahan config menghasilkan run ID berbeda.
- Completed run terdeteksi.
- `mark_final` hanya boleh untuk run completed dan tidak mengubah run ID.
- Atomic status write.
- Resume fingerprint mismatch ditolak.

**Verification:**
```powershell
pytest tests/test_engine_registry.py -q
```

---

### Task 3.3 — Checkpoint

**Files:**
- `src/cocoa_mcsdr/training/checkpoint.py`
- `tests/test_engine_registry.py` (tambahan)

**Behavior:**
- `save_checkpoint(path, model, optimizer, scheduler, epoch, best_metric, history, rng_state, config)`.
- `load_checkpoint(path, model, optimizer, scheduler, device)`.
- Simpan RNG state Python/NumPy/Torch CPU/CUDA.
- File ditulis atomik.
- `best.pt` dan `last.pt` memakai format yang sama.

**TDD:**
- Save/load mengembalikan epoch, best metric, dan bobot model yang sama.
- Resume optimizer state.
- Checkpoint corrupt menghasilkan error jelas.

**Verification:**
```powershell
pytest tests/test_engine_registry.py -q
```

---

### Task 3.4 — Training engine

**Files:**
- `src/cocoa_mcsdr/training/engine.py`
- `tests/test_engine_registry.py` (tambahan)
- `tests/test_pipeline_smoke.py`

**Behavior:**
- `train_one_epoch(model, loader, optimizer, scaler, loss_fn, device, config)`.
- `validate(model, loader, loss_fn, device, config)`.
- `fit(...)`:
  - Load resume checkpoint jika ada.
  - Loop epoch, train, validate, log history.
  - Simpan last/best.
  - Update scheduler.
  - Early stopping.
  - Return metrics/history.
- Model output handling:
  - E1/E2: logits tensor.
  - E3: `ModelOutput` dengan attention.
- Loss handling:
  - CE unweighted atau weighted.
  - MCSDR optional.
  - Cast MCSDR input ke float32.
- AMP:
  - CUDA: autocast + GradScaler.
  - CPU: full precision.
- NaN/Inf → raise `NonFiniteLossError`; runner menandai failed.
- History CSV per epoch.
- Test set tidak pernah disentuh.

**TDD:**
- 1 epoch pada dataset sintetis menurunkan loss atau minimal berjalan.
- Checkpoint resume melanjutkan epoch berikutnya.
- Early stopping berhenti setelah patience.
- NaN loss memicu error.
- E1/E2/E3 bisa train satu epoch.
- History CSV bertambah per epoch.

**Verification:**
```powershell
pytest tests/test_engine_registry.py -q
pytest tests/test_pipeline_smoke.py -q
```

---

## 9. Phase 4 — Runner, Evaluation, Aggregate

### Task 4.1 — Runner single run dan sweep

**Files:**
- `src/cocoa_mcsdr/experiments/runner.py`
- `tests/test_engine_registry.py` (tambahan)

**Behavior:**
- `run_single(config, seed, final=False)`:
  - Resolve workspace dan manifest.
  - Compute fingerprint dan RunContext.
  - Skip jika completed.
  - Resume jika running dan checkpoint ada.
  - Build DataLoaders, model, optimizer, scheduler, loss.
  - Panggil `fit`.
  - Jika `final=True`, panggil evaluasi test setelah training.
  - Mark completed.
- `run_sweep(sweep_config, max_runs=None)`:
  - Expand grid alpha/lambda/seed.
  - Skip completed.
  - Catat failed dan lanjut.
- `run_final_seeds(base_config, seeds)`.
- Logging per run.

**TDD:**
- Completed run di-skip.
- Run failed dicatat dan sweep lanjut.
- `max_runs` membatasi.
- Run ID berbeda untuk seed berbeda.
- `final=False` tidak membaca test.

**Verification:**
```powershell
pytest tests/test_engine_registry.py -q
```

---

### Task 4.2 — Evaluator dan test lock

**Files:**
- `src/cocoa_mcsdr/evaluation/evaluator.py`
- `tests/test_evaluation_aggregate.py`

**Behavior:**
- `evaluate_loader(model, loader, device)` → predictions, metrics.
- `final_evaluate(run_context, test_loader, device)`:
  - Hanya untuk run `final=True`; run hasil tuning yang dipilih final harus di-`mark_final` lebih dulu.
  - Refuse jika `test_evaluated=True`.
  - Load `best.pt`.
  - Simpan `metrics_test.json`, `predictions_test.csv`.
  - Set `test_evaluated=True`.
- `load_run_metrics(run_id)` untuk aggregate.
- Guard: tuning runner tidak boleh memanggil evaluator test.

**TDD:**
- Run non-final tidak boleh evaluate test.
- Evaluasi test kedua ditolak.
- Metrics dan predictions tersimpan.
- Cached metrics bisa dibaca aggregate.

**Verification:**
```powershell
pytest tests/test_evaluation_aggregate.py -q
```

---

### Task 4.3 — Efficiency benchmark

**Files:**
- `src/cocoa_mcsdr/evaluation/efficiency.py`
- `tests/test_evaluation_aggregate.py` (tambahan)

**Behavior:**
- `benchmark_model(model, device, batch_sizes=(1,32), warmup=20, iters=100)`.
- `torch.inference_mode()`.
- CUDA sync sebelum/sesudah.
- Return latency mean/std, throughput, params, checkpoint size, GPU name, peak memory.
- CPU fallback untuk test (tanpa CUDA sync).

**TDD:**
- Output keys lengkap.
- Batch size 1 dan 32.
- CPU benchmark berjalan.
- Parameter count konsisten.

**Verification:**
```powershell
pytest tests/test_evaluation_aggregate.py -q
```

---

### Task 4.4 — Aggregate dan visualisasi

**Files:**
- `src/cocoa_mcsdr/experiments/aggregate.py`
- `src/cocoa_mcsdr/evaluation/visualization.py`
- `tests/test_evaluation_aggregate.py` (tambahan)

**Behavior:**
- `aggregate_runs(run_ids)`:
  - Baca metrics val/test.
  - Mean ± std per metric.
  - Tabel per-class.
  - Tabel perbandingan E1/E2/E3 dan ablation.
- `plot_training_curves(history_csv, output_path)`.
- `plot_confusion_matrix(cm, class_names, output_path)`.
- `plot_per_class_f1(metrics, output_path)`.
- `plot_disagreement_histogram(disagreement_json, output_path)`.
- Output CSV/JSON/PNG ke `artifacts/reports/`.

**TDD:**
- Aggregate dua run sintetis menghasilkan mean/std benar.
- Plot file dibuat dan tidak kosong.
- Missing metrics menghasilkan error yang jelas.

**Verification:**
```powershell
pytest tests/test_evaluation_aggregate.py -q
```

---

## 10. Phase 5 — CLI

### Task 5.1 — CLI lengkap

**Files:**
- `src/cocoa_mcsdr/cli.py`
- `src/cocoa_mcsdr/__main__.py`
- `tests/test_config.py` (CLI smoke)

**Commands:**
```powershell
python -m cocoa_mcsdr audit --config configs/data.yaml
python -m cocoa_mcsdr split --config configs/data.yaml
python -m cocoa_mcsdr config-check --config configs/experiments/e1_mobilenetv2.yaml
python -m cocoa_mcsdr train --config configs/experiments/e1_mobilenetv2.yaml --seed 42
python -m cocoa_mcsdr sweep --config configs/sweeps/tuning_alpha_lambda.yaml --max-runs 6
python -m cocoa_mcsdr evaluate --run-id <run_id>
python -m cocoa_mcsdr aggregate --run-ids <id1> <id2> --output artifacts/reports/main
```

**Behavior:**
- Exit code 0 sukses, 1 error validasi/eksekusi.
- Print path artefak yang dihasilkan.
- `--dry-run` untuk audit/config-check tanpa menulis artefak besar.
- `train` menerima `--max-epochs`, `--limit-train`, dan `--limit-val` hanya untuk smoke test; nilai ini dicatat sebagai override sementara dan tidak dipakai untuk run final.
- `train` tidak otomatis test; `evaluate` hanya untuk run final.

**Verification:**
```powershell
python -m cocoa_mcsdr --help
python -m cocoa_mcsdr config-check --config configs/experiments/e1_mobilenetv2.yaml
pytest -q
```

---

## 11. Phase 6 — Notebook Kaggle

### Task 6.1 — Bootstrap notebook

**Files:**
- `notebooks/_bootstrap.py`

**Behavior:**
- Cari `src/cocoa_mcsdr` di:
  - current working directory,
  - parent directories,
  - `/kaggle/input/*/src/cocoa_mcsdr`,
  - `/kaggle/input/*/cocoa_mcsdr`.
- Tambahkan root `src` ke `sys.path`.
- Set env default jika belum ada:
  - `COCOA_WORKSPACE=/kaggle/working/cocoa-artifacts` di Kaggle.
  - `COCOA_DATA_ROOT` ke folder `cocoa_dataset` yang ditemukan.
- Print lokasi yang ditemukan.

**Verification:**
- Di lokal, `python notebooks/_bootstrap.py` tidak error.
- Di Kaggle, cell bootstrap berhasil import `cocoa_mcsdr`.

---

### Task 6.2 — Notebook 01: dataset exploration

**Cells:**
1. Markdown tujuan.
2. Bootstrap + import.
3. Load config data.
4. Jalankan audit (atau load hasil audit jika sudah ada).
5. Tampilkan ringkasan kelas/source/readable.
6. Tampilkan tabel sensitivitas pHash threshold.
7. Tampilkan sample grid.
8. Tulis output ke `artifacts/reports/01_exploration/`.

**Acceptance:**
- Notebook berjalan dari atas ke bawah tanpa error.
- Menghasilkan `audit_summary.json` dan plot.
- Tidak menulis split/test.

---

### Task 6.3 — Notebook 02: preprocessing dan split

**Cells:**
1. Bootstrap + import.
2. Load config.
3. Jalankan dedupe + grouping + split (idempotent).
4. Tampilkan counts, percentages, group counts, source distribution.
5. Assert group disjoint dan tolerance.
6. Tampilkan contoh exclusion dan group multi-kelas.
7. Tulis manifest + `split_summary.json`.

**Acceptance:**
- Notebook berjalan dari atas ke bawah.
- Assertions lulus.
- `test.csv` dibuat tetapi belum dievaluasi.

---

### Task 6.4 — Notebook 03: model development dan smoke test

**Cells:**
1. Bootstrap + import.
2. `setup_session`.
3. Unit checks: CBAM shapes, MCSDR finite, metrics known values.
4. Build E1/E2/E3 dengan pretrained weights.
5. Forward/backward satu batch.
6. Mini training 1 epoch pada subset train/val.
7. Save/load checkpoint.
8. Tampilkan parameter count dan attention shapes.
9. Tidak membaca atau mengevaluasi test manifest.

**Acceptance:**
- Semua smoke checks lulus di Kaggle T4.
- Tidak ada akses test.
- Checkpoint bisa di-load ulang.

---

### Task 6.5 — Notebook 04: main experiments

**Cells:**
1. Bootstrap + setup.
2. Load E3 base config.
3. Jalankan tuning alpha/lambda dengan `max_runs` (resume).
4. Tampilkan tabel tuning.
5. Train E2 seed 42, hitung distribusi D validation.
6. Buat kandidat bounds, jalankan tuning bounds.
7. Pilih config final berdasarkan val macro F1 → Monilia F1 → val loss.
8. Materialize config final ke `artifacts/configs/e3_selected.json`; `mark_final` run E3 terpilih jika sudah ada.
9. Jalankan E1/E2/E3 final dengan 3 seed; final test evaluation.
10. Benchmark efisiensi.
11. Aggregate dan plot.
12. Simpan laporan.

**Acceptance:**
- Run completed di-skip saat cell dijalankan ulang.
- Test hanya dievaluasi untuk run final.
- Tabel mean ± std dan plot dihasilkan.

---

### Task 6.6 — Notebook 05: ablation

**Cells:**
1. Bootstrap + setup.
2. Load config A2/A3.
3. Reuse E2/E3 final runs sebagai A1/A4.
4. Jalankan A2/A3 dengan 3 seed.
5. Aggregate A1-A4.
6. Plot perbandingan.
7. Simpan laporan ablation.

**Acceptance:**
- A2/A3 selesai atau resume.
- A1/A4 menunjuk ke run E2/E3 yang sama.
- Tabel ablation dihasilkan.

---

### Task 6.7 — README dan instruksi Kaggle

**Files:**
- `README.md`

**Isi:**
- Ringkasan proyek dan struktur.
- Setup lokal.
- Cara menjalankan test.
- Cara audit/split lokal.
- Cara menyiapkan Kaggle Dataset:
  - Dataset raw `cocoa_dataset`.
  - Dataset kode berisi `src/` + `configs/` + `notebooks/`.
- Urutan notebook 01 → 05.
- Cara menyimpan dan membawa artefak antar-sesi.
- Catatan test lock dan resume.
- Perkiraan jumlah run dan waktu.
- Troubleshooting umum (path, GPU, internet, OOM).

**Verification:**
- Perintah di README dijalankan ulang di lingkungan bersih lokal.
- Tidak ada placeholder.

---

## 12. Phase 7 — Validasi Lokal pada Data Nyata

### Task 7.1 — Jalankan audit dan split nyata

**Commands:**
```powershell
python -m cocoa_mcsdr audit --config configs/data.yaml
python -m cocoa_mcsdr split --config configs/data.yaml
```

**Yang harus diperiksa:**
- Jumlah file per kelas sebelum/sesudah dedupe.
- Jumlah exclusion per alasan.
- Jumlah pHash conflict; apakah threshold 4 terlalu agresif.
- Jumlah grup dan ukuran grup terbesar.
- Distribusi split dan toleransi.
- Tidak ada group overlap.

**Jika threshold pHash menghapus terlalu banyak:**
- Jangan ubah kode diam-diam.
- Laporkan temuan dan bandingkan threshold 0/2/4/6/8.
- Jika perlu, ubah `phash_threshold` di config dan catat alasannya di laporan.

**Jika split gagal memenuhi toleransi:**
- Jangan melonggarkan toleransi secara diam-diam.
- Periksa distribusi ukuran grup dan grup multi-kelas.
- Coba tingkatkan jumlah restart/local-search pada splitter, bukan mengubah target 70/15/15.
- Jika tetap gagal, laporkan ke user dengan data deviasi per kelas sebelum melanjutkan.

**Output:**
- `artifacts/manifests/audit_samples.csv`
- `artifacts/manifests/excluded.csv`
- `artifacts/manifests/train.csv`
- `artifacts/manifests/val.csv`
- `artifacts/manifests/test.csv`
- `artifacts/manifests/split_summary.json`

---

### Task 7.2 — Jalankan smoke test lokal CPU

**Commands:**
```powershell
pytest -q
python -m cocoa_mcsdr train --config configs/experiments/e1_mobilenetv2.yaml --seed 42 --max-epochs 1 --limit-train 64 --limit-val 32
```

**Catatan:**
- Override `--max-epochs` dan `--limit-*` hanya untuk smoke test; bukan hasil penelitian.
- Pastikan checkpoint dan metrics tersimpan di workspace test, bukan mengotori hasil final.

---

## 13. Phase 8 — Eksekusi Kaggle dan Pelaporan

### Task 8.1 — Kaggle smoke test

**Manual steps:**
1. Upload dataset raw sebagai Kaggle Dataset.
2. Upload folder kode (`src/`, `configs/`, `notebooks/`) sebagai Kaggle Dataset.
3. Buka notebook 03.
4. Jalankan dari atas ke bawah.
5. Pastikan GPU T4, pretrained weights terunduh, E1/E2/E3 forward/backward, mini-epoch, checkpoint reload lulus.

**Gate:** Jangan lanjut ke eksperimen penuh jika smoke test gagal.

---

### Task 8.2 — Tuning

**Notebook:** `04_main_experiments.ipynb`

**Urutan:**
1. Tuning alpha/lambda, seed 42, 12 run.
2. Train E2 seed 42.
3. Hitung distribusi D validation.
4. Tuning bounds, maksimal 2 run baru.
5. Pilih config final.
6. Simpan `e3_selected.json`.

**Gate:** Semua tuning selesai dan config final terpilih sebelum main experiment.

---

### Task 8.3 — Main experiment

**Notebook:** `04_main_experiments.ipynb`

- E1/E2/E3, seeds 42/123/2024.
- Test evaluation hanya untuk run final.
- Aggregate mean ± std.
- Benchmark efisiensi.
- Simpan laporan.

---

### Task 8.4 — Ablation

**Notebook:** `05_ablation_study.ipynb`

- A1/A4 reuse E2/E3.
- A2/A3, seeds 42/123/2024.
- Aggregate dan plot.
- Simpan laporan.

---

### Task 8.5 — Verifikasi akhir

- Semua acceptance criteria di spec terpenuhi.
- Semua run punya `config.json`, `status.json`, `history.csv`, `best.pt`, metrics.
- Semua tabel/plot dihasilkan dari artefak.
- Laporan menyebutkan keterbatasan heuristic grouping, ketidakseimbangan kelas, dan hasil negatif jika ada.
- Tidak ada angka test yang dipakai untuk memilih model.

---

## 14. Test Matrix Ringkas

| Area | Test file | Wajib |
|---|---|---|
| Config/path/seed | `test_config.py`, `test_seed.py` | Ya |
| Audit/SHA/pHash | `test_audit_dedupe.py` | Ya |
| Grouping/split | `test_grouping_split.py` | Ya |
| Dataset/transforms | `test_dataset_transforms.py` | Ya |
| CBAM | `test_cbam.py` | Ya |
| MCSDR | `test_mcsdr.py` | Ya |
| Model E1/E2/E3 | `test_models.py` | Ya |
| Metrics | `test_metrics.py` | Ya |
| Registry/engine/checkpoint | `test_engine_registry.py` | Ya |
| Evaluation/aggregate | `test_evaluation_aggregate.py` | Ya |
| End-to-end smoke | `test_pipeline_smoke.py` | Ya |

Semua test lokal harus lulus sebelum smoke test Kaggle.

---

## 15. Commit Plan

| Commit | Isi |
|---|---|
| `chore: scaffold cocoa mcsdr package` | pyproject, package skeleton, config loader, seed/workspace |
| `feat: add dataset audit dedupe grouping split` | data pipeline + tests |
| `feat: add mobilenetv2 cbam and mcsdr` | model/loss + tests |
| `feat: add training engine and resumable registry` | metrics, checkpoint, registry, engine + tests |
| `feat: add evaluation and experiment runner` | evaluator, efficiency, aggregate, CLI + tests |
| `docs: add notebooks and kaggle workflow` | notebooks, bootstrap, README |
| `data: record audit and split summary` | ringkasan/checksum ke `docs/`, bukan dataset atau folder `artifacts/` |
| `docs: add experiment results` | laporan setelah run Kaggle selesai |

Catatan: manifest CSV/JSON di `artifacts/` tidak di-commit secara default. Jika ingin menyimpan manifest sebagai artefak riset, salin ringkasan/checksum ke `docs/` atau lampiran, bukan folder `artifacts/`.

---

## 16. Definition of Done

### Kode
- [ ] Semua test lokal lulus.
- [ ] Smoke test Kaggle lulus.
- [ ] Config E1/E2/E3/A2/A3 valid.
- [ ] Registry dapat skip completed dan resume interrupted.
- [ ] Test lock bekerja.
- [ ] Notebook 01-05 berjalan dari atas ke bawah.

### Data
- [ ] Audit dan dedupe selesai.
- [ ] Grouping dan split selesai.
- [ ] Tidak ada group overlap.
- [ ] Proporsi split dalam toleransi.
- [ ] Manifest memiliki checksum.

### Eksperimen
- [ ] Tuning alpha/lambda selesai.
- [ ] Tuning bounds selesai.
- [ ] Config final terpilih dari validation.
- [ ] E1/E2/E3 3 seed selesai.
- [ ] A2/A3 3 seed selesai.
- [ ] A1/A4 terhubung ke E2/E3.
- [ ] Test dievaluasi satu kali per run final.

### Laporan
- [ ] Tabel mean ± std.
- [ ] Tabel ablation.
- [ ] Confusion matrix dan F1 per kelas.
- [ ] Distribusi disagreement.
- [ ] Benchmark efisiensi.
- [ ] Keterbatasan dan hasil negatif dilaporkan.
