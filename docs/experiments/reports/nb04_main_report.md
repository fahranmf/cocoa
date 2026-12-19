# Laporan Eksperimen Utama (E1-E3)

Dibuat: 2026-12-19T10:56:23.699894+00:00

## Konfigurasi E3 terpilih (hanya dari validation)

- Run terpilih: `e3-s42-a7d3df6a`
- Config materialisasi: `/kaggle/working/cocoa-artifacts/configs/e3_selected.json`
- alpha=0.5, lambda=0.01, delta_min=0.050000, delta_max=0.250000 (bounds_source: default)
- Val macro F1=0.9010, Val Monilia F1=0.8417, Val loss=0.3168
- Total kandidat tuning selesai: 14 run (Tahap A: 12 run; Tahap B: kandidat bounds unik). Tabel lengkap: `tuning_results.csv`.

### 10 run tuning teratas

| rank | run_id | alpha | lambda | delta_min | delta_max | bounds_source | val_macro_f1 | val_monilia_f1 | val_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | e3-s42-a7d3df6a | 0.5000 | 0.0100 | 0.0500 | 0.2500 | default | 0.9010 | 0.8417 | 0.3168 |
| 2 | e3-s42-c47df12d | 0.7500 | 0.0500 | 0.0500 | 0.2500 | default | 0.9000 | 0.8352 | 0.3323 |
| 3 | e3-s42-f4bacf79 | 0.7500 | 0.1000 | 0.0500 | 0.2500 | default | 0.8955 | 0.8333 | 0.3137 |
| 4 | e3-s42-ce2edca9 | 0.2500 | 0.5000 | 0.0500 | 0.2500 | default | 0.8948 | 0.8300 | 0.3472 |
| 5 | e3-s42-1774f4d7 | 0.2500 | 0.0500 | 0.0500 | 0.2500 | default | 0.8933 | 0.8264 | 0.3291 |
| 6 | e3-s42-8d64d076 | 0.5000 | 0.5000 | 0.0500 | 0.2500 | default | 0.8923 | 0.8327 | 0.3093 |
| 7 | e3-s42-cb0427f1 | 0.2500 | 0.1000 | 0.0500 | 0.2500 | default | 0.8909 | 0.8226 | 0.3405 |
| 8 | e3-s42-e792208f | 0.7500 | 0.0100 | 0.0500 | 0.2500 | default | 0.8903 | 0.8221 | 0.3201 |
| 9 | e3-s42-f47a9da0 | 0.5000 | 0.1000 | 0.0500 | 0.2500 | default | 0.8895 | 0.8069 | 0.3384 |
| 10 | e3-s42-2b7a6e95 | 0.5000 | 0.0100 | 0.0056 | 0.0110 | q0.25-q0.75 | 0.8892 | 0.8053 | 0.4060 |

## Distribusi disagreement D referensi E2 (seed 42)

| stat | val | train |
| --- | --- | --- |
| count | 565.0000 | 2539.0000 |
| delta_max | 0.2500 | 0.2500 |
| delta_min | 0.0500 | 0.0500 |
| mean | 0.0093 | 0.0119 |
| median | 0.0076 | 0.0099 |
| outside_bounds_frac | 0.9982 | 0.9949 |
| q10 | 0.0043 | 0.0055 |
| q25 | 0.0056 | 0.0072 |
| q75 | 0.0110 | 0.0139 |
| q90 | 0.0156 | 0.0195 |

## Hasil final 3 seed (mean +/- std, ddof=0)

| metric | test_E1 | test_E2 | test_E3 | val_E1 | val_E2 | val_E3 |
| --- | --- | --- | --- | --- | --- | --- |
| accuracy | 0.8547 +/- 0.0195 (n=3) | 0.8712 +/- 0.0156 (n=3) | 0.8718 +/- 0.0052 (n=3) | 0.8850 +/- 0.0101 (n=3) | 0.9015 +/- 0.0123 (n=3) | 0.9015 +/- 0.0118 (n=3) |
| macro_f1 | 0.7742 +/- 0.0449 (n=3) | 0.8164 +/- 0.0312 (n=3) | 0.8218 +/- 0.0089 (n=3) | 0.8601 +/- 0.0162 (n=3) | 0.8856 +/- 0.0171 (n=3) | 0.8848 +/- 0.0174 (n=3) |
| macro_precision | 0.8927 +/- 0.0090 (n=3) | 0.8833 +/- 0.0096 (n=3) | 0.8837 +/- 0.0021 (n=3) | 0.8863 +/- 0.0068 (n=3) | 0.8913 +/- 0.0166 (n=3) | 0.8898 +/- 0.0114 (n=3) |
| macro_recall | 0.7687 +/- 0.0358 (n=3) | 0.8033 +/- 0.0282 (n=3) | 0.8066 +/- 0.0085 (n=3) | 0.8507 +/- 0.0177 (n=3) | 0.8830 +/- 0.0184 (n=3) | 0.8823 +/- 0.0211 (n=3) |
| monilia_f1 | 0.5024 +/- 0.1173 (n=3) | 0.6180 +/- 0.0776 (n=3) | 0.6367 +/- 0.0221 (n=3) | 0.7429 +/- 0.0410 (n=3) | 0.8042 +/- 0.0392 (n=3) | 0.7996 +/- 0.0420 (n=3) |
| monilia_precision | 0.9584 +/- 0.0346 (n=3) | 0.9024 +/- 0.0244 (n=3) | 0.9030 +/- 0.0037 (n=3) | 0.8764 +/- 0.0211 (n=3) | 0.8352 +/- 0.0518 (n=3) | 0.8303 +/- 0.0114 (n=3) |
| monilia_predicted | 39.6667 +/- 14.2673 (n=3) | 56.6667 +/- 11.4698 (n=3) | 58.3333 +/- 3.2998 (n=3) | 93.3333 +/- 10.6562 (n=3) | 118.3333 +/- 14.1970 (n=3) | 117.6667 +/- 12.2565 (n=3) |
| monilia_recall | 0.3520 +/- 0.1158 (n=3) | 0.4766 +/- 0.0900 (n=3) | 0.4922 +/- 0.0268 (n=3) | 0.6481 +/- 0.0652 (n=3) | 0.7804 +/- 0.0665 (n=3) | 0.7751 +/- 0.0781 (n=3) |

Tabel lengkap: `per_run.csv`, `summary.csv`, `per_class.csv`, `aggregate.json`.

## Efisiensi per eksperimen

| experiment | n_runs | params | checkpoint_size_mb | latency_ms_batch1_mean | latency_ms_batch1_std | latency_ms_batch32_mean | latency_ms_batch32_std | throughput_batch32_mean | peak_memory_mb_max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | 3 | 2227715 | 25.8887 | 6.3373 | 0.2012 | 1.2322 | 0.1059 | 816.5779 | 364.8311 |
| E2 | 3 | 2433974 | 28.2565 | 6.9524 | 0.0730 | 1.1383 | 0.0093 | 877.7235 | 365.6187 |
| E3 | 3 | 2433974 | 28.2563 | 6.6536 | 0.0074 | 1.1127 | 0.0050 | 897.8685 | 365.6187 |

Perangkat benchmark:

| device | gpu_name |
| --- | --- |
| cuda | Tesla T4 |

Tabel lengkap: `efficiency_summary.csv` (batch 1 dan 32, warmup 20, iterasi 100).

## Keterbatasan

- Grouping memakai heuristik nama file/sesi tanpa metadata objek eksternal; grup yang tidak tertangkap dapat menimbulkan kebocoran halus.
- Deduplikasi memakai SHA-256 dan pHash dengan threshold terkonfigurasi; lihat laporan 01 untuk sensitivitas threshold.
- Hyperparameter E3 dipilih dari validation set (risiko overfit validation); test dievaluasi tepat satu kali per run final dan tidak dipakai untuk keputusan apa pun.
- Hasil dilaporkan apa adanya termasuk bila MCSDR tidak meningkatkan performa dibanding E2; rentang antar-seed ditampilkan sebagai std (ddof=0).
- Benchmark efisiensi bergantung pada perangkat keras dan kondisi runtime; angka di atas hanya berlaku untuk environment yang tercatat di `efficiency.json`.

## Daftar file laporan

- Plot: `training_curves_*`, `confusion_matrix_*`, `per_class_f1_*`, `comparison_*`, `disagreement_hist_*`
- Tabel: `tuning_results.csv`, `final_runs.csv`, `per_run.csv`, `summary.csv`, `per_class.csv`, `efficiency_summary.csv`, `efficiency_by_experiment.csv`