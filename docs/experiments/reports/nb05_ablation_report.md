# Laporan Studi Ablasi A1-A4

Dibuat: 2026-12-19T12:59:00.410247+00:00

## Pemetaan run

| code | configuration | source_experiment | reused_from_main | n_seeds |
| --- | --- | --- | --- | --- |
| A1 | CBAM + CE | E2 | True | 3 |
| A2 | CBAM + weighted CE | A2 | False | 3 |
| A3 | CBAM + disagreement (uniform weights) | A3 | False | 3 |
| A4 | CBAM + MCSDR (minority weights) | E3 | True | 3 |

A1 memakai run final E2 dan A4 memakai run final E3 yang sama (tanpa training duplikat).
A2 memakai alpha=0.5 dengan `ce_weighting=minority` dan MCSDR nonaktif. A3 memakai lambda=0.01, delta_min=0.050000, delta_max=0.250000 dengan `mcsdr.weighting=uniform` dan CE biasa. A4 memakai konfigurasi E3 terpilih (MCSDR minority weights).

## Hasil test (mean +/- std, 3 seed, ddof=0)

| code | configuration | source_experiment | n_seeds | accuracy | macro_f1 | monilia_f1 | monilia_precision | monilia_recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | CBAM + CE | E2 | 3 | 0.8712 | 0.8164 +/- 0.0312 | 0.6180 +/- 0.0776 | 0.9024 | 0.4766 |
| A2 | CBAM + weighted CE | A2 | 3 | 0.8736 | 0.8196 +/- 0.0212 | 0.6214 +/- 0.0471 | 0.9095 | 0.4735 |
| A3 | CBAM + disagreement (uniform weights) | A3 | 3 | 0.8761 | 0.8290 +/- 0.0207 | 0.6535 +/- 0.0478 | 0.9093 | 0.5109 |
| A4 | CBAM + MCSDR (minority weights) | E3 | 3 | 0.8718 | 0.8218 +/- 0.0089 | 0.6367 +/- 0.0221 | 0.9030 | 0.4922 |

## Hasil validation (mean +/- std, 3 seed, ddof=0)

| code | configuration | source_experiment | n_seeds | accuracy | macro_f1 | monilia_f1 | monilia_precision | monilia_recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | CBAM + CE | E2 | 3 | 0.9015 | 0.8856 +/- 0.0171 | 0.8042 +/- 0.0392 | 0.8352 | 0.7804 |
| A2 | CBAM + weighted CE | A2 | 3 | 0.9027 | 0.8843 +/- 0.0203 | 0.7927 +/- 0.0435 | 0.8507 | 0.7434 |
| A3 | CBAM + disagreement (uniform weights) | A3 | 3 | 0.8950 | 0.8764 +/- 0.0129 | 0.7811 +/- 0.0313 | 0.8130 | 0.7566 |
| A4 | CBAM + MCSDR (minority weights) | E3 | 3 | 0.9015 | 0.8848 +/- 0.0174 | 0.7996 +/- 0.0420 | 0.8303 | 0.7751 |

## Keterbatasan

- Perbandingan ablasi memakai satu dataset dan satu split grup; generalisasi ke dataset lain belum diuji.
- A2 dan A3 memakai hyperparameter yang diturunkan dari konfigurasi E3 terpilih pada validation; bukan tuning terpisah untuk setiap komponen.
- Perbedaan antar-seed dilaporkan sebagai std (ddof=0); bila hasil A2/A3/A4 tidak lebih baik dari A1, hal itu dilaporkan apa adanya tanpa klaim signifikansi.
- Grouping memakai heuristik nama file/sesi tanpa metadata objek eksternal.

## Daftar file

- Tabel: `ablation_test.csv`, `ablation_val.csv`, `ablation_runs.csv`, `per_run.csv`, `summary.csv`, `per_class.csv`, `aggregate.json`, `ablation_summary.json`, `ablation_new_runs.csv`
- Plot: `ablation_macro_f1_*`, `ablation_monilia_f1_*`, `ablation_per_class_f1_*`, `disagreement_hist_*`