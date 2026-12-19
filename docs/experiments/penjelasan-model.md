# Penjelasan Sederhana: MobileNetV2, MobileNetV2 + CBAM, dan MobileNetV2 + CBAM + MCSDR

Dokumen ini menjelaskan tiga model yang dibandingkan dalam penelitian dengan
bahasa sehari-hari. Versi lengkap angka dan metodenya ada di
`docs/experiments/results.md`.

## 1. Tujuan penelitian singkat

Model diminta melihat foto buah kakao lalu menggolongkannya ke salah satu dari
tiga kondisi:

- `healthy` — buah sehat
- `black_pod_rot` — busuk buah hitam
- `monilia` — penyakit Monilia

Masalah utamanya: jumlah gambar Monilia paling sedikit dibanding dua kelas
lain, padahal justru kelas ini penting untuk dikenali. Dataset final yang
dipakai berisi 3.650 gambar bersih, dibagi menjadi train 2.539, validation 565,
dan test 546.

Penelitian ini membandingkan tiga pendekatan:

1. **E1 — MobileNetV2 saja** (baseline).
2. **E2 — MobileNetV2 + CBAM** (ditambah mekanisme perhatian).
3. **E3 — MobileNetV2 + CBAM + MCSDR** (model usulan, berisi kebaruan/novelty
   penelitian).

## 2. Analogi gampangnya

Bayangkan model sebagai seorang pemeriksa foto buah kakao.

### a. MobileNetV2 — pemeriksa dasar yang ringan

MobileNetV2 adalah “mata dan otak” dasar. Ia melihat bentuk buah, warna,
bercak, dan pola lain dari foto, lalu menyimpulkan kondisi buah. Arsitektur ini
dipilih karena ringan dan cepat, cocok untuk perangkat dengan sumber daya
terbatas.

### b. CBAM — kacamata fokus dua lapis

CBAM adalah tambahan yang membuat model lebih jeli. Ia bekerja seperti kacamata
pintar dengan dua lapis:

- **Channel attention:** memilih jenis informasi yang penting. Misalnya, model
  lebih memperhatikan warna gelap atau bercak putih daripada latar belakang
  daun.
- **Spatial attention:** memilih area penting di foto. Misalnya, fokus ke bagian
  buah yang menunjukkan gejala penyakit, bukan ke sudut gambar.

Dengan CBAM, model tidak sekadar melihat seluruh foto secara rata; ia belajar
“melihat ke bagian yang paling relevan”.

### c. MCSDR — pengatur keseimbangan fokus saat training

MCSDR (*Minority-Aware Channel-Spatial Disagreement Regularization*) adalah
komponen tambahan saat model dilatih. Cara sederhananya:

- Model punya dua “cara fokus” dari CBAM: fokus berbasis channel dan fokus
  berbasis spatial.
- MCSDR mengukur seberapa berbeda kedua cara fokus itu (`D`).
- Kalau perbedaannya dianggap terlalu kecil atau terlalu besar dari rentang
  yang diinginkan, model diberi sinyal agar menyesuaikan.
- Bagian *minority-aware* memberi bobot lebih besar pada kelas yang jumlahnya
  sedikit, dalam hal ini Monilia.

Intinya, MCSDR mencoba membuat cara fokus model tetap seimbang sambil lebih
peduli pada kelas minoritas.

**Penting:** MCSDR hanya bekerja saat training. Saat model dipakai menebak
(model inference), arsitektur E2 dan E3 sama-sama MobileNetV2 + CBAM, jadi
biaya komputasi inferensinya sama.

## 3. Perbedaan tiga model

| Kode | Nama | Komponen | Peran dalam penelitian |
|---|---|---|---|
| E1 | MobileNetV2 | MobileNetV2 + CE biasa | Baseline, pembanding paling dasar |
| E2 | MobileNetV2 + CBAM | MobileNetV2 + CBAM + CE biasa | Menguji manfaat mekanisme perhatian |
| E3 | MobileNetV2 + CBAM + MCSDR | MobileNetV2 + CBAM + CE + MCSDR | Model usulan; menguji novelty MCSDR |

Semua model memakai data split yang sama, pretrained ImageNet, dan tiga seed
(42, 123, 2024).

## 4. Hasil eksperimen (test, rata-rata 3 seed)

Tabel berikut memakai skala 0–1; semakin tinggi semakin baik.

| Metrik | E1 MobileNetV2 | E2 + CBAM | E3 + CBAM + MCSDR |
|---|---:|---:|---:|
| Accuracy | 0,8547 ± 0,0195 | 0,8712 ± 0,0156 | 0,8718 ± 0,0052 |
| Macro F1 | 0,7742 ± 0,0449 | 0,8164 ± 0,0312 | 0,8218 ± 0,0089 |
| Monilia F1 | 0,5024 ± 0,1173 | 0,6180 ± 0,0776 | 0,6367 ± 0,0221 |
| Monilia precision | 0,9584 ± 0,0346 | 0,9024 ± 0,0244 | 0,9030 ± 0,0037 |
| Monilia recall | 0,3520 ± 0,1158 | 0,4766 ± 0,0900 | 0,4922 ± 0,0268 |

Ringkasan validation (3 seed):

| Metrik | E1 | E2 | E3 |
|---|---:|---:|---:|
| Macro F1 | 0,8601 ± 0,0162 | 0,8856 ± 0,0171 | 0,8848 ± 0,0174 |
| Monilia F1 | 0,7429 ± 0,0410 | 0,8042 ± 0,0392 | 0,7996 ± 0,0420 |

## 5. Cara membaca hasilnya

### a. E1 → E2: CBAM jelas membantu

Dari MobileNetV2 biasa ke MobileNetV2 + CBAM:

- Macro F1 test naik **+4,22 poin persen** (0,7742 → 0,8164).
- Monilia F1 naik **+11,56 poin persen** (0,5024 → 0,6180).
- Accuracy naik **+1,65 poin persen**.
- Di validation juga konsisten naik: Macro F1 +2,55 poin persen dan Monilia
  F1 +6,13 poin persen.

Artinya, “kacamata fokus” CBAM benar-benar membantu model melihat bagian
penting dari buah, terutama untuk kelas Monilia. Biayanya juga relatif kecil:
parameter bertambah sekitar 9,3% dan latency inferensi hanya naik sedikit.

### b. E2 → E3: MCSDR belum terbukti menambah keunggulan besar

Dari +CBAM ke +CBAM +MCSDR:

- Di test ada kenaikan tipis: Macro F1 **+0,54 poin persen**, Monilia F1
  **+1,87 poin persen**, Monilia recall **+1,56 poin persen**.
- Tapi di validation justru sedikit turun: Macro F1 −0,08 poin persen dan
  Monilia F1 −0,46 poin persen.
- Selisih antar-seed saling tumpang-tindih. E3 memang lebih stabil (std lebih
  kecil), tetapi dengan 3 seed dan tanpa uji signifikansi, belum cukup untuk
  mengklaim E3 lebih unggul dari E2.

Jadi kesimpulan jujurnya: **CBAM terbukti berguna, sedangkan MCSDR belum
terbukti signifikan pada eksperimen ini.**

### c. Kenapa Monilia masih sulit?

Perhatikan Monilia precision ~0,90 tetapi recall hanya ~0,49 di test. Artinya:

- Kalau model menebak “Monilia”, tebakannya sering benar (precision tinggi).
- Tetapi dari semua gambar Monilia yang asli, model hanya menemukan sekitar
  separuhnya (recall rendah).

Di test ada 107 gambar Monilia; model rata-rata hanya memprediksi sekitar 58
gambar Monilia dan melewatkan sekitar 54 gambar. Di validation model jauh lebih
baik (recall ~0,78 dari 126 Monilia), sehingga ada gap cukup besar validation →
test. Ini menunjukkan test set lebih sulit atau ada perbedaan distribusi
gambar/source antar-split.

### d. Kenapa efek MCSDR belum kelihatan besar?

Ada temuan teknis yang penting. Nilai disagreement `D` aktual pada data hanya
sekitar 0,009, sedangkan bounds default MCSDR yang terpilih adalah
`[0,05; 0,25]`. Akibatnya lebih dari 99% sampel berada di bawah batas bawah:
penalti MCSDR hampir selalu mendorong `D` naik sedikit, bukan benar-benar
menjaga `D` di dalam rentang. Dengan `lambda=0,01`, dorongan itu lemah.

Selain itu, konfigurasi E3 dipilih dari 14 kandidat tuning pada validation yang
sama, sehingga angka validation terbaiknya (0,9010 pada seed 42) cenderung
optimistis; rata-rata 3 seed-nya 0,8848. Inilah kenapa hasil E3 terlihat sangat
mirip dengan E2.

## 6. Jadi di mana novelty penelitiannya?

Novelty penelitian ini bukan klaim bahwa MCSDR pasti menang, melainkan:

1. Menggabungkan **disagreement regularization antara channel-refined
   representation dan spatial attention** dengan **pembobotan kelas
   minoritas** dalam satu loss tambahan (MCSDR), tanpa menggantikan cross
   entropy.
2. Mengimplementasikan dan menguji komponen tersebut secara sistematis lewat
   E3 dan studi ablasi A1–A4, dengan split grup anti-leakage dan evaluasi test
   yang terkunci.
3. Menemukan secara jujur bahwa dengan bounds default, skala `D` aktual tidak
   cocok sehingga efek MCSDR kecil — temuan ini menjadi bahan perbaikan untuk
   penelitian lanjutan (misalnya kalibrasi bounds dari distribusi `D`).

## 7. Kesimpulan singkat

- **MobileNetV2 saja (E1):** baseline cukup baik, tapi masih lemah mengenali
  Monilia.
- **MobileNetV2 + CBAM (E2):** peningkatan paling jelas dan konsisten di
  validation maupun test, dengan tambahan biaya komputasi yang wajar.
- **MobileNetV2 + CBAM + MCSDR (E3):** novelty penelitian; di test sedikit lebih
  tinggi dan lebih stabil antar-seed, tetapi belum terbukti signifikan lebih
  baik dari E2.

Kalau berbicara model yang paling siap dipakai dari hasil saat ini, **E2
(MobileNetV2 + CBAM)** adalah pilihan yang paling sederhana dan performanya
setara dengan E3. E3 tetap penting sebagai kontribusi penelitian dan dasar
pengembangan MCSDR berikutnya.

## 8. Istilah singkat

- **Accuracy:** persentase prediksi yang benar secara keseluruhan.
- **Macro F1:** rata-rata skor F1 dari tiga kelas dengan bobot sama, sehingga
  kelas minoritas seperti Monilia ikut dihitung adil.
- **Monilia F1:** skor F1 khusus untuk kelas Monilia.
- **Precision:** dari semua yang ditebak Monilia, berapa persen yang benar.
- **Recall:** dari semua Monilia yang asli, berapa persen yang berhasil
  ditemukan.
- **Std (ddof=0):** ukuran seberapa berbeda hasil antar-seed; semakin kecil
  semakin stabil.

Referensi lengkap: `docs/experiments/results.md`,
`docs/data/audit-split-summary.md`, dan
`docs/experiments/reports/nb04_main_report.md` /
`nb05_ablation_report.md`.
