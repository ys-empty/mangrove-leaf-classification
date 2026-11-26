# Klasifikasi Jenis Daun Mangrove

## 1. Deskripsi Proyek

Proyek ini dibuat untuk mengembangkan sistem yang dapat mengenali jenis daun mangrove berdasarkan gambar.

Sistem menggunakan metode pengolahan citra digital untuk mengambil ciri-ciri daun, kemudian menggunakan algoritma Machine Learning untuk menentukan jenis daun mangrove.

Terdapat dua algoritma yang digunakan, yaitu:
- K-Nearest Neighbor (KNN)
- Decision Tree

Kedua algoritma tersebut dibandingkan untuk mengetahui metode yang memberikan hasil klasifikasi lebih baik.

## 2. Jenis Daun yang Digunakan

Dataset terdiri dari lima jenis daun mangrove:

1. Bruguiera gymnorrhiza
2. Lumnitzera littorea
3. Rhizophora apiculata
4. Sonneratia alba
5. Xylocarpus granatum

Dataset diperoleh dari Roboflow dengan judul *Mangrove Species Images Dataset From Dompak Island by UMRAH Students*.

Total gambar yang digunakan sebanyak 788 gambar.

## 3. Pembagian Dataset

Dataset dibagi menjadi tiga bagian:

| Pembagian | Jumlah Gambar |
|---|---:|
| Training | 551 |
| Validasi | 158 |
| Testing | 79 |
| **Total** | **788** |

Pembagian dataset mengikuti pembagian yang tersedia dari Roboflow.

## 4. Proses Pengolahan Data

Pengolahan gambar dilakukan melalui beberapa tahapan:

### A. Preprocessing dan Segmentasi

Gambar diperiksa dan dipilih daun utamanya menggunakan kotak pembatas (*bounding box*).

Selanjutnya, metode GrabCut digunakan untuk memisahkan daun dari latar belakang gambar.

### B. Ekstraksi Fitur Bentuk

Ekstraksi fitur bentuk dilakukan untuk mendapatkan informasi mengenai bentuk dan ukuran daun.

Fitur yang digunakan:
- Area
- Perimeter
- Aspect Ratio
- Circularity

### C. Ekstraksi Fitur Tekstur

Ekstraksi fitur tekstur menggunakan metode Gray Level Co-occurrence Matrix (GLCM).

Fitur yang digunakan:
- Contrast
- Dissimilarity
- Homogeneity
- Energy
- Correlation

### D. Ekstraksi Fitur Warna

Ekstraksi fitur warna menggunakan ruang warna HSV.

Fitur yang digunakan:
- Mean Hue
- Mean Saturation
- Mean Value

Total terdapat 12 fitur yang digunakan untuk proses klasifikasi.

## 5. Metode Klasifikasi

Dua algoritma Machine Learning digunakan dalam proyek ini:

**K-Nearest Neighbor (KNN)**

KNN melakukan klasifikasi berdasarkan kedekatan karakteristik suatu data dengan data lainnya. Sebelum digunakan, fitur distandardisasi menggunakan StandardScaler.

**Decision Tree**

Decision Tree melakukan klasifikasi berdasarkan aturan keputusan yang dibentuk dari data training.

## 6. Hasil Pengujian

Hasil pengujian menggunakan data testing adalah sebagai berikut:

| Algoritma | Akurasi |
|---|---:|
| KNN | 74,68% |
| Decision Tree | 62,03% |

Berdasarkan hasil tersebut, KNN memperoleh akurasi lebih tinggi dibandingkan Decision Tree pada pengujian yang dilakukan.

## 7. Hasil Akhir

Hasil dari tahap pengolahan data ini adalah:
- Program preprocessing dan segmentasi gambar daun.
- Program ekstraksi 12 fitur daun mangrove.
- Dataset hasil ekstraksi dalam format CSV.
- Model klasifikasi KNN dan Decision Tree.
- Hasil evaluasi kedua algoritma.

Hasil pengolahan data dan model ini selanjutnya dapat digunakan dalam pengembangan website klasifikasi daun mangrove.

## 8. Evaluasi dan Perbandingan Model

Pada proyek ini, dilakukan pengujian terhadap dua algoritma Machine Learning, yaitu K-Nearest Neighbor (KNN) dan Decision Tree.

Pengujian dilakukan menggunakan 79 gambar pada data testing. Hasil evaluasi kedua algoritma adalah sebagai berikut:

| Metrik | KNN | Decision Tree |
|---|---:|---:|
| Accuracy | 74,68% | 62,03% |
| Precision | 77,65% | 61,45% |
| Recall | 74,68% | 62,03% |
| F1-Score | 75,37% | 61,20% |

Berdasarkan hasil pengujian, KNN memperoleh nilai lebih tinggi pada seluruh metrik dibandingkan Decision Tree.

Dengan demikian, KNN menjadi algoritma dengan performa lebih baik pada pengujian dataset yang digunakan dalam proyek ini.

### Confusion Matrix

Confusion Matrix digunakan untuk melihat jumlah prediksi yang benar dan salah pada setiap jenis daun mangrove.

Hasil Confusion Matrix dari kedua algoritma dapat dilihat pada folder `evaluation`.

### Grafik Perbandingan

Grafik perbandingan digunakan untuk mempermudah melihat perbedaan performa KNN dan Decision Tree berdasarkan Accuracy, Precision, Recall, dan F1-Score.

Grafik dan tabel evaluasi tersedia pada folder `evaluation` di repository ini.
