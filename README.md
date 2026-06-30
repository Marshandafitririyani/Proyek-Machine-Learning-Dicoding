# 🚀 Proyek Machine Learning: End-to-End Fraud Risk Clustering & Classification

Proyek ini merupakan implementasi pipeline Machine Learning lengkap (*end-to-end*) mulai dari proses **Exploratory Data Analysis (EDA)**, **Data Preprocessing**, **Unsupervised Learning (Clustering)** untuk pembuatan label otomatis, hingga **Supervised Learning (Classification)** menggunakan algoritma Decision Tree.

---

## 📌 Fitur & Alur Kerja Proyek

### 📋 Kriteria 1: Exploratory Data Analysis (EDA)
* Mengintip struktur data teratas menggunakan fungsi `head()`.
* Mengecek tipe data, jumlah baris, dan mendeteksi kolom dengan *missing value* via `info()`.
* Merangkum statistik deskriptif data numerik dan kategorikal menggunakan fungsi `describe()`.

### 🧹 Kriteria 2: Pembersihan & Pra-Pemrosesan Data
* Identifikasi dini data kosong dan baris duplikat melalui kombinasi `isnull().sum()` dan `duplicated().sum()`.
* Penanganan *missing values* dengan metode *drop* (`dropna()`) dan penghapusan duplikasi data (`drop_duplicates()`).
* Menghapus fitur identitas/metadata yang tidak relevan bagi model (`TransactionID`, `AccountID`, `DeviceID`, `IPAddress`, `MerchantID`, `TransactionDate`).
* Transformasi fitur kategorikal teks (`Risk_Level`) menjadi representasi numerik menggunakan `LabelEncoder()`.

### 🤖 Kriteria 3 & 4: Membangun Model Clustering & Interpretasi
* Menggunakan teknik **Elbow Method** berbantuan pustaka `KElbowVisualizer()` untuk menentukan jumlah *cluster* ($K$) yang paling optimal secara matematis.
* Segmentasi data menggunakan algoritma **K-Means Clustering** dari `sklearn.cluster.KMeans`.
* Hasil clustering diekspor kembali ke dalam dataset sebagai kolom label baru bernama **`Target`**.
* Menyimpan objek model terlatih dengan nama file `model_clustering` via `joblib`.
* Analisis statistik deskriptif per kelompok (*mean*, *min*, *max*) untuk mengekstrak karakteristik dan pola unik dari tiap *cluster*.
* Dataset final yang telah bersih diekspor secara lokal menjadi berkas `data_training_clean.csv`.

### 🌳 Kriteria 5: Membangun Model Klasifikasi
* Membagi dataset hasil pemrosesan ke dalam *Data Train* dan *Data Test* secara proporsional ($80:20$) menggunakan fungsi `train_test_split()`.
* Melatih algoritma **Decision Tree Classifier** untuk memprediksi label `Target` (hasil dari tahap clustering).
* Menyimpan model klasifikasi akhir dengan nama berkas `decision_tree_model.h5` menggunakan fungsi `joblib.dump()`.

---

## 📁 Struktur Berkas Hasil Output (Isi ZIP Paket Proyek)

Apabila Anda mengunduh paket proyek ini (`Proyek_Machine_Learning.zip`), berikut adalah berkas utama yang wajib dilampirkan untuk proses penilaian otomatis oleh *reviewer*:

| Nama Berkas | Deskripsi / Fungsi | kriteria Terkait |
| :--- | :--- | :--- |
| 📄 **`model_clustering`** | File model K-Means yang menyimpan aturan segmentasi cluster. | Kriteria 3 |
| 📄 **`decision_tree_model.h5`** | File model Decision Tree untuk klasifikasi target. | Kriteria 5 |
| 📊 **`data_training_clean.csv`** | Dataset hasil pembersihan yang sudah dilengkapi kolom `Target`. | Kriteria 4 |

---

## 🛠️ Panduan Instalasi & Menjalankan Proyek

### 1. Prasyarat Pustaka (Prerequisites)
Pastikan Anda sudah memasang Python di lingkungan lokal atau menggunakan lingkungan cloud (Google Colab). Pasang semua pustaka yang dibutuhkan lewat terminal/command prompt:

```bash
pip install pandas numpy scikit-learn matplotlib yellowbrick joblib
