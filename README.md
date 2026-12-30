## Struktur Folder

```
hoax-classification
├── app.py               # Aplikasi demo untuk prediksi
├── preprocessing.py     # Pembersihan dan persiapan teks
├── train.py             # Pelatihan dan evaluasi model
├── requirements.txt     # Daftar dependensi
├── README.md
├── models/              # Model, vectorizer, label, konfigurasi
├── outputs/             # Hasil evaluasi
│   ├── logs/            # Log proses pelatihan dan evaluasi
│   └── plots/           # Grafik visualisasi hasil evaluasi
└── RAW/                 # Dataset yang digunakan
```

| Berkas | Fungsi |
|---|---|
| `app.py` | Memuat model dan vectorizer, menerima teks, lalu menampilkan prediksi, keyakinan model, dan log umpan balik sederhana. |
| `preprocessing.py` | Mengolah data mentah dan teks masukan. Pengambilan NARASI, penanganan *missing values*, duplikasi, memfilter topik politik, *casefolding*, hapus hastag, angka, *stopwords*.  |
| `train.py` | Membagi data, membuat fitur TF-IDF, melatih dan membandingkan model (Logistic Regression dan SVM), lalu menyimpan model terbaik. |
| `RAW/dataset_*.xlsx` | Empat dataset, 3 Portal Berita dan 1 TurnbBackHoax. |
| `models/best_model_<versi>.joblib` | Model klasifikasi terlatih. |
| `models/tfidf_vectorizer_<versi>.joblib` | Vectorizer TF-IDF pasangan model dengan versi yang sama. |
| `models/model_config_<versi>.json` | Konfigurasi model per versi. |
| `models/label_map.json` | Pemetaan angka kelas ke nama label. |
| `outputs/hasil_evaluasi_<versi>.csv` | Ringkasan metrik evaluasi. |
| `outputs/plot/cm_logistic_regression_<versi>.png`, `outputs/cm_svm_<versi>.png` | Confusion matrix kedua model. |
| `outputs/perbandingan_metrik_test_<versi>.png` | Perbandingan metrik pada data uji. |
| `outputs/distribusi_*.png` | Grafik distribusi data. |
| `outputs/hoax_dataset_prepared_v1.csv` | Dataset yang telah digabungkan dan sudah melalui tahap preprocesing penuh |
| `outputs/hoax_dataset_prepared_v2.csv` | Dataset V2 ini adalah data yang tidak menghapus angka dan *casefolding* |

## Instalasi Dependensi

Prasyarat: Python 3.13+ .

```bash
git clone https://github.com/YudhaStacy/midterm-nlp.git hoax-classification
cd hoax-classification

# JIKA MAU MEMBUAT VENV
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

# BISA LANGSUNG INSTALL DEPEDENSI
pip install -r requirements.txt
```

## 3. Mengunduh dan Memuat Model

Model tersimpan di folder `models/` sebagai berkas biasa.

Contoh memuat model pada berkas `train.py`:

```python
MODEL_VERSION = "v2" # Ganti menyesuaikan versi yang akan digunakan
folder_models, folder_out = "models", "outputs"
os.makedirs(folder_models, exist_ok=True)
os.makedirs(folder_out, exist_ok=True)

df_all = pd.read_csv(os.path.join(folder_out, "hoax_dataset_prepared_v2.csv"), sep=";")
df_all["clean_text"] = df_all["clean_text"].astype(str)
```


## 4. Menjalankan Aplikasi

Tidak perlu pelatihan ulang. jalankan perintah berikut dan `http://localhost:8501` akan otomatis terbuka pada browser.

```bash
streamlit run app.py
```

## 5. Contoh Input dan Output

![Example I/O](image.png)

## 6. Versi Model dan Riwayat Perubahan

| Versi | Perubahan | Model Terbaik |
|---|---|---|
| v1 | dataset di *preprocesing* penuh | SVM Linear SVC (c=1.0)| 
| v2 | dataset tidak melalui penghapusan angka dan *casfolding* | Logistic Regression (c=10) |

## 7. Pelatihan Ulang (Opsional)

Hanya diperlukan untuk membuat model baru. Data harus disiapkan sendiri di folder `RAW/` karena tidak disertakan.

```bash
python preprocessing.py
python train.py
```

## 8. Sumber, Lisensi, dan Data

**Sumber data:**

DATASET: [kaggle.com/indonesian-fact-and-hoax-political-news](https://www.kaggle.com/datasets/linkgish/indonesian-fact-and-hoax-political-news?select=RAW)

## 9. Keterbatasan

- Prediksi didasarkan pada pola kata dari data latih, bukan pemeriksaan fakta.
- Rentan waktu dataset berikisar dari 2017-2023
- Panjang teks kelas hoax dan fakta berbeda, kelas hoax relatif lebih pendek dari kelas fakta
- Jumlah kelas tidak seimbang
