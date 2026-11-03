import os
import re
import json
import joblib
import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from scipy import sparse
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

# ------------------------------------------------------------------------------
# 0. KONFIGURASI NLTK & PATH FILE
# ------------------------------------------------------------------------------
SEED = 42

nltk.data.path.append("/usr/share/nltk_data")
try:
    stop_words = set(stopwords.words('indonesian'))
except LookupError:
    nltk.download('stopwords')
    stop_words = set(stopwords.words('indonesian'))

file_cnn = r'RAW\dataset_cnn_10k.xlsx'
file_kompas = r'RAW\dataset_kompas_4k.xlsx'
file_tempo = r'RAW\dataset_tempo_6k.xlsx'
file_tbh = r'RAW\dataset_turnbackhoax_10k.xlsx'

folder_out = 'OUTPUT'
os.makedirs(folder_out, exist_ok=True)

import re

# Penanda Awal Narasi
penanda_awal = [
    '[NARASI]:', '[NARASI]', 'NARASI:', 'NARASI :', 'Narasi:', 'Narasi :', 
    'Narasi(Diterjemahkan ke Bahasa Indonesia)'
]

# Penanda Akhir Narasi Utama (Bagian awal masuk ke PENJELASAN)
penanda_akhir = [
    '[PENJELASAN]:', '[PENJELASAN]', 'PENJELASAN:', 'PENJELASAN :', 
    'Penjelasan :', 'Penjelasan:', 'PENJELASAN'
]

# Regex untuk menangkap berbagai variasi penanda lanjutan narasi
pola_lanjutan_regex = r'(?:\(lanjutan narasi\)|\[lanjutan narasi\]|narasi lanjutan[:\s]*|\(narasi lanjutan di bagian referensi\))'
pola_akhir_regex = '|'.join(re.escape(p) for p in penanda_akhir)

def ambil_narasi(teks):
    if not isinstance(teks, str):
        return ''
    
    # 1. Ambil Narasi Utama (Teks setelah penanda awal)
    narasi_utama = ''
    for p in penanda_awal:
        if p in teks:
            narasi_utama = teks.split(p, 1)[1]
            break

    # Potong narasi utama sebelum masuk ke bagian PENJELASAN
    narasi_utama = re.split(pola_akhir_regex, narasi_utama, maxsplit=1, flags=re.IGNORECASE)[0]

    # 2. Modifikasi Bagian Lanjutan Narasi
    narasi_lanjutan = ''
    match_lanjutan = re.search(pola_lanjutan_regex, teks, flags=re.IGNORECASE)
    
    if match_lanjutan:
        # Ambil teks setelah penanda lanjutan narasi ditemukan
        sisa_teks = teks[match_lanjutan.end():]
        # Potong jika di bawahnya masih ada bagian PENJELASAN/REFERENSI lain
        sisa_teks = re.split(pola_akhir_regex, sisa_teks, maxsplit=1, flags=re.IGNORECASE)[0]
        narasi_lanjutan = sisa_teks

    # Gabungkan narasi utama dengan lanjutan narasi
    narasi = (narasi_utama + " " + narasi_lanjutan).strip()

    # 3. Pembersihan Tambahan (Noise Cleanups)
    # Hapus selipan keterangan penanda di tengah kalimat
    narasi = re.sub(r'\[Narasi dilanjutkan[^\]]*\]', ' ', narasi, flags=re.IGNORECASE)
    narasi = re.sub(r'\(Narasi lanjutan[^\)]*\)', ' ', narasi, flags=re.IGNORECASE)
    
    # Hapus metadata Penulis/Editor di bagian paling akhir
    narasi = re.sub(r'(?:Penulis|Editor)\s*:\s*[\w\s.]+$', '', narasi, flags=re.IGNORECASE)
    
    # Rapikan spasi berlebih
    narasi = re.sub(r'\s+', ' ', narasi).strip()

    return narasi

# ------------------------------------------------------------------------------
# 2. MUAT DATASET AWAL & DESKRIPSI
# ------------------------------------------------------------------------------
df_cnn = pd.read_excel(file_cnn)
df_kompas = pd.read_excel(file_kompas)
df_tempo = pd.read_excel(file_tempo)
df_tbh = pd.read_excel(file_tbh)

datasets_raw = {
    "CNN Indonesia": df_cnn,
    "Kompas": df_kompas,
    "Tempo": df_tempo,
    "TurnBackHoax": df_tbh
}

print("="*80)
print("INFORMASI & DESKRIPSI DATASET AWAL\n")
print("="*80)

for nama, df_item in datasets_raw.items():
    print(f"\n>>> DATASET: {nama}")
    print(df_item.info())
    print("\n[5 Contoh Baris Data Awal]")
    print(df_item.head())
    print("-" * 80)

# ------------------------------------------------------------------------------
# TAMBAHAN: PENGECEKAN KUALITAS DATA AWAL PER 4 DATASET SEBELUM DIGABUNG
# ------------------------------------------------------------------------------
# Persiapkan teks narasi TBH terlebih dahulu khusus untuk pengecekan
df_tbh_check = df_tbh.dropna(subset=['Title', 'FullText']).reset_index(drop=True)
df_tbh_check['narasi'] = df_tbh_check['FullText'].apply(ambil_narasi)

datasets_check = {
    "CNN Indonesia": (df_cnn, 'Title', 'FullText', 0),
    "Kompas": (df_kompas, 'Title', 'FullText', 0),
    "Tempo": (df_tempo, 'Title', 'FullText', 0),
    "TurnBackHoax": (df_tbh_check, 'Title', 'FullText', 1)
}

print("\n" + "="*80)
print("PENGECEKAN KUALITAS DATA PER 4 DATASET (SEBELUM DIGABUNG)")
print("="*80)

for nama, (df_item, col_title, col_text, label_val) in datasets_check.items():
    print(f"\n>>> ANALISIS KUALITAS DATA: {nama} (Label Default: {label_val})")
    # A. Missing Values
    m_title = df_item[col_title].isnull().sum()
    m_text = df_item[col_text].isnull().sum()
    print(f"[A. Missing Values] Judul Kosong: {m_title} | Teks Kosong: {m_text}")
    
    # B. Duplikasi
    d_title = df_item.duplicated(subset=[col_title]).sum()
    d_text = df_item.duplicated(subset=[col_text]).sum()
    print(f"[B. Duplikasi] Judul Duplikat: {d_title} | Teks Duplikat: {d_text}")
    
    # C. Statistik Panjang Teks
    panjang_kata = df_item[col_text].astype(str).str.split().str.len()
    print(f"[C. Statistik Kata] Mean: {panjang_kata.mean():.1f} kata | Median: {panjang_kata.median():.0f} kata | Min: {panjang_kata.min()} | Max: {panjang_kata.max()}")
    print("-" * 80)

# ------------------------------------------------------------------------------
# EKSTRAKSI NARASI TURNBACKHOAX & TAMPILKAN SEBELUM VS SESUDAH
# ------------------------------------------------------------------------------
df_tbh = df_tbh.dropna(subset=['Title', 'FullText']).reset_index(drop=True)
df_tbh['narasi'] = df_tbh['FullText'].apply(ambil_narasi)

print("\n" + "="*80)
print("EKSTRAKSI NARASI TURNBACKHOAX (KOMPARASI 1 INDEKS PILIHAN)")
print("="*80)

def cetak_ekstraksi_narasi_by_index(df, target_idx=0):
    if target_idx not in df.index:
        print(f"Indeks {target_idx} tidak ditemukan. Menggunakan indeks pertama ({df.index[0]}).")
        target_idx = df.index[0]
        
    row = df.loc[target_idx]
    
    print(f"\n>>> HASIL EKSTRAKSI NARASI TURNBACKHOAX (Index {target_idx})")
    print(f"Judul   : {row['Title']}")
    print("-" * 80)
    print("[SEBELUM EKSTRAKSI - Teks Mentah FullText]:")
    print(row['FullText'])
    print("-" * 80)
    print("[SESUDAH EKSTRAKSI - Narasi Klaim Murni]:")
    print(row['narasi'])
    print("=" * 80)

# 1. Cetak 1 sampel spesifik secara mendalam (Indeks 0)
cetak_ekstraksi_narasi_by_index(df_tbh, target_idx=0)

# 2. Ambil 5 sampel acak dan TAMPILKAN tabel komparasi ke layar console
print("\n" + "="*80)
print("TABEL KOMPARASI 5 SAMPEL SEBELUM VS SESUDAH EKSTRAKSI NARASI")
print("="*80)

sample_tbh = df_tbh[df_tbh['narasi'].str.len() > 10].sample(n=min(5, len(df_tbh)), random_state=SEED).copy()

df_komparasi_tbh = pd.DataFrame({
    'Judul': sample_tbh['Title'].values,
    'SEBELUM (FullText)': sample_tbh['FullText'].astype(str).str[:150] + "...",
    'SESUDAH (Narasi)': sample_tbh['narasi'].astype(str).str[:150] + "..."
})

# PERBAIKAN: Cetak DataFrame komparasi ke layar
print(df_komparasi_tbh)
print("="*80 + "\n")

# ------------------------------------------------------------------------------
# STANDARISASI KOLOM & PENGGABUNGAN DATASET
# ------------------------------------------------------------------------------
df_cnn_std = df_cnn[['Title', 'FullText']].rename(columns={'Title': 'title', 'FullText': 'fulltext'}).assign(label=0)
df_kompas_std = df_kompas[['Title', 'FullText']].rename(columns={'Title': 'title', 'FullText': 'fulltext'}).assign(label=0)
df_tempo_std = df_tempo[['Title', 'FullText']].rename(columns={'Title': 'title', 'FullText': 'fulltext'}).assign(label=0)
df_tbh_std = df_tbh[['Title', 'narasi']].rename(columns={'Title': 'title', 'narasi': 'fulltext'}).assign(label=1)

# Gabungkan dataset
df_non_hoax = pd.concat([df_cnn_std, df_kompas_std, df_tempo_std], ignore_index=True)
df_all = pd.concat([df_non_hoax, df_tbh_std], ignore_index=True)
# ------------------------------------------------------------------------------
# 3. HASIL SETELAH PENGGABUNGAN DATASET
# ------------------------------------------------------------------------------
print("\n" + "="*80)
print("2. HASIL SETELAH DATASET DIGABUNG (DF_ALL)")
print("="*80)
print(f"Total Baris Data  : {len(df_all)} baris")
print(f"Total Kolom Data  : {df_all.shape[1]} kolom")

print("\n[Detail Kolom & Tipe Data DF_ALL]")
print(df_all.dtypes)

print("\n[Distribusi Label DF_ALL Awal]")
print(df_all['label'].value_counts().rename(index={0: 'Fakta (0)', 1: 'Hoaks (1)'}))

print("\n[Penggalan Dataset Tergabung (df_all.head)]")
print(df_all.head())

# ------------------------------------------------------------------------------
# 4. PENANGANAN MISSING VALUES DAN DUPLIKASI DATA (BERDASARKAN JUDUL)
# ------------------------------------------------------------------------------
print("\n" + "="*80)
print("3. PENANGANAN MISSING VALUES & DATA DUPLIKAT (CEK JUDUL)")
print("="*80)

missing_before = df_all[['title', 'fulltext']].isnull().sum()
print("[Jumlah Missing Values Sebelum Dihapus]")
print(missing_before)

total_sebelum_clean = len(df_all)
df_all = df_all.dropna(subset=['title', 'fulltext'])
df_all = df_all[df_all['fulltext'].astype(str).str.strip().str.len() > 10].reset_index(drop=True)
print(f"\nJumlah data dibuang karena Kosong / Narasi <= 10 Karakter: {total_sebelum_clean - len(df_all)} baris")

df_all['_title_key'] = (
    df_all['title'].astype(str).str.lower()
    .str.replace(r'[^\w\s]', ' ', regex=True)
    .str.replace(r'\s+', ' ', regex=True)
    .str.strip()
)

konflik_label = df_all.groupby('_title_key')['label'].transform('nunique') > 1
num_konflik = konflik_label.sum()
df_all = df_all[~konflik_label].reset_index(drop=True)

sebelum_dedup = len(df_all)
df_all = df_all.drop_duplicates(subset=['_title_key']).reset_index(drop=True)
df_all = df_all.drop(columns=['_title_key'])

print(f"Jumlah baris dengan konflik label pada judul (dibuang) : {num_konflik} baris")
print(f"Jumlah baris dengan judul duplikat persis (dibuang)    : {sebelum_dedup - len(df_all)} baris")
print(f"Total Baris Data Bersih setelah DEDUP Judul           : {len(df_all)} baris")

print("\n[Distribusi Label Setelah Hapus Missing Values & Duplikat Judul]")
print(df_all['label'].value_counts().rename(index={0: 'Fakta (0)', 1: 'Hoaks (1)'}))

# ------------------------------------------------------------------------------
# 5. FILTER TOPIK POLITIK
# ------------------------------------------------------------------------------
politik_keywords = [
    "politik", "pemilu", "pemilihan umum", "pilkada", "pileg", "pilpres", "kampanye",
    "partai", "partai politik", "caleg", "capres", "cawapres", "calon presiden",
    "calon wakil presiden", "calon legislatif", "suara", "TPS", "DPT", "KPU", "Bawaslu",
    "politikus", "politisi", "anggota DPR", "DPR", "DPRD", "MPR", "lembaga legislatif",
    "parlemen", "ormas", "LSM", "koalisi", "oposisi", "kubu", "kabinet", "menteri",
    "reshuffle", "pemerintahan", "kekuasaan", "pemangku kebijakan", "kepala daerah",
    "gubernur", "bupati", "wali kota", "presiden", "wakil presiden", "sidang paripurna",
    "perppu", "peraturan", "undang-undang", "RUU", "RUU KUHP", "UU ITE", "konstitusi",
    "amandemen", "demokrasi", "otoriter", "otoritarian", "diktator", "sistem politik",
    "ideologi", "pancasila", "reformasi", "orba", "orde baru", "orde lama", "kebijakan",
    "anggaran", "APBN", "APBD", "korupsi", "nepotisme", "kolusi", "KKN", "KPK", "MK",
    "MA", "hukum tata negara", "pelanggaran HAM", "demonstrasi", "aksi", "unjuk rasa",
    "aktivis", "suara rakyat", "politik identitas", "politik uang", "black campaign",
    "hoaks politik", "buzzer", "opini publik"
]

def is_politik(fulltext):
    if pd.isna(fulltext):
        return 0
    text_lower = str(fulltext).lower()
    return int(any(kata in text_lower for kata in politik_keywords))

df_all['politik'] = df_all['fulltext'].apply(is_politik)
df_all = df_all[df_all['politik'] == 1].reset_index(drop=True)

print("\n" + "="*80)
print("4. HASIL SETELAH FILTER TOPIK POLITIK")
print("="*80)
print(f"Total Baris Berita Politik : {len(df_all)} baris")

print("\n[Distribusi Label Berita Politik]")
print(df_all['label'].value_counts().rename(index={0: 'Fakta (0)', 1: 'Hoaks (1)'}))

print("\n[Penggalan Dataset Politik (df_all.head)]")
print(df_all[['title', 'politik', 'label']].head())

# ------------------------------------------------------------------------------
# 6. PREPROCESSING TEKS & NLTK STOPWORDS
# ------------------------------------------------------------------------------
kata_penting = {
    'tidak', 'bukan', 'tak', 'belum', 'tanpa',
    'mengapa', 'kenapa', 'apakah', 'siapa', 'kapan', 'dimana',
    'ini', 'itu', 'tersebut', 'inilah', 'itulah',
    'pasti', 'mungkin', 'jelas', 'tentu', 'justru', 'harus',
    'mereka', 'kami', 'kita', 'anda', 'orang',
    'sekarang', 'kemarin', 'besok', 'kemudian', 'akhirnya', 'benar'
}

stopwords_cleaned = stop_words - kata_penting

def clean_text(fulltext):
    if not isinstance(fulltext, str):
        return ""
        
    fulltext = fulltext.lower()
    
    fulltext = re.sub(
        r'\s(?:Simak selengkapnya|Video Jurnalis|Penulis Naskah|Penulis:|Produser:|Baca juga).*$',
        '', fulltext, flags=re.I | re.S
    )
    fulltext = re.sub(
        r'^[\w .,]{0,40}?(?:tempo\.co|kompas\.com|cnn indonesia)[\w .,]{0,30}[-\u2013\u2014]+\s*',
        '', fulltext, flags=re.I
    )
    fulltext = re.sub(r'^\s*\[[^\]]{1,30}\]\s*', '', fulltext)
    fulltext = re.sub(r'(?i)\b(?:cnn indonesia|kompas\.com|tempo\.co|turnbackhoax)\b', ' ', fulltext)

    fulltext = re.sub(r'http\S+', '', fulltext)
    fulltext = re.sub(r'@\w+', '', fulltext)
    fulltext = re.sub(r'#\w+', '', fulltext)
    fulltext = re.sub(r'\d+', '', fulltext)
    fulltext = re.sub(r'[^\w\s]', '', fulltext)
    
    tokens = fulltext.split()
    tokens = [word for word in tokens if word not in stopwords_cleaned]
    return " ".join(tokens)

df_all['clean_text'] = df_all['fulltext'].apply(clean_text)
df_all = df_all[df_all['clean_text'].str.strip() != ''].reset_index(drop=True)

print("\n" + "="*80)
print("5. HASIL SETELAH PREPROCESSING TEKS")
print("="*80)
print("[5 Contoh Komparasi Teks Sebelum vs Sesudah Preprocessing]\n")

# Mengambil 3 sampel Fakta (0) dan 3 sampel Hoaks (1)
df_fakta = df_all[df_all['label'] == 0].sample(n=3, random_state=SEED)
df_hoaks = df_all[df_all['label'] == 1].sample(n=3, random_state=SEED)

# Gabungkan sampel untuk ditampilkan
df_sampel_berimbang = pd.concat([df_fakta, df_hoaks])

print("="*80)
print("KOMPARASI PREPROCESSING (3 SAMPER FAKTA & 3 SAMPEL HOAKS)")
print("="*80 + "\n")

for idx, row in df_sampel_berimbang.iterrows():
    label_nama = "Fakta (0)" if row['label'] == 0 else "Hoaks (1)"
    print(f"--- [Index {idx} | Label: {label_nama}] ---")
    print(f"SEBELUM : {str(row['fulltext'])[:400]}...\n")
    print(f"SESUDAH : {str(row['clean_text'])[:400]}...\n")
    print("-" * 60)

# ------------------------------------------------------------------------------
# 7. PEMBAGIAN DATASET (TRAIN, VAL, TEST SPLIT) SEED & INDEKS
# ------------------------------------------------------------------------------
X = df_all['clean_text']
y = df_all['label']

indices = np.arange(len(df_all))

# Split Pertama: 70% Train, 30% Temporary (Val + Test)
idx_train, idx_temp, X_train, X_temp, y_train, y_temp = train_test_split(
    indices, X, y, test_size=0.30, random_state=SEED, stratify=y
)

# Split Kedua: 15% Validation, 15% Test
idx_val, idx_test, X_val, X_test, y_val, y_test = train_test_split(
    idx_temp, X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
)

print("="*80)
print("6. HASIL SETELAH PEMBAGIAN DATASET (70% Train, 15% Val, 15% Test)")
print("="*80)
print(f"Jumlah Data Train (Pelatihan) : {len(X_train)} sampel")
print(f"Jumlah Data Val (Validasi)    : {len(X_val)} sampel")
print(f"Jumlah Data Test (Pengujian)  : {len(X_test)} sampel")

df_split_dist = pd.DataFrame({
    'Train (70%)': y_train.value_counts(),
    'Validation (15%)': y_val.value_counts(),
    'Test (15%)': y_test.value_counts()
}).rename(index={0: 'Fakta (0)', 1: 'Hoaks (1)'})
df_split_dist.loc['Total'] = df_split_dist.sum()

print("\n[Distribusi Label Pada Setiap Split]")
print(df_split_dist)

# SIMPAN INDEKS SPLIT KE JSON UNTUK TAHAP UAS
split_indices = {
    'seed': SEED,
    'train_indices': idx_train.tolist(),
    'val_indices': idx_val.tolist(),
    'test_indices': idx_test.tolist()
}
with open(os.path.join(folder_out, 'split_indices.json'), 'w') as f:
    json.dump(split_indices, f)
print(f"\n[INFO] Indeks Split & Seed ({SEED}) telah disimpan di '{folder_out}/split_indices.json'")

# ------------------------------------------------------------------------------
# 8. REPRESENTASI TEKS (TF-IDF VECTORIZER)
# ------------------------------------------------------------------------------
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))

# Fit HANYA pada data Train untuk mencegah Data Leakage
X_train_tfidf = tfidf.fit_transform(X_train)
X_val_tfidf = tfidf.transform(X_val)
X_test_tfidf = tfidf.transform(X_test)

print("\n" + "="*80)
print("7. HASIL REPRESENTASI TEKS (TF-IDF)")
print("="*80)
print(f"Dimensi Matriks TF-IDF Train      : {X_train_tfidf.shape}")
print(f"Dimensi Matriks TF-IDF Validation : {X_val_tfidf.shape}")
print(f"Dimensi Matriks TF-IDF Test       : {X_test_tfidf.shape}")

feature_names = np.array(tfidf.get_feature_names_out())
print(f"\nTotal Vocabulary (Fitur) Terbentuk : {len(feature_names)}")
print("Contoh 15 Fitur Kata/N-gram pertama :", feature_names[:15])

# Tampilkan Matriks TF-IDF Sampel Pertama Data Train
df_sample_tfidf = pd.DataFrame(
    X_train_tfidf[0].T.todense(), 
    index=feature_names, 
    columns=["Nilai_TFIDF"]
).sort_values(by="Nilai_TFIDF", ascending=False)

print("\n[10 Fitur Kata dengan Nilai TF-IDF Tertinggi pada Dokumen Train Pertama]")
print(df_sample_tfidf.head(10))

# Simpan Representasi Teks & Vectorizer untuk UAS
joblib.dump(tfidf, os.path.join(folder_out, 'tfidf_vectorizer.joblib'))
sparse.save_npz(os.path.join(folder_out, 'X_train_tfidf.npz'), X_train_tfidf)
sparse.save_npz(os.path.join(folder_out, 'X_val_tfidf.npz'), X_val_tfidf)
sparse.save_npz(os.path.join(folder_out, 'X_test_tfidf.npz'), X_test_tfidf)
np.save(os.path.join(folder_out, 'y_train.npy'), y_train.values)
np.save(os.path.join(folder_out, 'y_val.npy'), y_val.values)
np.save(os.path.join(folder_out, 'y_test.npy'), y_test.values)

print(f"[INFO] Vectorizer dan Matriks TF-IDF berhasil disimpan ke folder '{folder_out}'")
