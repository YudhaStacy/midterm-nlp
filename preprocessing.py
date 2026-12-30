import os
import re
import csv
import pandas as pd
import nltk
from nltk.corpus import stopwords
import matplotlib.pyplot as plt

# KONFIGURASI NLTK & PATH FILE
SEED = 42
VERSION = "v2"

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

folder_models = 'models'
folder_out = 'outputs'
folder_plot = os.path.join(folder_out, "plot")
os.makedirs(folder_models, exist_ok=True)
os.makedirs(folder_out, exist_ok=True)
os.makedirs(folder_plot, exist_ok=True)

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

# MUAT DATASET AWAL & DESKRIPSI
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

print("\n[Informasi & Deskripsi Dataset Awal]")
for nama, df_item in datasets_raw.items():
    print(f"\n> {nama}")
    print(df_item.info())
    print(df_item.head())

# Persiapkan teks narasi TBH terlebih dahulu khusus untuk pengecekan
df_tbh_check = df_tbh.dropna(subset=['Title', 'FullText']).reset_index(drop=True)
df_tbh_check['narasi'] = df_tbh_check['FullText'].apply(ambil_narasi)

datasets_check = {
    "CNN Indonesia": (df_cnn, 'Title', 'FullText', 0),
    "Kompas": (df_kompas, 'Title', 'FullText', 0),
    "Tempo": (df_tempo, 'Title', 'FullText', 0),
    "TurnBackHoax": (df_tbh_check, 'Title', 'FullText', 1)
}
print("\n[Pengecekan Kualitas Data Awal]")
for nama, (df_item, col_title, col_text, label_val) in datasets_check.items():
    print(f"\n> {nama} (Label Default: {label_val})")
    m_title = df_item[col_title].isnull().sum()
    m_text = df_item[col_text].isnull().sum()
    print(f"Missing Values | Judul: {m_title} | Teks: {m_text}")
    
    d_title = df_item.duplicated(subset=[col_title]).sum()
    d_text = df_item.duplicated(subset=[col_text]).sum()
    print(f"Duplikasi      | Judul: {d_title} | Teks: {d_text}")
    
    panjang_kata = df_item[col_text].astype(str).str.split().str.len()
    print(f"Statistik Kata | Mean: {panjang_kata.mean():.1f} | Median: {panjang_kata.median():.0f} | Min: {panjang_kata.min()} | Max: {panjang_kata.max()}")

# EKSTRAKSI NARASI TURNBACKHOAX & TAMPILKAN SEBELUM VS SESUDAH
df_tbh = df_tbh.dropna(subset=['Title', 'FullText']).reset_index(drop=True)
df_tbh['narasi'] = df_tbh['FullText'].apply(ambil_narasi)

print("\n[Ekstraksi Narasi TurnBackHoax]")
def cetak_ekstraksi_narasi_by_index(df, target_idx=0):
    if target_idx not in df.index:
        print(f"Indeks {target_idx} tidak ditemukan. Menggunakan indeks pertama ({df.index[0]}).")
        target_idx = df.index[0]
        
    row = df.loc[target_idx]
    
    print(f"Index {target_idx} | Judul: {row['Title']}")
    print("SEBELUM:", row['FullText'])
    print("SESUDAH:", row['narasi'])

# Cetak 1 sampel spesifik secara mendalam (Indeks 0)
cetak_ekstraksi_narasi_by_index(df_tbh, target_idx=0)

# Ambil 5 sampel acak dan TAMPILKAN tabel komparasi ke layar console
print("\n[Komparasi 5 Sampel Ekstraksi Narasi]")
sample_tbh = df_tbh[df_tbh['narasi'].str.len() > 10].sample(n=min(5, len(df_tbh)), random_state=SEED).copy()

df_komparasi_tbh = pd.DataFrame({
    'Judul': sample_tbh['Title'].values,
    'SEBELUM (FullText)': sample_tbh['FullText'].astype(str).str[:150] + "...",
    'SESUDAH (Narasi)': sample_tbh['narasi'].astype(str).str[:150] + "..."
})
print(df_komparasi_tbh)

# STANDARISASI KOLOM & PENGGABUNGAN DATASET
df_cnn_std = df_cnn[['Title', 'FullText']].rename(columns={'Title': 'title', 'FullText': 'fulltext'}).assign(label=0)
df_kompas_std = df_kompas[['Title', 'FullText']].rename(columns={'Title': 'title', 'FullText': 'fulltext'}).assign(label=0)
df_tempo_std = df_tempo[['Title', 'FullText']].rename(columns={'Title': 'title', 'FullText': 'fulltext'}).assign(label=0)
df_tbh_std = df_tbh[['Title', 'narasi']].rename(columns={'Title': 'title', 'narasi': 'fulltext'}).assign(label=1)

# Gabungkan dataset
df_non_hoax = pd.concat([df_cnn_std, df_kompas_std, df_tempo_std], ignore_index=True)
df_all = pd.concat([df_non_hoax, df_tbh_std], ignore_index=True)

# HASIL SETELAH PENGGABUNGAN DATASET
print(f"\n[Dataset Gabungan] Baris: {len(df_all)} | Kolom: {df_all.shape[1]}")
print(df_all.dtypes)
print(df_all['label'].value_counts().rename(index={0: 'Fakta (0)', 1: 'Hoaks (1)'}))
print(df_all.head())

counts_gabung = df_all['label'].value_counts().sort_index()
labels_gabung = ['Fakta (0)', 'Hoaks (1)']
warna = ['#2E86AB', '#E63946']

plt.figure(figsize=(7, 5))
bars = plt.bar(labels_gabung, counts_gabung.values, color=warna, width=0.55)

for bar in bars:
    tinggi = bar.get_height()
    persen = (tinggi / len(df_all)) * 100
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        tinggi + (max(counts_gabung.values) * 0.015),
        f"{tinggi:,}\n({persen:.1f}%)",
        ha='center', va='bottom', fontsize=10, fontweight='bold'
    )

plt.title(f"Distribusi Label Dataset Saat Digabung\n(Total: {len(df_all):,} baris)", fontsize=12, fontweight='bold', pad=15)
plt.xlabel("Label Berita")
plt.ylabel("Jumlah Data")
plt.ylim(0, max(counts_gabung.values) * 1.18)
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(folder_plot, 'distribusi_gabung.png'), dpi=150)
# plt.show()

# PENANGANAN MISSING VALUES DAN DUPLIKASI DATA (BERDASARKAN JUDUL)
print("\n[Penanganan Missing Values & Duplikat]")
missing_before = df_all[['title', 'fulltext']].isnull().sum()
print("Missing Values sebelum dihapus:")
print(missing_before)

total_sebelum_clean = len(df_all)
df_all = df_all.dropna(subset=['title', 'fulltext'])
df_all = df_all[df_all['fulltext'].astype(str).str.strip().str.len() > 10].reset_index(drop=True)
print(f"Dibuang (Kosong / <= 10 karakter) : {total_sebelum_clean - len(df_all)} baris")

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

print(f"Dibuang (Konflik label judul)     : {num_konflik} baris")
print(f"Dibuang (Judul duplikat persis)   : {sebelum_dedup - len(df_all)} baris")
print(f"Total bersih setelah dedup judul  : {len(df_all)} baris")
print(df_all['label'].value_counts().rename(index={0: 'Fakta (0)', 1: 'Hoaks (1)'}))

print("\n[Distribusi Label Setelah Hapus Missing Values & Duplikat Judul]")
print(df_all['label'].value_counts().rename(index={0: 'Fakta (0)', 1: 'Hoaks (1)'}))

# FILTER TOPIK POLITIK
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

print(f"\n[Filter Topik Politik] Total: {len(df_all)} baris")
print(df_all['label'].value_counts().rename(index={0: 'Fakta (0)', 1: 'Hoaks (1)'}))
print(df_all[['title', 'politik', 'label']].head())

counts_politik = df_all['label'].value_counts().sort_index()
labels_politik = ['Fakta (0)', 'Hoaks (1)']

plt.figure(figsize=(7, 5))
bars = plt.bar(labels_politik, counts_politik.values, color=warna, width=0.55)

for bar in bars:
    tinggi = bar.get_height()
    persen = (tinggi / len(df_all)) * 100
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        tinggi + (max(counts_politik.values) * 0.015),
        f"{tinggi:,}\n({persen:.1f}%)",
        ha='center', va='bottom', fontsize=10, fontweight='bold'
    )

plt.title(f"Distribusi Label Setelah Filter Topik Politik\n(Total: {len(df_all):,} baris)", fontsize=12, fontweight='bold', pad=15)
plt.xlabel("Label Berita")
plt.ylabel("Jumlah Data")
plt.ylim(0, max(counts_politik.values) * 1.18)
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(folder_plot, 'distribusi_politik.png'), dpi=150)

# PREPROCESSING TEKS & NLTK STOPWORDS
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
        
    # fulltext = fulltext.lower() # komen untuk v2
    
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
    # fulltext = re.sub(r'\d+', '', fulltext)  # komen untuk v2
    fulltext = re.sub(r'[^\w\s]', '', fulltext)
    
    tokens = fulltext.split()
    tokens = [word for word in tokens if word not in stopwords_cleaned]
    return " ".join(tokens)

df_all['clean_text'] = df_all['fulltext'].apply(clean_text)
df_all = df_all[df_all['clean_text'].str.strip() != ''].reset_index(drop=True)


# STATISTIK KATA SETELAH PREPROCESSING
print("\n[Statistik Kata Setelah Preprocessing]")
panjang_sebelum = df_all['fulltext'].astype(str).str.split().str.len()
panjang_sesudah = df_all['clean_text'].astype(str).str.split().str.len()
# Keseluruhan dataset
print(f"Semua Data     | Mean: {panjang_sesudah.mean():.1f} | Median: {panjang_sesudah.median():.0f} | Min: {panjang_sesudah.min()} | Max: {panjang_sesudah.max()}")
# Per kelas (Fakta vs Hoaks)
for label_val, label_nama in [(0, 'Fakta (0)'), (1, 'Hoaks (1)')]:
    mask = df_all['label'] == label_val
    p_sblm = panjang_sebelum[mask]
    p_ssdh = panjang_sesudah[mask]
    print(f"{label_nama:<14} | Mean: {p_ssdh.mean():.1f} (sebelum: {p_sblm.mean():.1f}) | Median: {p_ssdh.median():.0f} | Min: {p_ssdh.min()} | Max: {p_ssdh.max()}")


# Mengambil 3 sampel Fakta (0) dan 3 sampel Hoaks (1)
df_fakta = df_all[df_all['label'] == 0].sample(n=3, random_state=SEED)
df_hoaks = df_all[df_all['label'] == 1].sample(n=3, random_state=SEED)
# Gabungkan sampel untuk ditampilkan
df_sampel_berimbang = pd.concat([df_fakta, df_hoaks])

print("\n[Komparasi Preprocessing: 3 Fakta & 3 Hoaks]")
for idx, row in df_sampel_berimbang.iterrows():
    label_nama = "Fakta (0)" if row['label'] == 0 else "Hoaks (1)"
    print(f"\n[Index {idx} | {label_nama}]")
    print(f"SEBELUM : {str(row['fulltext'])[:400]}...")
    print(f"SESUDAH : {str(row['clean_text'])[:400]}...")

# simpan dataframe df_all ke file CSV
df_all[['clean_text', 'label']].to_csv(
    os.path.join(folder_out, f"hoax_dataset_prepared_{VERSION}.csv"),
    index=False,
    sep=";",
    quoting=csv.QUOTE_ALL
)