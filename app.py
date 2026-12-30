import os
import re
import json
import time
import hashlib
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import nltk
from nltk.corpus import stopwords
from datetime import datetime

MODEL_VERSION = "v2"
# pada V2 tahapan cleaning text melakukan case folding dan penghapusan angka
# harap komen pada bagian case folding dan penghapusan angka di bawah

# Path file sesuai struktur direktori Anda
FOLDER_MODELS = "models"
FOLDER_OUT = "outputs"
FOLDER_LOGS = os.path.join(FOLDER_OUT, "logs")

MODEL_PATH = os.path.join(FOLDER_MODELS, f"best_model_{MODEL_VERSION}.joblib")
VECTORIZER_PATH = os.path.join(FOLDER_MODELS, f"tfidf_vectorizer_{MODEL_VERSION}.joblib")
CONFIG_PATH = os.path.join(FOLDER_MODELS, f"model_config_{MODEL_VERSION}.json")
LABEL_MAP = os.path.join(FOLDER_MODELS, f"label_map.json")
LOG_PATH = os.path.join(FOLDER_LOGS, "logs_prediksi.csv")

# Stopwords & Preprocessing (sama persis dengan preprocessing.py Anda)
@st.cache_resource
def load_stopwords():
    try:
        stop_words = set(stopwords.words("indonesian"))
    except LookupError:
        nltk.download("stopwords")
        stop_words = set(stopwords.words("indonesian"))

    kata_penting = {
        'tidak', 'bukan', 'tak', 'belum', 'tanpa',
        'mengapa', 'kenapa', 'apakah', 'siapa', 'kapan', 'dimana',
        'ini', 'itu', 'tersebut', 'inilah', 'itulah',
        'pasti', 'mungkin', 'jelas', 'tentu', 'justru', 'harus',
        'mereka', 'kami', 'kita', 'anda', 'orang',
        'sekarang', 'kemarin', 'besok', 'kemudian', 'akhirnya', 'benar'
    }
    return stop_words - kata_penting

stopwords_cleaned = load_stopwords()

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
    # fulltext = re.sub(r'\d+', '', fulltext) # komen untuk v2
    fulltext = re.sub(r'[^\w\s]', '', fulltext)

    tokens = fulltext.split()
    tokens = [word for word in tokens if word not in stopwords_cleaned]
    return " ".join(tokens)

# Muat model, vectorizer, dan konfigurasi
@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)
    return model, vectorizer, config

# Prediksi kelas dan skor keyakinan
def predict_with_score(model, X_vec):
    pred = int(model.predict(X_vec)[0])
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_vec)[0]
        return pred, float(probs[pred]), float(probs[1])
    if hasattr(model, "decision_function"):
        prob_hoaks = float(1 / (1 + np.exp(-float(model.decision_function(X_vec)[0]))))
        return pred, (prob_hoaks if pred == 1 else 1.0 - prob_hoaks), prob_hoaks
    return pred, 1.0, float(pred)

# Simpan log anonim ke outputs/logs/logs_prediksi.csv
def save_log(entry: dict):
    os.makedirs(FOLDER_LOGS, exist_ok=True)
    pd.DataFrame([entry]).to_csv(LOG_PATH, mode="a", header=not os.path.exists(LOG_PATH), index=False)

# Perbarui log dengan umpan balik user
def update_feedback(text_hash: str, timestamp: str, status: str, koreksi: str, catatan: str):
    if not os.path.exists(LOG_PATH):
        return
    df_log = pd.read_csv(LOG_PATH)
    mask = (df_log["text_hash"] == text_hash) & (df_log["timestamp"] == timestamp)
    df_log.loc[mask, ["feedback_status", "koreksi_label", "catatan_user"]] = [status, koreksi, catatan]
    df_log.to_csv(LOG_PATH, index=False)

# Konfigurasi halaman & gaya tampilan
st.set_page_config(page_title="Pemeriksa Berita Politik", layout="centered")
st.markdown("""
    <style>
    .kotak-fakta { background: #f0f9f4; border-left: 5px solid #2e7d32; padding: 14px 18px; border-radius: 4px; margin-bottom: 10px; }
    .kotak-hoaks { background: #fdf2f2; border-left: 5px solid #c62828; padding: 14px 18px; border-radius: 4px; margin-bottom: 10px; }
    .judul-fakta { color: #1b5e20; font-size: 20px; font-weight: 600; margin: 0 0 6px 0; }
    .judul-hoaks { color: #b71c1c; font-size: 20px; font-weight: 600; margin: 0 0 6px 0; }
    .isi-hasil { color: #333; font-size: 14px; margin: 0; line-height: 1.5; }
    </style>
""", unsafe_allow_html=True)

# --- Antarmuka Utama ---
st.title("Pemeriksa Berita Politik")
st.caption("Alat bantu untuk memperkirakan apakah sebuah berita politik cenderung Fakta atau Hoaks.")

try:
    model, vectorizer, config = load_artifacts()
    st.caption(f"**Versi Model:** {config.get('model_version')} | **Metode:** {type(model).__name__}")
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.info("Pastikan file best_model_v1.joblib dan tfidf_vectorizer.joblib ada di folder models/.")
    st.stop()


input_teks = st.text_area(
    "Masukkan teks atau narasi berita politik:",
    height=170,
    placeholder="Tempelkan paragraf berita atau pesan yang ingin diperiksa di sini..."
)
tombol_prediksi = st.button("Periksa Berita", type="primary")

st.session_state.setdefault("last_result", None)
st.session_state.setdefault("feedback_sent", False)

if tombol_prediksi:
    teks_strip = input_teks.strip()
    if not teks_strip:
        st.warning("Teks tidak boleh kosong.")
    elif len(teks_strip.split()) < 5:
        st.warning("Teks terlalu pendek. Masukkan minimal 5 kata agar dapat dianalisis.")
    else:
        start = time.perf_counter()
        teks_bersih = clean_text(teks_strip)

        if not teks_bersih:
            st.warning("Setelah pembersihan kata umum, tidak ada kata penting yang tersisa.")
        else:
            X_vec = vectorizer.transform([teks_bersih])
            pred, score, prob_hoaks = predict_with_score(model, X_vec)

            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            label_str = "Hoaks" if pred == 1 else "Fakta"
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            text_hash = hashlib.sha256(teks_strip.encode("utf-8")).hexdigest()[:10]

            save_log({
                "timestamp": timestamp,
                "model_version": config.get("model_version", "v1"),
                "model_name": config.get("model_name", type(model).__name__),
                "text_hash": text_hash,
                "jumlah_kata": len(teks_strip.split()),
                "prediksi": label_str,
                "prob_hoaks": round(prob_hoaks, 4),
                "confidence": round(score, 4),
                "latency_ms": elapsed_ms,
                "feedback_status": "Belum ada",
                "koreksi_label": "-",
                "catatan_user": "-"
            })

            st.session_state.last_result = {
                "label": label_str, "pred": pred, "score": score,
                "latency_ms": elapsed_ms, "text_hash": text_hash,
                "timestamp": timestamp, "teks_bersih": teks_bersih
            }
            st.session_state.feedback_sent = False

# --- Tampilkan Hasil ---
if st.session_state.last_result:
    res = st.session_state.last_result
    st.subheader("Hasil Pemeriksaan")

    if res["pred"] == 1:
        st.markdown(f"""
            <div class="kotak-hoaks">
                <p class="judul-hoaks">Hasil: Cenderung HOAKS ({res['score']*100:.1f}%)</p>
                <p class="isi-hasil">Gaya bahasa dan kata pada teks lebih mirip pola narasi hoaks. Cek kembali ke media resmi.</p>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
            <div class="kotak-fakta">
                <p class="judul-fakta">Hasil: Cenderung FAKTA ({res['score']*100:.1f}%)</p>
                <p class="isi-hasil">Gaya bahasa dan kata pada teks lebih mirip pola berita resmi. Tetap bandingkan dengan sumber terpercaya.</p>
            </div>
        """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    c1.metric("Tingkat Keyakinan", f"{res['score']*100:.1f}%")
    c2.metric("Waktu Analisis", f"{res['latency_ms']} ms")

    with st.expander("Lihat teks setelah dibersihkan (detail teknis)"):
        st.write(res["teks_bersih"])

    # Umpan balik pengguna
    st.markdown("### Umpan Balik")
    if not st.session_state.feedback_sent:
        fb = st.radio("Apakah hasil prediksi ini sudah sesuai?", ["Benar", "Salah"], horizontal=True)
        catatan = st.text_input("Catatan singkat (opsional):", placeholder="Contoh: sebenarnya ini kutipan berita resmi")
        if st.button("Kirim Umpan Balik"):
            koreksi = res["label"] if fb == "Benar" else ("Fakta" if res["label"] == "Hoaks" else "Hoaks")
            update_feedback(res["text_hash"], res["timestamp"], fb, koreksi, catatan or "-")
            st.session_state.feedback_sent = True
            st.success("Umpan balik berhasil disimpan.")
    else:
        st.info("Umpan balik untuk teks ini sudah tersimpan.")

# Riwayat log anonim
st.divider()
with st.expander("Riwayat Pemeriksaan (Anonim)"):
    if os.path.exists(LOG_PATH):
        st.dataframe(pd.read_csv(LOG_PATH).tail(20), use_container_width=True)
    else:
        st.write("Belum ada riwayat pemeriksaan.")
