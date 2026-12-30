import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import sparse
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

# KONFIGURASI & MUAT DATASET BERSIH
SEED = 42
MODEL_VERSION = "v2"
folder_models, folder_out = "models", "outputs"
folder_plot = os.path.join(folder_out, "plot")
os.makedirs(folder_models, exist_ok=True)
os.makedirs(folder_out, exist_ok=True)
os.makedirs(folder_plot, exist_ok=True)

df_all = pd.read_csv(os.path.join(folder_out, "hoax_dataset_prepared_v2.csv"), sep=";")
df_all["clean_text"] = df_all["clean_text"].astype(str)

# PEMBAGIAN DATASET (TRAIN, VAL, TEST SPLIT) SEED & INDEKS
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

print(f"\n[Split Data] Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

df_split_dist = pd.DataFrame({
    'Train (70%)': y_train.value_counts(),
    'Validation (15%)': y_val.value_counts(),
    'Test (15%)': y_test.value_counts()
}).rename(index={0: 'Fakta (0)', 1: 'Hoaks (1)'})
df_split_dist.loc['Total'] = df_split_dist.sum()

print("\n[Distribusi Label Pada Setiap Split]")
print(df_split_dist)

# SIMPAN INDEKS SPLIT KE outputs/
split_indices = {
    'seed': SEED,
    'train_indices': idx_train.tolist(),
    'val_indices': idx_val.tolist(),
    'test_indices': idx_test.tolist()
}
with open(os.path.join(folder_out, 'split_indices.json'), 'w') as f:
    json.dump(split_indices, f)
print(f"\n[INFO] Indeks Split & Seed ({SEED}) telah disimpan di '{folder_out}/split_indices.json'")


tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))

# Fit HANYA pada data Train untuk mencegah Data Leakage
X_train_tfidf = tfidf.fit_transform(X_train)
X_val_tfidf = tfidf.transform(X_val)
X_test_tfidf = tfidf.transform(X_test)

feature_names = np.array(tfidf.get_feature_names_out())
print(f"\n[TF-IDF] Train: {X_train_tfidf.shape} | Val: {X_val_tfidf.shape} | Test: {X_test_tfidf.shape}")
print(f"Total Vocabulary: {len(feature_names)}")
print("Contoh 15 Fitur Kata/N-gram pertama :", feature_names[:15])

# Tampilkan Matriks TF-IDF Sampel Pertama Data Train
df_sample_tfidf = pd.DataFrame(
    X_train_tfidf[0].T.todense(), 
    index=feature_names, 
    columns=["Nilai_TFIDF"]
).sort_values(by="Nilai_TFIDF", ascending=False)

print("\n[Top 10 Fitur Dokumen Train Pertama]")
print(df_sample_tfidf.head(10))

# Simpan Vectorizer ke models/
joblib.dump(tfidf, os.path.join(folder_models, f'tfidf_vectorizer_{MODEL_VERSION}.joblib'))
print(f"\n[INFO] Vectorizer berhasil disimpan ke folder '{folder_models}/'")

# Simpan Matriks TF-IDF & Label ke outputs/
sparse.save_npz(os.path.join(folder_out, 'X_train_tfidf.npz'), X_train_tfidf)
sparse.save_npz(os.path.join(folder_out, 'X_val_tfidf.npz'), X_val_tfidf)
sparse.save_npz(os.path.join(folder_out, 'X_test_tfidf.npz'), X_test_tfidf)
np.save(os.path.join(folder_out, 'y_train.npy'), y_train.values)
np.save(os.path.join(folder_out, 'y_val.npy'), y_val.values)
np.save(os.path.join(folder_out, 'y_test.npy'), y_test.values)
print(f"[INFO] Matriks TF-IDF & label berhasil disimpan ke folder '{folder_out}/'")

def hitung_metrik(y_true, y_pred):
    return {
        "Accuracy":  accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall":    recall_score(y_true, y_pred, zero_division=0),
        "F1_Hoaks":  f1_score(y_true, y_pred, zero_division=0),
        "Macro_F1":  f1_score(y_true, y_pred, average="macro", zero_division=0)
    }

# DEFINISI KANDIDAT MODEL & PELATIHAN
kandidat_config = [
    ("LogisticRegression", f"LogisticRegression (C={c})", LogisticRegression(alpha=1/c, max_iter=1000, random_state=SEED, class_weight="balanced"))
    for c in [0.1, 1.0, 10.0]
] + [
    ("SVM", f"SVM LinearSVC (C={c})", CalibratedClassifierCV(LinearSVC(C=c, random_state=SEED, class_weight="balanced"), cv=3))
    for c in [0.1, 0.5, 1.0]
]

hasil_val, model_terlatih = [], {}
for keluarga, nama, model in kandidat_config:
    model.fit(X_train_tfidf, y_train)
    model_terlatih[nama] = model
    hasil_val.append({"Model": nama, "Keluarga": keluarga, **hitung_metrik(y_val, model.predict(X_val_tfidf))})

df_val = pd.DataFrame(hasil_val).sort_values(by="Macro_F1", ascending=False).reset_index(drop=True)
df_val.drop(columns=["Keluarga"]).to_csv(os.path.join(folder_out, f"hasil_evaluasi_{MODEL_VERSION}.csv"), index=False)

print("\n[Perbandingan Validation]")
print(df_val.drop(columns=["Keluarga"]).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# Ambil model terbaik dari masing-masing keluarga & pemenang utama
best_lr_name  = df_val[df_val["Keluarga"] == "LogisticRegression"].iloc[0]["Model"]
best_svm_name = df_val[df_val["Keluarga"] == "SVM"].iloc[0]["Model"]
nama_terbaik  = df_val.loc[0, "Model"]
model_terbaik = model_terlatih[nama_terbaik]
print(f"\n[Model Terpilih: {nama_terbaik}]")

print(f"\n[Classification Report - {best_lr_name}]")
print(classification_report(y_test, model_terlatih[best_lr_name].predict(X_test_tfidf), target_names=["Fakta (0)", "Hoaks (1)"]))

print(f"\n[Classification Report - {best_svm_name}]")
print(classification_report(y_test, model_terlatih[best_svm_name].predict(X_test_tfidf), target_names=["Fakta (0)", "Hoaks (1)"]))

# VISUALISASI: 1 BAR CHART + 2 CONFUSION MATRIX (TRAIN & TEST)
sns.set_theme(style="whitegrid")

# Bar Chart Perbandingan Metrik (Test)
metrik_cols = ["Accuracy", "Precision", "Recall", "F1_Hoaks", "Macro_F1"]
labels_x    = ["Accuracy", "Precision\n(Hoaks)", "Recall\n(Hoaks)", "F1-Score\n(Hoaks)", "Macro-F1"]
m_lr  = hitung_metrik(y_test, model_terlatih[best_lr_name].predict(X_test_tfidf))
m_svm = hitung_metrik(y_test, model_terlatih[best_svm_name].predict(X_test_tfidf))

x, width = np.arange(len(labels_x)), 0.36
fig, ax = plt.subplots(figsize=(9, 5))
b1 = ax.bar(x - width/2, [m_lr[k] for k in metrik_cols],  width, label=best_lr_name,  color="#4C72B0")
b2 = ax.bar(x + width/2, [m_svm[k] for k in metrik_cols], width, label=best_svm_name, color="#55A868")
ax.bar_label(b1, fmt="%.4f", padding=3, fontsize=12)
ax.bar_label(b2, fmt="%.4f", padding=3, fontsize=12)
ax.set(xticks=x, xticklabels=labels_x, ylim=(0.75, 1.04), ylabel="Skor (0.0 – 1.0)",
       title="Perbandingan Metrik Evaluasi (Data Test): LR vs. SVM")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(folder_plot, f"perbandingan_metrik_test_{MODEL_VERSION}.png"), dpi=200)
plt.close()

# Confusion Matrix per Model (Train & Test)
def simpan_cm(model, nama, cmap, filename):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, X_d, y_d, title in [(axes[0], X_train_tfidf, y_train, "Train"), (axes[1], X_test_tfidf, y_test, "Test")]:
        cm = confusion_matrix(y_d, model.predict(X_d))
        pct = cm / cm.sum(axis=1, keepdims=True) * 100
        annot = [[f"{v}\n({p:.1f}%)" for v, p in zip(rv, rp)] for rv, rp in zip(cm, pct)]
        sns.heatmap(cm, annot=annot, fmt="", cmap=cmap, cbar=False, ax=ax, annot_kws={"size": 22, "weight": "bold"},
                    xticklabels=["Fakta (0)", "Hoaks (1)"], yticklabels=["Fakta (0)", "Hoaks (1)"])
        ax.set(title=f"Data {title} ({len(y_d)} sampel)", xlabel="Prediksi", ylabel="Aktual")
    plt.suptitle(f"Confusion Matrix — {nama}", fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(folder_plot, filename), dpi=200, bbox_inches="tight")
    plt.close()

simpan_cm(model_terlatih[best_lr_name],  best_lr_name,  "Blues",  f"cm_logistic_regression_{MODEL_VERSION}.png")
simpan_cm(model_terlatih[best_svm_name], best_svm_name, "Greens", f"cm_svm_{MODEL_VERSION}.png")

# SIMPAN MODEL, LABEL MAP, & CONFIG
label_map = {"0": "Fakta", "1": "Hoaks"}
joblib.dump(model_terbaik, os.path.join(folder_models, f"best_model_{MODEL_VERSION}.joblib"))
# with open(os.path.join(folder_models, "label_map.json"), "w", encoding="utf-8") as f:
#     json.dump(label_map, f, indent=4, ensure_ascii=False)

# Ambil otomatis parameter TF-IDF yang berbeda dari default
default_params = TfidfVectorizer().get_params()
tfidf_params = {
    k: list(v) if isinstance(v, tuple) else v
    for k, v in tfidf.get_params().items()
    if v != default_params.get(k) and isinstance(v, (int, float, str, bool, list, tuple, type(None)))
}

model_config = {
    "model_version": MODEL_VERSION,
    "model_name": nama_terbaik,
    "seed": SEED,
    "tfidf_config": tfidf_params,
    "label_map": label_map
}
with open(os.path.join(folder_models, f"model_config_{MODEL_VERSION}.json"), "w", encoding="utf-8") as f:
    json.dump(model_config, f, indent=4, ensure_ascii=False)

print(f"\n[SELESAI] Model disimpan di '{folder_models}/', grafik & evaluasi di '{folder_out}/'")
