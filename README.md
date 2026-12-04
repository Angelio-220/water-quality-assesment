# Water Quality Assessment System

Aplikasi web berbasis **Machine Learning** untuk memprediksi kategori kelayakan air minum berdasarkan sembilan parameter kualitas air, dikembangkan sebagai proyek akademik dengan metodologi **CRISP-DM** dan antarmuka **Streamlit**.

> **Disclaimer:** Sistem ini merupakan alat prediksi awal (*preliminary screening*) berbasis pola statistik dari *Water Potability Dataset* (Kaggle). Hasil prediksi **bukan** merupakan pengukuran langsung, **bukan** sertifikasi keamanan air minum, dan **tidak menggantikan** pemeriksaan laboratorium resmi maupun standar regulasi yang berlaku.

---

## Ringkasan Proyek

* **Permasalahan:** *Supervised Learning - Binary Classification* (`Potability`: `0` = Tidak Layak, `1` = Layak berdasarkan label dataset).
* **Dataset:** [Water Potability Dataset - Kaggle (Aditya Kadiwal)](https://www.kaggle.com/datasets/adityakadiwal/water-potability) (`3.276` baris, `9` fitur numerik, `1` target).
* **Eksperimen Model:** *Benchmark* objektif terhadap **11 kandidat algoritma** (Logistic Regression, Gaussian Naive Bayes, KNN, SVM, MLP Classifier, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, XGBoost, dan LightGBM) dalam satu Jupyter Notebook bebas *data leakage*.
* **Aplikasi Web:** Streamlit (3 halaman: Beranda, Penilaian Kualitas Air, dan Informasi Parameter) tanpa akun, database, maupun backend API terpisah.
* **Deployment:** Streamlit Community Cloud.

---

## Struktur Repositori

```text
water-quality-assessment/
├── app.py
├── requirements.txt
├── requirements-dev.txt
├── README.md
├── DESIGN.md
├── .gitignore
├── .streamlit/
│   └── config.toml
├── docs/
│   ├── ProjectPlaning.md
│   ├── PRD Water.md
│   ├── TDD Water.md
│   └── Experiment_Log.md
├── data/
│   └── water_potability.csv
├── jurnal/
│   └── (4 referensi PDF)
├── notebooks/
│   └── Water_Quality_Assessment_CRISP_DM.ipynb
├── models/
│   ├── best_model.joblib
│   └── model_metadata.json
└── tests/
    └── test_app.py
```

---

## Dokumentasi Proyek

* **Rencana Proyek & Business Understanding:** [docs/ProjectPlaning.md](docs/ProjectPlaning.md)
* **Product Requirements Document (PRD):** [docs/PRD Water.md](docs/PRD%20Water.md)
* **Technical Design Document (TDD):** [docs/TDD Water.md](docs/TDD%20Water.md)
* **Log Eksperimen & Optimasi Model:** [docs/Experiment_Log.md](docs/Experiment_Log.md)

---

## Panduan Instalasi & Menjalankan Secara Lokal

Proyek ini menggunakan **Python 3.13** dengan **`uv`** untuk manajemen *virtual environment* dan instalasi paket.

### 1. Buat dan Aktifkan Virtual Environment

**Windows (PowerShell):**
```powershell
uv venv .venv --python 3.13
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
uv venv .venv --python 3.13
source .venv/bin/activate
```

### 2. Instal Dependensi

Untuk menjalankan eksperimen notebook dan aplikasi lengkap:
```bash
uv pip install -r requirements-dev.txt
```

Untuk menjalankan aplikasi Streamlit saja (runtime minimal):
```bash
uv pip install -r requirements.txt
```

### 3. Menjalankan Notebook Eksperimen CRISP-DM

```bash
jupyter notebook notebooks/Water_Quality_Assessment_CRISP_DM.ipynb
```

Jalankan seluruh sel secara berurutan (*Restart & Run All*) untuk mereproduksi EDA, *benchmark* 11 kandidat model, evaluasi *testing set*, serta mengekspor `models/best_model.joblib` dan `models/model_metadata.json`.

### 4. Menjalankan Aplikasi Streamlit

```bash
streamlit run app.py
```

---

## Parameter Kualitas Air yang Digunakan

| No. | Kolom Dataset | Label UI | Satuan | Validasi Fisik Dasar |
| --- | --- | --- | --- | --- |
| 1 | `ph` | pH | Skala pH | `0.0 ≤ nilai ≤ 14.0` |
| 2 | `Hardness` | Hardness | mg/L | `nilai ≥ 0` |
| 3 | `Solids` | Solids (TDS) | ppm (mg/L) | `nilai ≥ 0` |
| 4 | `Chloramines` | Chloramines | ppm (mg/L) | `nilai ≥ 0` |
| 5 | `Sulfate` | Sulfate | mg/L | `nilai ≥ 0` |
| 6 | `Conductivity` | Conductivity | μS/cm | `nilai ≥ 0` |
| 7 | `Organic_carbon` | Organic Carbon | ppm (mg/L) | `nilai ≥ 0` |
| 8 | `Trihalomethanes` | Trihalomethanes | μg/L | `nilai ≥ 0` |
| 9 | `Turbidity` | Turbidity | NTU | `nilai ≥ 0` |

---

## Ringkasan Model Terpilih

* **Model Final:** `Extra Trees CORE5+KNN+Poly2 (Tuned)` (`models/best_model.joblib`, ~2,30 MB, murni `scikit-learn`)
* **Pipeline:** `ColumnTransformer` (5 fitur sinyal signifikan hasil uji Levene/KS pada `X_train`: `Sulfate`, `ph`, `Hardness`, `Chloramines`, `Solids`) -> `PowerTransformer` -> `KNNImputer(n_neighbors=11)` -> `PolynomialFeatures(degree=2)` -> `ExtraTreesClassifier`
* **Threshold Keputusan (OOF `X_train`):** `0,45`
* **Evaluasi `X_test` (656 sampel):** `ROC-AUC = 0,7179`, `PR-AUC = 0,6485`, `Brier = 0,2034`, `Accuracy = 68,29%`, `Macro F1 = 0,6228`, `Precision kelas 1 = 67,39%`, `Recall kelas 0 = 88,75%` (`FP = 45` dari 400)
* **Evaluasi Data Lengkap `X_test` (`ph` & `Sulfate` terisi, 422 sampel):** `ROC-AUC = 0,7661`, `Accuracy = 70,38%`, `Precision kelas 1 = 72,16%`, `Recall kelas 0 = 89,37%`

---

## Menjalankan Pengujian Otomatis

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Status Pengembangan

- [x] Finalisasi dokumen perencanaan (Project Plan, PRD, TDD v1.1)
- [x] Setup struktur proyek dan daftar dependensi
- [x] Eksperimen CRISP-DM & *benchmark* 11 kandidat model di notebook
- [x] Ekspor `models/best_model.joblib` dan `models/model_metadata.json`
- [x] Implementasi penuh aplikasi Streamlit (`app.py`) dan penguncian `requirements.txt`
- [x] Pengujian lokal otomatis (`pytest` + `AppTest`) & verifikasi runtime
- [ ] Deployment ke Streamlit Community Cloud
