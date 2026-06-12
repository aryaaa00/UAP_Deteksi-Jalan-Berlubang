# Road Surface Classification
**Kelompok 3** — Klasifikasi Kondisi Jalan Menggunakan GLCM + Random Forest

---

## Cara Menjalankan

### 1. Install Dependensi
```bash
pip install -r requirements.txt
```

### 2. Jalankan Aplikasi
```bash
python app.py
```

### 3. Jalankan Aplikasi Train Model
```bash
python train_model.py --root .
```

### 4. Buka Browser
```
http://127.0.0.1:5000
```

---

## Struktur Proyek
```
road_surface_classification/
├── app.py                      # Flask backend utama
├── requirements.txt            # Dependensi Python
├── model_random_forest.pkl     # ← Letakkan model di sini
├── uploads/                    # Folder file upload sementara
├── utils/
│   ├── __init__.py
│   └── glcm_extractor.py       # Modul ekstraksi fitur GLCM
├── templates/
│   └── index.html              # Template halaman utama
└── static/
    ├── css/style.css           # Stylesheet utama
    └── js/main.js              # JavaScript frontend
```

Kelas output yang diharapkan:
- `Jalan Bagus`
- `Jalan Sedang`
- `Jalan Rusak`

## Teknologi
- **Backend**: Python Flask
- **Feature Extraction**: GLCM (scikit-image)
- **Classifier**: Random Forest (scikit-learn)
- **Frontend**: HTML5 + CSS3 + Vanilla JavaScript
