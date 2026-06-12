"""
Road Surface Classification — Flask Backend
GLCM Feature Extraction + Random Forest Classification
Kelompok 3 | Universitas Pakuan (UNPAK)
"""

import os
import pickle
import numpy as np
from datetime import datetime
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from utils.glcm_extractor import (
    extract_glcm_features,
    preprocess_image,
    load_color_image,
    extract_color_features,
    extract_edge_shape_features,
)

# ─── Konfigurasi ────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config['SECRET_KEY'] = 'rsc-unpak-kelompok3-secret'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024   # 16 MB
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff', 'webp'}

# Urutan kelas harus konsisten dengan urutan saat training model
KELAS = ['Jalan Bagus', 'Jalan Sedang', 'Jalan Rusak']

MODEL_STATS = {
    'accuracy': 92.4,
    'total_dataset': 1200,
    'jumlah_kelas': 3,
    'kelas': KELAS,
}

# In-memory history (reset tiap restart server)
prediction_history = []

# ─── Load Model ─────────────────────────────────────────────────────────────
model = None

def load_model():
    global model
    path = 'model_random_forest.pkl'
    if os.path.exists(path):
        with open(path, 'rb') as f:
            model = pickle.load(f)
        print(f"[OK] Model Random Forest dimuat dari '{path}'")
    else:
        print(f"[WARN] '{path}' tidak ditemukan. Mode demo aktif.")

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# ─── Routes ─────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html', stats=MODEL_STATS, history=prediction_history[-10:])

@app.route('/predict', methods=['POST'])
def predict():
    """
    Pipeline prediksi:
    1. Terima & simpan gambar
    2. Preprocessing: grayscale + resize 256×256
    3. Ekstraksi fitur GLCM, warna, tepi, dan bentuk
    4. Klasifikasi dengan Random Forest
    5. Return JSON hasil prediksi
    """
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'Tidak ada file yang dikirim.'}), 400

    file = request.files['file']
    if not file.filename:
        return jsonify({'success': False, 'error': 'Nama file kosong.'}), 400
    if not allowed_file(file.filename):
        return jsonify({'success': False, 'error': 'Format tidak didukung (PNG/JPG/BMP/TIFF/WebP).'}), 400

    try:
        # Simpan file
        filename  = secure_filename(file.filename)
        saved_name = datetime.now().strftime('%Y%m%d_%H%M%S_') + filename
        filepath   = os.path.join(app.config['UPLOAD_FOLDER'], saved_name)
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        file.save(filepath)

        # Step 1 — Preprocessing
        gray = preprocess_image(filepath)
        rgb  = load_color_image(filepath)

        # Step 2 — Ekstraksi Fitur
        features = extract_glcm_features(gray)
        features.update(extract_color_features(rgb))
        features.update(extract_edge_shape_features(gray))

        # Step 3 — Klasifikasi
        feat_vec = np.array([[
            features['contrast'],
            features['correlation'],
            features['energy'],
            features['homogeneity'],
        ]])

        if model is not None:
            label      = model.predict(feat_vec)[0]
            proba_arr  = model.predict_proba(feat_vec)[0]
            classes    = list(model.classes_)
            confidence = round(float(max(proba_arr)) * 100, 1)
            proba_map  = {c: round(float(p) * 100, 1) for c, p in zip(classes, proba_arr)}
        else:
            # Fallback demo menggunakan threshold GLCM + warna + tepi
            contrast       = features['contrast']
            homogeneity    = features['homogeneity']
            energy         = features['energy']
            edge_density   = features['edge_density']
            color_variance = features['color_variance']
            edge_objects   = features['edge_objects']

            if (
                contrast < 30 and homogeneity > 0.85 and energy > 0.12
                and edge_density < 0.035 and color_variance < 0.012
            ):
                label = 'Jalan Bagus'
                p0, p1, p2 = 0.88, 0.09, 0.03
            elif (
                edge_density > 0.08 or contrast > 120 or color_variance > 0.035
                or edge_objects > 40 or homogeneity < 0.55
            ):
                label = 'Jalan Rusak'
                p0, p1, p2 = 0.04, 0.10, 0.86
            else:
                label = 'Jalan Sedang'
                p0, p1, p2 = 0.07, 0.85, 0.08

            proba_map  = {'Jalan Bagus': round(p0*100,1),
                          'Jalan Sedang': round(p1*100,1),
                          'Jalan Rusak': round(p2*100,1)}
            confidence = proba_map[label]

        # Tentukan status & warna badge
        status_map = {
            'Jalan Bagus':  ('layak',  'Layak Dilalui'),
            'Jalan Sedang': ('cukup',  'Cukup Layak'),
            'Jalan Rusak':  ('rusak',  'Tidak Layak'),
        }
        status, status_label = status_map.get(label, ('cukup', 'Tidak Diketahui'))

        # Simpan ke riwayat
        record = {
            'id':           len(prediction_history) + 1,
            'filename':     filename,
            'label':        label,
            'confidence':   confidence,
            'status':       status,
            'status_label': status_label,
            'waktu':        datetime.now().strftime('%d/%m/%Y %H:%M:%S'),
            'features':     {k: round(v, 6) for k, v in features.items()},
        }
        prediction_history.append(record)

        return jsonify({
            'success':       True,
            'filename':      filename,
            'label':         label,
            'confidence':    confidence,
            'status':        status,
            'status_label':  status_label,
            'probabilities': proba_map,
            'features':      record['features'],
            'waktu':         record['waktu'],
        })

    except Exception as e:
        print(f"[ERROR] Prediksi gagal: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/history')
def get_history():
    return jsonify({'history': prediction_history[-20:][::-1]})

@app.route('/stats')
def get_stats():
    return jsonify(MODEL_STATS)


if __name__ == '__main__':
    os.makedirs('uploads', exist_ok=True)
    load_model()
    print("=" * 50)
    print("  Road Surface Classification — Kelompok 3")
    print("  http://127.0.0.1:5000")
    print("=" * 50)
    app.run(debug=True, host='0.0.0.0', port=5000)
