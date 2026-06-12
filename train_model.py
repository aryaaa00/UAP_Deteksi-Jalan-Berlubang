import argparse
import os
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from utils.glcm_extractor import (
    preprocess_image,
    load_color_image,
    extract_glcm_features,
    extract_color_features,
    extract_edge_shape_features,
)

MODEL_PATH = 'model_random_forest.pkl'
CLASS_NAMES = ['Jalan Bagus', 'Jalan Sedang', 'Jalan Rusak']


def resolve_dataset_dir(root_dir: str) -> str:
    """Pilih folder dataset yang benar berdasarkan struktur proyek."""
    dataset_dir = os.path.join(root_dir, 'dataset')
    if os.path.isdir(dataset_dir):
        return dataset_dir
    return root_dir


def extract_features(image_path: str, extended: bool = False) -> np.ndarray:
    gray = preprocess_image(image_path)
    glcm = extract_glcm_features(gray)

    if not extended:
        return np.array([
            glcm['contrast'],
            glcm['correlation'],
            glcm['energy'],
            glcm['homogeneity'],
        ], dtype=np.float32)

    rgb = load_color_image(image_path)
    color = extract_color_features(rgb)
    edge = extract_edge_shape_features(gray)

    return np.array([
        glcm['contrast'],
        glcm['correlation'],
        glcm['energy'],
        glcm['homogeneity'],
        color['mean_r'],
        color['mean_g'],
        color['mean_b'],
        color['color_variance'],
        edge['edge_density'],
        edge['edge_objects'],
    ], dtype=np.float32)


def load_dataset(root_dir: str, extended: bool = False):
    x_list = []
    y_list = []

    for label in CLASS_NAMES:
        class_dir = os.path.join(root_dir, label)
        if not os.path.isdir(class_dir):
            raise FileNotFoundError(f"Folder dataset tidak ditemukan: {class_dir}")

        for filename in sorted(os.listdir(class_dir)):
            if not filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp')):
                continue
            path = os.path.join(class_dir, filename)
            try:
                features = extract_features(path, extended=extended)
                x_list.append(features)
                y_list.append(label)
            except Exception as exc:
                print(f"[WARN] Gagal memproses {path}: {exc}")

    return np.vstack(x_list), np.array(y_list)


def main():
    parser = argparse.ArgumentParser(description='Train Random Forest model for road surface classification.')
    parser.add_argument('--root', default='.', help='Folder root dataset atau folder dataset di root proyek')
    parser.add_argument('--extended', action='store_true', help='Gunakan fitur tambahan warna/tepi saat ekstraksi')
    args = parser.parse_args()

    dataset_root = resolve_dataset_dir(args.root)
    print(f'Memuat dataset dari: {dataset_root}')
    x, y = load_dataset(dataset_root, extended=args.extended)
    print(f'Total gambar: {len(y)}')
    counts = {k: int((y == k).sum()) for k in CLASS_NAMES}
    print('Distribusi kelas:', counts)
    missing = [k for k, v in counts.items() if v == 0]
    if missing:
        raise ValueError(
            f"Dataset tidak lengkap: tidak ada gambar untuk kelas {missing}. "
            "Tambahkan setidaknya 1 gambar per kelas agar model dapat dilatih semua kelas."
        )

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=42
    )

    print('Melatih model Random Forest...')
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
        class_weight='balanced'
    )
    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)
    print('Akurasi test:', accuracy_score(y_test, y_pred))
    print('Laporan klasifikasi:')
    print(classification_report(
        y_test,
        y_pred,
        labels=[label for label in CLASS_NAMES if counts[label] > 0],
        target_names=[label for label in CLASS_NAMES if counts[label] > 0],
        zero_division=0,
    ))

    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
    print(f'Model tersimpan di: {MODEL_PATH}')

    if hasattr(model, 'feature_importances_'):
        print('Feature importances:')
        for idx, importance in enumerate(model.feature_importances_):
            print(f'  F{idx}: {importance:.4f}')


if __name__ == '__main__':
    main()
