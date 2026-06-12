"""
utils/glcm_extractor.py
Modul ekstraksi fitur tekstur menggunakan Gray Level Co-occurrence Matrix (GLCM).

GLCM menggambarkan distribusi pasangan intensitas piksel yang berdekatan dalam gambar.
Dari matriks GLCM, diekstrak 4 fitur Haralick utama:
  - Contrast    : Ukuran variasi intensitas antara piksel berdekatan
  - Correlation : Ukuran ketergantungan linier antar piksel
  - Energy      : Keseragaman distribusi intensitas (ASM = Angular Second Moment)
  - Homogeneity : Kedekatan distribusi terhadap diagonal GLCM

Referensi: Haralick et al. (1973) — "Textural Features for Image Classification"
"""

import numpy as np
from PIL import Image
from skimage.color import rgb2hsv
from skimage.feature import graycomatrix, graycoprops, canny
from skimage.measure import label, regionprops


# ─── Konstanta ──────────────────────────────────────────────────────────────
TARGET_SIZE = (256, 256)     # Ukuran standar sebelum ekstraksi fitur
GLCM_DISTANCES = [1]         # Jarak antar piksel (1 = piksel bersebelahan)
GLCM_ANGLES = [0, np.pi/4, np.pi/2, 3*np.pi/4]  # 4 arah: 0°, 45°, 90°, 135°
GLCM_LEVELS = 256            # Jumlah level gray (8-bit image)


def load_image(image_path: str) -> Image.Image:
    """
    Buka gambar dan standarize ukuran menjadi TARGET_SIZE.

    Args:
        image_path (str): Path file gambar

    Returns:
        Image.Image: Gambar RGB berukuran TARGET_SIZE
    """
    img = Image.open(image_path)
    if img.mode != 'RGB':
        img = img.convert('RGB')
    return img.resize(TARGET_SIZE, Image.LANCZOS)


def preprocess_image(image_path: str) -> np.ndarray:
    """
    Preprocessing gambar sebelum ekstraksi fitur:
    1. Buka gambar
    2. Konversi ke grayscale (mode 'L')

    Args:
        image_path (str): Path file gambar

    Returns:
        np.ndarray: Array 2D grayscale berukuran (256, 256), dtype uint8
    """
    img = load_image(image_path)
    gray = img.convert('L')
    return np.array(gray, dtype=np.uint8)


def load_color_image(image_path: str) -> np.ndarray:
    """
    Baca gambar RGB yang sudah distandarisasi ukuran.

    Args:
        image_path (str): Path file gambar

    Returns:
        np.ndarray: Array RGB berukuran (256, 256, 3)
    """
    img = load_image(image_path)
    return np.array(img, dtype=np.uint8)


def extract_color_features(rgb_image: np.ndarray) -> dict:
    """
    Ekstrak fitur warna dari gambar RGB.
    """
    arr = rgb_image.astype(np.float32) / 255.0
    means = arr.mean(axis=(0, 1))
    stds = arr.std(axis=(0, 1))
    hsv = rgb2hsv(arr)

    return {
        'mean_r': float(means[0]),
        'mean_g': float(means[1]),
        'mean_b': float(means[2]),
        'std_r': float(stds[0]),
        'std_g': float(stds[1]),
        'std_b': float(stds[2]),
        'color_variance': float(np.var(arr, axis=(0, 1)).mean()),
        'saturation': float(hsv[:, :, 1].mean()),
        'brightness': float(hsv[:, :, 2].mean())
    }


def extract_edge_shape_features(gray_image: np.ndarray) -> dict:
    """
    Ekstrak fitur tepi dan bentuk dari gambar grayscale.
    """
    normalized = gray_image.astype(np.float32) / 255.0
    edges = canny(normalized, sigma=1.0)
    edge_density = float(edges.mean())
    labeled = label(edges, connectivity=2)
    props = regionprops(labeled)
    strong_regions = [p for p in props if p.area >= 10]

    return {
        'edge_density': edge_density,
        'edge_objects': float(len(strong_regions)),
        'edge_mean_area': float(np.mean([p.area for p in strong_regions])) if strong_regions else 0.0,
        'edge_eccentricity': float(np.mean([p.eccentricity for p in strong_regions])) if strong_regions else 0.0,
    }


def extract_glcm_features(gray_image: np.ndarray) -> dict:
    """
    Ekstraksi fitur tekstur dari gambar grayscale menggunakan GLCM.

    Proses:
    1. Hitung GLCM dari gray_image (4 arah, jarak 1)
    2. Ekstrak properti: contrast, correlation, energy, homogeneity
    3. Rata-ratakan nilai dari semua sudut

    Args:
        gray_image (np.ndarray): Array grayscale 2D, dtype uint8

    Returns:
        dict: Dictionary berisi 4 nilai fitur GLCM
    """
    # Hitung Gray Level Co-occurrence Matrix
    # Shape hasil: (levels, levels, len(distances), len(angles))
    glcm = graycomatrix(
        gray_image,
        distances=GLCM_DISTANCES,
        angles=GLCM_ANGLES,
        levels=GLCM_LEVELS,
        symmetric=True,   # Simetriskan matriks (P[i,j] = P[j,i])
        normed=True        # Normalisasi agar jumlah = 1
    )

    # Ekstrak properti dari GLCM (masing-masing: array shape [1, 4] → 1 dist × 4 angles)
    contrast     = graycoprops(glcm, 'contrast').mean()
    correlation  = graycoprops(glcm, 'correlation').mean()
    energy       = graycoprops(glcm, 'energy').mean()
    homogeneity  = graycoprops(glcm, 'homogeneity').mean()

    return {
        'contrast':    float(contrast),
        'correlation': float(correlation),
        'energy':      float(energy),
        'homogeneity': float(homogeneity)
    }


def get_feature_vector(image_path: str) -> np.ndarray:
    """
    Fungsi helper: baca gambar → preprocessing → ekstraksi fitur → return vector.
    Cocok digunakan langsung untuk inferensi model.

    Args:
        image_path (str): Path file gambar

    Returns:
        np.ndarray: Array 1D berisi [contrast, correlation, energy, homogeneity]
    """
    gray = preprocess_image(image_path)
    features = extract_glcm_features(gray)
    return np.array([[
        features['contrast'],
        features['correlation'],
        features['energy'],
        features['homogeneity']
    ]])
