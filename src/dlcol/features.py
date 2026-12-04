"""Nhóm 1 — khai thác đặc trưng THỦ CÔNG cho ảnh khoang miệng.

Ba hướng đặc trưng (mục "Khai thác đặc trưng thủ công" của báo cáo) + kết hợp:

    hsv       Histogram HSV 3 chiều (Swain & Ballard) — tổn thương khác màu niêm mạc lành
              (mảng trắng của bạch sản, mảng đỏ của hồng sản). Chuẩn hoá L1.
    lab       Moment màu trên Lab (Stricker & Orengo) — 9 số: trung bình, độ lệch chuẩn,
              căn bậc ba của moment bậc 3 cho từng kênh L*, a*, b*. Dùng Lab thay vì Hue vì
              trung bình Hue bị sai với màu đỏ (hue quấn vòng quanh 0°/180°).
    hog       HOG (Dalal & Triggs) trên ảnh xám — mô tả bề mặt (sần, loét) và đường viền.
    combined  Nối cả ba vector trên.

Đặc trưng màu chỉ tính trên VÙNG ẢNH THẬT (bỏ viền đen do letterbox), để tỉ lệ khung hình của
máy chụp không lọt vào histogram. HOG tính trên toàn ảnh 224×224 (giống đầu vào của CNN).

OpenCV 5 đã bỏ ``cv2.HOGDescriptor`` nên HOG được cài đặt bằng NumPy ở đây (gradient [-1, 0, 1],
hướng không dấu 0–180°, nội suy tuyến tính giữa 2 bin hướng, chuẩn hoá khối L2-Hys).
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import PROJECT_ROOT

BASE_FEATURES = ("hsv", "lab", "hog")
FEATURE_SETS = {
    "hsv": ("hsv",),
    "lab": ("lab",),
    "hog": ("hog",),
    "combined": ("hsv", "lab", "hog"),
}


# ----------------------------------------------------------------------------- đọc ảnh
def read_rgb(path: str | Path) -> np.ndarray:
    """Đọc ảnh RGB uint8 (hỗ trợ đường dẫn Unicode trên Windows)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"Không đọc được ảnh {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_model_image(path: str | Path, size: int) -> np.ndarray:
    """Ảnh đã tiền xử lý (letterbox vuông) -> size×size RGB uint8, thu nhỏ bằng INTER_AREA
    (tương đương ``tf.image.resize(method='area')`` ở pipeline học sâu)."""
    image = read_rgb(path)
    if image.shape[0] != size or image.shape[1] != size:
        interp = cv2.INTER_AREA if image.shape[0] > size else cv2.INTER_CUBIC
        image = cv2.resize(image, (size, size), interpolation=interp)
    return image


def content_mask(height: int, width: int, size: int, margin: int = 1) -> np.ndarray:
    """Mặt nạ vùng ảnh thật trong ảnh letterbox size×size (cùng công thức với
    ``preprocessing.letterbox``); ``margin`` px ở mép bị bỏ để tránh điểm ảnh pha viền đen."""
    scale = size / max(height, width)
    h, w = max(1, round(height * scale)), max(1, round(width * scale))
    top, left = (size - h) // 2, (size - w) // 2
    mask = np.zeros((size, size), np.uint8)
    mask[top + margin:max(top + h - margin, top + margin + 1),
         left + margin:max(left + w - margin, left + margin + 1)] = 255
    return mask


# ----------------------------------------------------------------------------- đặc trưng
def hsv_histogram(rgb: np.ndarray, mask: np.ndarray | None, bins=(16, 4, 4)) -> np.ndarray:
    """Histogram 3 chiều H×S×V (OpenCV: H ∈ [0, 180), S, V ∈ [0, 256)), chuẩn hoá tổng = 1."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], mask, list(bins), [0, 180, 0, 256, 0, 256]).ravel()
    return (hist / max(float(hist.sum()), 1.0)).astype(np.float32)


def lab_moments(rgb: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """9 moment màu Lab: [mean L, a, b | std L, a, b | cbrt(moment bậc 3) L, a, b]."""
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)  # L ∈ [0,100], a,b ≈ [-127,127]
    pixels = lab[mask > 0] if mask is not None else lab.reshape(-1, 3)
    mean = pixels.mean(0)
    centered = pixels - mean
    std = np.sqrt((centered ** 2).mean(0))
    skew = np.cbrt((centered ** 3).mean(0))
    return np.concatenate([mean, std, skew]).astype(np.float32)


def hog_cell_histograms(gray: np.ndarray, cell: int = 16, bins: int = 9) -> np.ndarray:
    """Histogram hướng gradient của từng ô: mảng (số_ô_dọc, số_ô_ngang, bins)."""
    g = gray.astype(np.float32)
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    magnitude = np.hypot(gx, gy)
    angle = np.rad2deg(np.arctan2(gy, gx)) % 180.0           # hướng không dấu

    n_cy, n_cx = g.shape[0] // cell, g.shape[1] // cell
    magnitude = magnitude[:n_cy * cell, :n_cx * cell]
    angle = angle[:n_cy * cell, :n_cx * cell]

    # Nội suy tuyến tính giữa 2 bin hướng kề nhau (tâm bin tại (i + 0.5) × 180/bins).
    position = angle / (180.0 / bins) - 0.5
    low = np.floor(position).astype(np.int64)
    frac = position - low
    low_bin, high_bin = low % bins, (low + 1) % bins
    cell_y = (np.arange(n_cy * cell) // cell)[:, None]
    cell_x = (np.arange(n_cx * cell) // cell)[None, :]
    cell_index = (cell_y * n_cx + cell_x) * bins
    size = n_cy * n_cx * bins
    hist = (np.bincount((cell_index + low_bin).ravel(), (magnitude * (1 - frac)).ravel(), size)
            + np.bincount((cell_index + high_bin).ravel(), (magnitude * frac).ravel(), size))
    return hist.reshape(n_cy, n_cx, bins)


def hog_features(gray: np.ndarray, cell: int = 16, block: int = 2, bins: int = 9,
                 clip: float = 0.2, eps: float = 1e-6) -> np.ndarray:
    """HOG kiểu Dalal–Triggs. 224×224, cell 16, block 2, 9 bin -> 13×13×(2×2×9) = 6.084 chiều."""
    hist = hog_cell_histograms(gray, cell, bins)
    n_cy, n_cx = hist.shape[:2]
    blocks = np.lib.stride_tricks.sliding_window_view(hist, (block, block), axis=(0, 1))
    blocks = blocks.reshape(n_cy - block + 1, n_cx - block + 1, -1)
    blocks = blocks / np.sqrt((blocks ** 2).sum(-1, keepdims=True) + eps ** 2)   # L2
    blocks = np.minimum(blocks, clip)                                            # -Hys: cắt 0.2
    blocks = blocks / np.sqrt((blocks ** 2).sum(-1, keepdims=True) + eps ** 2)  # chuẩn hoá lại
    return blocks.ravel().astype(np.float32)


def extract_features(rgb: np.ndarray, mask: np.ndarray | None, params: dict) -> dict[str, np.ndarray]:
    """Mọi đặc trưng cơ sở của MỘT ảnh RGB uint8 đã ở kích thước ``params['img_size']``.

    Dùng lại được cho demo (Gradio): letterbox ảnh mới -> resize -> ``content_mask`` -> hàm này.
    """
    hog = params["hog"]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return {
        "hsv": hsv_histogram(rgb, mask, params["hsv_bins"]),
        "lab": lab_moments(rgb, mask),
        "hog": hog_features(gray, hog["cell"], hog["block"], hog["bins"]),
    }


def feature_params(exp_cfg: dict) -> dict:
    """Tham số đặc trưng từ configs/experiments.yaml (đồng thời là khoá của file cache)."""
    hc = exp_cfg["handcrafted"]
    return {"img_size": int(exp_cfg["train"]["img_size"]),
            "hsv_bins": [int(b) for b in hc["hsv_bins"]],
            "hog": {k: int(v) for k, v in hc["hog"].items()}}


# ----------------------------------------------------------------------------- cache
def _cache_path(cache_dir: Path, params: dict) -> Path:
    digest = hashlib.md5(json.dumps(params, sort_keys=True).encode()).hexdigest()[:10]
    return Path(cache_dir) / f"handcrafted_{params['img_size']}px_{digest}.npz"


def load_features(df: pd.DataFrame, params: dict, cache_dir: Path, workers: int = 8,
                  log=print) -> dict[str, np.ndarray]:
    """Đặc trưng cơ sở cho mọi dòng của ``df`` (cột processed_path, width, height), theo đúng thứ tự.

    Đặc trưng không phụ thuộc cách chia tập nên được tính một lần cho mỗi ảnh và lưu vào
    ``cache_dir`` (npz); lần sau chỉ tính thêm ảnh còn thiếu.
    """
    path = _cache_path(cache_dir, params)
    store: dict[str, dict[str, np.ndarray]] = {}
    if path.is_file():
        with np.load(path, allow_pickle=False) as z:
            for i, key in enumerate(z["keys"].tolist()):
                store[key] = {kind: z[kind][i] for kind in BASE_FEATURES}

    rows = df.drop_duplicates("processed_path")
    missing = rows[~rows["processed_path"].isin(store)]
    if len(missing):
        size = params["img_size"]
        log(f"  Trích đặc trưng thủ công cho {len(missing)} ảnh (cache: {path.name}) ...")

        def work(row):
            image = load_model_image(PROJECT_ROOT / row.processed_path, size)
            mask = content_mask(int(row.height), int(row.width), size)
            return row.processed_path, extract_features(image, mask, params)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for key, feats in pool.map(work, missing.itertuples()):
                store[key] = feats
        path.parent.mkdir(parents=True, exist_ok=True)
        keys = sorted(store)
        np.savez_compressed(path, keys=np.array(keys),
                            **{kind: np.stack([store[k][kind] for k in keys]) for kind in BASE_FEATURES})

    return {kind: np.stack([store[p][kind] for p in df["processed_path"]]) for kind in BASE_FEATURES}


def feature_matrix(base: dict[str, np.ndarray], feature_set: str) -> np.ndarray:
    """Ghép các đặc trưng cơ sở theo ``FEATURE_SETS[feature_set]``."""
    return np.concatenate([base[kind] for kind in FEATURE_SETS[feature_set]], axis=1).astype(np.float32)
