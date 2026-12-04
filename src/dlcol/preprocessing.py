"""Tiền xử lý ảnh lâm sàng khoang miệng — giữ nguyên đặc trưng vùng tổn thương.

Đặc trưng chẩn đoán của tổn thương niêm mạc miệng nằm ở MÀU (mảng trắng của bạch sản,
mảng đỏ của hồng sản, vùng loét), KẾT CẤU bề mặt (sần, nứt, sùi) và HÌNH DẠNG/BỜ tổn thương.
Vì vậy pipeline chỉ làm các bước "trung tính":

    1. Đọc ảnh đúng hướng (EXIF orientation), ảnh RGBA -> ghép lên nền đen, đưa về RGB 8-bit.
    2. Letterbox: thu/phóng GIỮ TỈ LỆ rồi đệm viền đen thành ảnh vuông — không cắt (không mất
       tổn thương ở rìa ảnh), không kéo giãn (không méo hình dạng tổn thương).
       Thu nhỏ dùng INTER_AREA (chống răng cưa, giữ kết cấu), phóng to dùng INTER_CUBIC.
    3. (Tuỳ chọn, mặc định tắt) CLAHE nhẹ CHỈ trên kênh L của không gian LAB: cân bằng độ sáng
       giữa các máy ảnh mà không đổi sắc độ (kênh a*, b* giữ nguyên).
    4. Lưu PNG (nén không mất dữ liệu) — tránh nén JPEG lần hai và lấy mẫu con màu 4:2:0
       làm nhoè biên mảng đỏ/trắng.

KHÔNG dùng: chuyển ảnh xám, cân bằng histogram trên từng kênh RGB, cân bằng trắng tự động
(gray-world), lọc khử nhiễu/làm mịn, center-crop — các bước này làm thay đổi màu hoặc xoá
kết cấu/vùng tổn thương. Chuẩn hoá giá trị pixel ([0,1] hoặc theo backbone) để ở bước nạp dữ liệu.
"""

from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from . import PROJECT_ROOT


def read_image_rgb(path: str | Path, background: tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
    """Đọc ảnh thành mảng RGB uint8 đúng hướng; kênh alpha được ghép lên nền ``background``."""
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
            image = image.convert("RGBA")
            canvas = Image.new("RGB", image.size, background)
            canvas.paste(image, mask=image.getchannel("A"))
            image = canvas
        return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()


def letterbox(image: np.ndarray, size: int, pad_value: int = 0) -> tuple[np.ndarray, dict]:
    """Đưa ảnh về size×size, giữ tỉ lệ, đệm viền. Trả về (ảnh, thông tin vùng nội dung)."""
    h, w = image.shape[:2]
    scale = size / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)
    out = np.full((size, size, 3), pad_value, dtype=np.uint8)
    top, left = (size - new_h) // 2, (size - new_w) // 2
    out[top:top + new_h, left:left + new_w] = resized
    return out, {"scale": scale, "top": top, "left": left, "h": new_h, "w": new_w}


def clahe_l_channel(image: np.ndarray, clip: float = 1.5, grid: int = 8) -> np.ndarray:
    """CLAHE trên kênh L (LAB) — sắc độ a*/b* giữ nguyên, chỉ cân bằng độ sáng cục bộ."""
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def preprocess_image(path: str | Path, cfg: dict) -> tuple[np.ndarray, dict]:
    """Áp dụng toàn bộ pipeline lên một file. ``cfg`` = mục ``preprocess`` của configs/data.yaml."""
    image = read_image_rgb(path)
    out, box = letterbox(image, cfg["size"], cfg.get("pad_value", 0))
    if cfg.get("clahe", False):
        region = out[box["top"]:box["top"] + box["h"], box["left"]:box["left"] + box["w"]]
        out[box["top"]:box["top"] + box["h"], box["left"]:box["left"] + box["w"]] = clahe_l_channel(
            region, cfg.get("clahe_clip", 1.5), cfg.get("clahe_grid", 8))
    return out, box


def content_region(image: np.ndarray, box: dict) -> np.ndarray:
    """Cắt bỏ viền đệm, chỉ giữ vùng ảnh thật."""
    return image[box["top"]:box["top"] + box["h"], box["left"]:box["left"] + box["w"]]


def image_quality(image: np.ndarray) -> dict:
    """Chỉ số chất lượng/màu của ảnh RGB uint8 (đo ở cạnh dài 512 để so sánh công bằng)."""
    h, w = image.shape[:2]
    scale = 512 / max(h, w)
    if scale < 1:
        image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    lightness = lab[..., 0] * 100 / 255
    a_star, b_star = lab[..., 1] - 128, lab[..., 2] - 128
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return {
        "brightness_L": float(lightness.mean()),
        "contrast_L": float(lightness.std()),
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "a_star": float(a_star.mean()),     # > 0: thiên đỏ
        "b_star": float(b_star.mean()),     # > 0: thiên vàng
        "overexposed_pct": float((gray >= 250).mean() * 100),
    }


def color_difference(original: np.ndarray, processed_content: np.ndarray) -> dict:
    """So sánh màu giữa ảnh gốc và vùng nội dung sau xử lý (đưa về cùng kích thước).

    Trả về ΔE*ab trung bình (CIE76) và độ lệch trung bình của a*, b*. ΔE < 2.3 ≈ mắt
    người khó nhận ra khác biệt (JND).
    """
    ref = cv2.resize(original, processed_content.shape[1::-1], interpolation=cv2.INTER_AREA)
    lab_ref = cv2.cvtColor(ref, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_new = cv2.cvtColor(processed_content, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_ref[..., 0] *= 100 / 255
    lab_new[..., 0] *= 100 / 255
    diff = lab_new - lab_ref
    return {
        "deltaE_mean": float(np.sqrt((diff ** 2).sum(-1)).mean()),
        "delta_a_mean": float(diff[..., 1].mean()),
        "delta_b_mean": float(diff[..., 2].mean()),
    }


def processed_name(filename: str) -> str:
    """``Ca 2.jpg`` -> ``Ca 2_jpg.png`` (tránh trùng tên khi cùng ca có cả .jpg và .png)."""
    path = Path(filename)
    return f"{path.stem}_{path.suffix.lower().lstrip('.')}.png"


def _save_png(image: np.ndarray, target: Path) -> None:
    ok, buffer = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise IOError(f"Không ghi được {target}")
    buffer.tofile(str(target))   # hỗ trợ đường dẫn Unicode trên Windows


def run_preprocess(manifest: pd.DataFrame, processed_dir: Path, cfg: dict,
                   overwrite: bool = False, workers: int = 8) -> pd.DataFrame:
    """Tiền xử lý mọi ảnh trong manifest -> processed_dir/<split>/<nhãn>/<tên>.png.

    Ghi processed_dir/manifest.csv (manifest + cột ``processed_path``, ``pad_frac``).
    Ảnh đã có sẵn được bỏ qua trừ khi ``overwrite=True``.
    """
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    # Cấu hình khác lần chạy trước -> bắt buộc xử lý lại để không lẫn ảnh cũ.
    stamp = processed_dir / "preprocess_config.json"
    current = json.dumps(cfg, sort_keys=True)
    if not stamp.is_file() or stamp.read_text(encoding="utf-8") != current:
        overwrite = True
    if overwrite:
        for split in manifest["split"].unique():
            shutil.rmtree(processed_dir / split, ignore_errors=True)
    df = manifest.copy()
    df["processed_path"] = [
        (processed_dir / r.split / r.label / processed_name(r.filename)).relative_to(PROJECT_ROOT).as_posix()
        for r in df.itertuples()
    ]

    def work(row) -> float:
        target = PROJECT_ROOT / row.processed_path
        size = cfg["size"]
        if target.is_file() and not overwrite:
            h, w = row.height, row.width
            s = size / max(h, w)
            return 1 - (round(h * s) * round(w * s)) / size ** 2
        target.parent.mkdir(parents=True, exist_ok=True)
        image, box = preprocess_image(PROJECT_ROOT / row.source_path, cfg)
        _save_png(image, target)
        return 1 - (box["h"] * box["w"]) / size ** 2

    with ThreadPoolExecutor(max_workers=workers) as pool:
        df["pad_frac"] = list(pool.map(work, df.itertuples()))
    df.to_csv(processed_dir / "manifest.csv", index=False, encoding="utf-8")
    stamp.write_text(current, encoding="utf-8")
    return df
