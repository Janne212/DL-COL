"""Tăng cường dữ liệu "an toàn cho tổn thương" + nạp dữ liệu bằng tf.data.

Chỉ áp dụng cho tập TRAIN, sinh ngẫu nhiên mỗi epoch (on-the-fly) — val/test giữ nguyên để
đánh giá trung thực. Các phép biến đổi được chọn để KHÔNG làm mất đặc trưng tổn thương:

    Dùng (biên độ nhỏ)                    | Lý do an toàn
    --------------------------------------|-----------------------------------------------
    Lật ngang                             | Khoang miệng gần đối xứng trái–phải; hình dạng,
                                          | màu, kết cấu tổn thương giữ nguyên.
    Xoay ±15°, dịch ±5%, zoom ±10%        | Mô phỏng góc chụp khác nhau; biên độ nhỏ nên tổn
                                          | thương ở rìa vẫn nằm trong khung; viền đệm màu đen
                                          | (không phản chiếu -> không nhân bản tổn thương).
    Độ sáng ±10%, tương phản ±10%         | Mô phỏng khác biệt đèn/máy ảnh; KHÔNG đổi hue.

    KHÔNG dùng                            | Vì sao
    --------------------------------------|-----------------------------------------------
    Đổi hue / saturation, ảnh xám         | Màu đỏ (hồng sản), trắng (bạch sản) là đặc trưng
                                          | chẩn đoán.
    Blur / nhiễu mạnh, JPEG nén mạnh      | Xoá kết cấu bề mặt (sần, sùi, nứt).
    Cutout / random erasing, crop mạnh    | Có thể xoá hoặc cắt mất chính vùng tổn thương
                                          | -> ảnh mang nhãn OPMD/OC nhưng không còn tổn thương.
    Lật dọc, xoay lớn, biến dạng đàn hồi  | Tạo giải phẫu phi thực tế, méo hình dạng/bờ tổn thương.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import PROJECT_ROOT


def build_augmenter(cfg: dict, seed: int | None = None):
    """Tạo khối tăng cường Keras (chạy được trên CPU và GPU). Đầu vào float32 trong [0, 1]."""
    import keras
    from keras import layers

    steps = []
    if cfg.get("flip_horizontal", True):
        steps.append(layers.RandomFlip("horizontal", seed=seed))
    if cfg.get("rotation_deg", 0):
        steps.append(layers.RandomRotation(cfg["rotation_deg"] / 360, fill_mode="constant",
                                           fill_value=0.0, seed=seed))
    if cfg.get("zoom", 0):
        z = cfg["zoom"]
        steps.append(layers.RandomZoom((-z, z), fill_mode="constant", fill_value=0.0, seed=seed))
    if cfg.get("translate", 0):
        t = cfg["translate"]
        steps.append(layers.RandomTranslation(t, t, fill_mode="constant", fill_value=0.0, seed=seed))
    if cfg.get("brightness", 0):
        steps.append(layers.RandomBrightness(cfg["brightness"], value_range=(0.0, 1.0), seed=seed))
    if cfg.get("contrast", 0):
        steps.append(layers.RandomContrast(cfg["contrast"], value_range=(0.0, 1.0), seed=seed))
    return keras.Sequential(steps, name="lesion_safe_augmentation")


def class_weights(labels: pd.Series, classes: list[str]) -> dict[int, float]:
    """Trọng số lớp kiểu 'balanced' (n_mẫu / (n_lớp × n_mẫu_lớp)) cho ``model.fit(class_weight=...)``."""
    counts = labels.value_counts().reindex(classes, fill_value=0)
    total = counts.sum()
    return {i: float(total / (len(classes) * max(n, 1))) for i, n in enumerate(counts)}


def sampling_probabilities(counts: dict[str, int], mode: str = "sqrt") -> dict[str, float]:
    """Xác suất lấy mẫu mỗi lớp trong batch huấn luyện.

    - ``none``: theo tần suất gốc (Normal ~94%).
    - ``sqrt``: ∝ √n — giảm mất cân bằng nhưng không lặp lại ảnh hiếm quá nhiều (giảm overfit).
    - ``full``: các lớp bằng nhau.
    """
    n = np.array(list(counts.values()), dtype=float)
    w = {"none": n, "sqrt": np.sqrt(n), "full": np.ones_like(n)}[mode]
    w = w / w.sum()
    return dict(zip(counts, w.round(6)))


def _load_fn(size: int):
    import tensorflow as tf

    def load(path, label):
        image = tf.io.decode_png(tf.io.read_file(path), channels=3)
        # Ảnh đã letterbox vuông -> resize vuông không làm méo; antialias để giữ kết cấu khi thu nhỏ.
        image = tf.image.resize(image, (size, size), method="area", antialias=True)
        return tf.cast(image, tf.float32) / 255.0, label
    return load


def make_dataset(df: pd.DataFrame, classes: list[str], cfg: dict, batch_size: int = 32,
                 training: bool = False, seed: int = 42):
    """tf.data.Dataset từ manifest đã tiền xử lý (cột ``processed_path``, ``label``).

    training=True: cache ảnh đã giải mã -> lấy mẫu cân bằng theo ``cfg['balance']`` ->
    tăng cường on-the-fly -> batch. Trả về (dataset, steps_per_epoch).
    training=False: không xáo trộn, không tăng cường.
    """
    import tensorflow as tf

    autotune = tf.data.AUTOTUNE
    load = _load_fn(cfg["train_size"])
    index = {c: i for i, c in enumerate(classes)}
    paths = [str(PROJECT_ROOT / p) for p in df["processed_path"]]
    labels = df["label"].map(index).to_numpy(np.int32)

    if not training:
        ds = tf.data.Dataset.from_tensor_slices((paths, labels)).map(load, num_parallel_calls=autotune)
        return ds.cache().batch(batch_size).prefetch(autotune), math.ceil(len(df) / batch_size)

    per_class, counts = [], {}
    for c in classes:
        mask = df["label"].to_numpy() == c
        if not mask.any():
            continue
        counts[c] = int(mask.sum())
        sub = tf.data.Dataset.from_tensor_slices((np.array(paths)[mask], labels[mask]))
        sub = sub.map(load, num_parallel_calls=autotune).cache()
        per_class.append(sub.shuffle(counts[c], seed=seed, reshuffle_each_iteration=True).repeat())
    probs = sampling_probabilities(counts, cfg.get("balance", "sqrt"))
    ds = tf.data.Dataset.sample_from_datasets(per_class, weights=list(probs.values()), seed=seed)

    augmenter = build_augmenter(cfg, seed=seed)
    ds = ds.batch(batch_size, drop_remainder=True)
    ds = ds.map(lambda x, y: (tf.clip_by_value(augmenter(x, training=True), 0.0, 1.0), y),
                num_parallel_calls=autotune)
    return ds.prefetch(autotune), math.ceil(len(df) / batch_size)
