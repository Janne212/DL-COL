"""Lõi của demo: chọn mô hình tốt nhất trong checkpoints/ và chạy quy trình dự đoán từng bước.

Quy trình (trùng với lúc huấn luyện):
    1. Đọc ảnh, xoay đúng hướng EXIF                        (dlcol.preprocessing.read_image_rgb)
    2. Letterbox 512×512 — giữ tỉ lệ, đệm viền đen          (dlcol.preprocessing.preprocess_image)
    3. Thu nhỏ 224×224 (area + antialias) -> điểm ảnh [0,255] (giống augmentation.make_dataset)
    4. Trích đặc trưng: backbone CNN (hoặc HSV / Lab / HOG với mô hình thủ công)
    5. Phân loại: GAP -> Dense(3) -> Softmax                 -> xác suất Normal / OPMD / OC
    6. Giải thích: Grad-CAM của lớp dự đoán, chiếu ngược về ảnh gốc
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dlcol import PROJECT_ROOT, load_config  # noqa: E402
from dlcol.results import load_runs  # noqa: E402

# Bảng màu lấy từ slide thuyết trình.
PALETTE = {
    "navy": "#0B1F4B", "blue": "#1F5FBF", "sky": "#3A9BD9", "ice": "#8CCFFF",
    "bg": "#F2F6FB", "tint": "#E8F0FB", "line": "#E3E8EF", "ink": "#1F2937", "muted": "#6B7280",
}
# Thang tuần tự một hue (nhạt -> đậm) cho bản đồ đặc trưng và Grad-CAM.
RAMP = ["#F2F6FB", "#8CCFFF", "#3A9BD9", "#1F5FBF", "#0B1F4B"]

CLASS_INFO = {
    "Normal": {"vi": "Bình thường", "desc": "Niêm mạc khoang miệng bình thường, chưa thấy dấu hiệu tổn thương.",
               "advice": "Tiếp tục tự theo dõi và khám răng miệng định kỳ.", "level": "good"},
    "OPMD": {"vi": "Rối loạn tiềm ẩn ác tính", "desc": "Tổn thương có nguy cơ tiến triển thành ung thư "
             "(bạch sản, hồng sản, xơ hoá dưới niêm mạc...).",
             "advice": "Nên khám chuyên khoa để được đánh giá và theo dõi.", "level": "warning"},
    "OC": {"vi": "Nghi ung thư khoang miệng", "desc": "Hình ảnh có đặc điểm gợi ý ung thư khoang miệng.",
           "advice": "Cần khám chuyên khoa sớm để sinh thiết xác định.", "level": "critical"},
}


# ============================================================================ chọn mô hình
@dataclass
class RunInfo:
    model: str
    display: str
    group: str
    seed: int
    run_dir: Path
    config: dict
    metrics: dict
    leaderboard: pd.DataFrame
    reason: str
    rank_metric: str = "macro_f1"
    extra: dict = field(default_factory=dict)


def _leaderboard(runs: list[dict], metric: str, split: str) -> pd.DataFrame:
    rows = []
    for r in runs:
        m = r[split]
        rows.append({"model": r["model"], "display": r["display"], "group": r["group"], "seed": r["seed"],
                     "rank": m.get(metric), "macro_f1": m["macro_f1"], "accuracy": m["accuracy"],
                     "auc_macro": m.get("auc_macro"), "recall_OPMD": m.get("recall_OPMD"),
                     "recall_OC": m.get("recall_OC"), "lesion_sensitivity": m.get("lesion_sensitivity")})
    df = pd.DataFrame(rows)
    agg = df.groupby(["model", "display", "group"]).agg(
        n_seeds=("seed", "nunique"), rank_mean=("rank", "mean"), rank_std=("rank", "std"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
        accuracy_mean=("accuracy", "mean"), auc_macro_mean=("auc_macro", "mean"),
        recall_OPMD_mean=("recall_OPMD", "mean"), recall_OC_mean=("recall_OC", "mean"),
        lesion_sensitivity_mean=("lesion_sensitivity", "mean")).reset_index()
    return agg.sort_values(["rank_mean", "lesion_sensitivity_mean", "auc_macro_mean"],
                           ascending=False).reset_index(drop=True)


def select_best_run(checkpoints: Path, metric: str = "macro_f1", split: str = "test",
                    run: str | None = None) -> RunInfo:
    """Chọn mô hình có ``metric`` trung bình (qua các seed, trên ``split``) cao nhất; trong mô hình đó
    chọn seed có F1 macro trên tập VAL cao nhất (không dùng test để chọn seed). ``run`` = "model" hoặc
    "model/seed_42" để chỉ định thủ công."""
    checkpoints = Path(checkpoints)
    runs = [r for r in load_runs(checkpoints) if not r.get("quick") and (Path(r["run_dir"]) / "model.keras").is_file()]
    if not runs:
        raise FileNotFoundError(
            f"Không có lần chạy hoàn tất kèm model.keras trong {checkpoints / 'runs'}.\n"
            "Hãy chạy thực nghiệm trước: python scripts/run_experiments.py (xem INSTRUCTION_MODELS.md).")
    board = _leaderboard(runs, metric, split)
    if run:
        name, _, seed_part = run.replace("\\", "/").partition("/seed_")
        candidates = [r for r in runs if r["model"] == name and (not seed_part or r["seed"] == int(seed_part))]
        if not candidates:
            raise ValueError(f"Không tìm thấy lần chạy '{run}' trong {checkpoints / 'runs'}.")
        reason = "Chỉ định thủ công bằng --run."
    else:
        name = board.iloc[0]["model"]
        candidates = [r for r in runs if r["model"] == name]
        top = board.iloc[0]
        reason = (f"{metric} trung bình trên tập {split} cao nhất trong {len(board)} mô hình "
                  f"({top['rank_mean']:.3f} ± {0 if pd.isna(top['rank_std']) else top['rank_std']:.3f}, "
                  f"{int(top['n_seeds'])} seed); seed có F1 macro trên val cao nhất.")
    best = max(candidates, key=lambda r: (r["val"]["macro_f1"], r["val"].get("auc_macro") or 0))
    run_dir = Path(best["run_dir"])
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    return RunInfo(model=best["model"], display=best["display"], group=best["group"], seed=best["seed"],
                   run_dir=run_dir, config=config, metrics=best, leaderboard=board, reason=reason,
                   rank_metric=metric)


def example_images(info: RunInfo, per_class: int = 1) -> list[tuple[str, str]]:
    """Ảnh mẫu thuộc TẬP TEST của đúng seed đã chọn (mô hình chưa thấy khi huấn luyện), mỗi lớp
    lấy ảnh có xác suất lớp đúng cao nhất. Trả về [(đường dẫn ảnh gốc, nhãn thật)]."""
    path = info.run_dir / "predictions_test.csv"
    if not path.is_file():
        return []
    pred = pd.read_csv(path)
    out = []
    for label in ("Normal", "OPMD", "OC"):
        sub = pred[pred["label"] == label].sort_values("prob_true", ascending=False).head(per_class)
        out += [(str(PROJECT_ROOT / p), label) for p in sub["source_path"] if (PROJECT_ROOT / p).is_file()]
    return out


# ============================================================================ tiện ích ảnh
def _hex(c: str) -> np.ndarray:
    c = c.lstrip("#")
    return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float32)


def _lut(colors: list[str]) -> np.ndarray:
    stops = np.linspace(0, 255, len(colors))
    rgb = np.stack([_hex(c) for c in colors])
    x = np.arange(256)
    return np.stack([np.interp(x, stops, rgb[:, k]) for k in range(3)], 1).astype(np.uint8)


LUT = _lut(RAMP)


def colorize(values01: np.ndarray) -> np.ndarray:
    return LUT[np.clip(values01 * 255, 0, 255).astype(np.uint8)]


def fit_max_side(image: np.ndarray, max_side: int = 900) -> np.ndarray:
    h, w = image.shape[:2]
    s = max_side / max(h, w)
    return image if s >= 1 else cv2.resize(image, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def overlay_cam(image: np.ndarray, cam01: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Phủ Grad-CAM: vùng quan trọng được tô xanh (đậm dần theo mức độ) + đường viền trắng ở ngưỡng 0.5."""
    cam = cv2.resize(cam01.astype(np.float32), (image.shape[1], image.shape[0]), interpolation=cv2.INTER_CUBIC)
    cam = np.clip(cam, 0, 1)
    alpha = (0.08 + 0.62 * cam ** 1.3)[..., None]
    out = (image.astype(np.float32) * (1 - alpha) + colorize(cam).astype(np.float32) * alpha).astype(np.uint8)
    mask = (cam >= threshold).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    thickness = max(2, round(max(image.shape[:2]) / 300))
    cv2.drawContours(out, contours, -1, (255, 255, 255), thickness, lineType=cv2.LINE_AA)
    return out


def feature_grid(maps: np.ndarray, n: int = 8, cols: int = 4, tile: int = 96, gap: int = 4) -> np.ndarray:
    """Lưới ``n`` kênh có cấu trúc không gian rõ nhất (độ lệch chuẩn lớn nhất) của bản đồ đặc trưng."""
    order = np.argsort(maps.reshape(-1, maps.shape[-1]).std(0))[::-1][:n]
    rows = int(np.ceil(len(order) / cols))
    grid = np.full((rows * tile + (rows - 1) * gap, cols * tile + (cols - 1) * gap, 3), 255, np.uint8)
    for i, ch in enumerate(order):
        m = maps[..., ch].astype(np.float32)
        m = (m - m.min()) / (m.max() - m.min() + 1e-8)
        m = cv2.resize(m, (tile, tile), interpolation=cv2.INTER_CUBIC)
        r, c = divmod(i, cols)
        grid[r * (tile + gap):r * (tile + gap) + tile, c * (tile + gap):c * (tile + gap) + tile] = colorize(m)
    return grid


def hog_glyphs(gray: np.ndarray, cell: int, bins: int, scale: int = 2) -> np.ndarray:
    """Ảnh minh hoạ HOG: mỗi ô vẽ các vạch theo hướng CẠNH (vuông góc gradient), độ đậm ∝ độ lớn."""
    from dlcol.features import hog_cell_histograms

    hist = hog_cell_histograms(gray, cell, bins)
    hist = hist / (hist.max() + 1e-8)
    n_cy, n_cx = hist.shape[:2]
    size = cell * scale
    canvas = np.full((n_cy * size, n_cx * size, 3), _hex(PALETTE["navy"]).astype(np.uint8), np.uint8)
    for y in range(n_cy):
        for x in range(n_cx):
            cy, cx = y * size + size / 2, x * size + size / 2
            for b in range(bins):
                v = hist[y, x, b]
                if v < 0.05:
                    continue
                theta = np.deg2rad((b + 0.5) * 180 / bins + 90)     # hướng cạnh
                dx, dy = np.cos(theta) * size * 0.45, np.sin(theta) * size * 0.45
                color = tuple(int(255 * (0.25 + 0.75 * v)) for _ in range(3))
                cv2.line(canvas, (int(cx - dx), int(cy - dy)), (int(cx + dx), int(cy + dy)), color, 1, cv2.LINE_AA)
    return canvas


def color_feature_chart(rgb: np.ndarray, mask: np.ndarray, lab_values: np.ndarray) -> np.ndarray:
    """Biểu đồ phân bố Hue (mỗi cột tô đúng màu hue nó biểu diễn) + bảng 9 moment màu Lab."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue = hsv[..., 0][mask > 0]
    hist, _ = np.histogram(hue, bins=18, range=(0, 180))
    hist = hist / max(hist.sum(), 1)
    colors = [cv2.cvtColor(np.uint8([[[h * 10 + 5, 200, 220]]]), cv2.COLOR_HSV2RGB)[0, 0] / 255 for h in range(18)]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.6, 1]})
    ax.bar(np.arange(18) * 10 + 5, hist, width=8.6, color=colors)
    ax.set_xlabel("Hue (độ, thang OpenCV 0–180)", color=PALETTE["muted"], fontsize=9)
    ax.set_title("Phân bố màu (Hue) vùng ảnh thật", loc="left", fontsize=10, color=PALETTE["navy"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8, colors=PALETTE["muted"])
    ax2.axis("off")
    names = ["L*", "a*", "b*"]
    cell = [[f"{lab_values[i]:.1f}", f"{lab_values[3 + i]:.1f}", f"{lab_values[6 + i]:.1f}"] for i in range(3)]
    table = ax2.table(cellText=cell, rowLabels=names, colLabels=["TB", "Độ lệch", "Bậc 3"], loc="center")
    table.scale(1, 1.5)
    table.set_fontsize(9)
    ax2.set_title("9 moment màu Lab", loc="left", fontsize=10, color=PALETTE["navy"])
    fig.tight_layout()
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return image


# ============================================================================ bộ dự đoán
class Predictor:
    """Nạp mô hình của ``RunInfo`` một lần; ``predict(path)`` trả về mọi kết quả trung gian."""

    def __init__(self, info: RunInfo):
        import keras

        import dlcol.models as M  # đăng ký hàm loss / lớp tuỳ biến trước khi load_model

        self.keras = keras
        self.M = M
        self.info = info
        self.cfg = load_config()
        self.classes = list(self.cfg["classes"])
        self.spec = M.model_spec(info.model)
        self.img_size = int(info.config.get("input", {}).get("img_size")
                            or info.config["experiment_config"]["train"]["img_size"])
        self.model = keras.models.load_model(info.run_dir / "model.keras", compile=False)
        self.layers = [l for l in self.model.layers if not isinstance(l, keras.layers.InputLayer)]
        self.is_image = self.spec["input"] == "image"
        if self.is_image:
            self._setup_cnn()
        else:
            self.feature_params = info.config["feature_params"]
            self.img_size = int(self.feature_params["img_size"])
        # chạy nóng một lần để lần dự đoán đầu tiên không bị chậm
        self._warm = False

    # ---------------------------------------------------------------- CNN
    def _setup_cnn(self) -> None:
        keras = self.keras
        backbone = next((l for l in self.layers if isinstance(l, keras.Model)), None)
        self.backbone = backbone
        target_size = self.img_size // 8
        if backbone is not None:              # transfer learning: Grad-CAM tại đầu ra backbone
            self.cam_layer = backbone
            mid = None
            for layer in backbone.layers:
                shape = getattr(layer, "output", None)
                shape = getattr(shape, "shape", None)
                if shape is not None and len(shape) == 4 and shape[1] == target_size:
                    mid = layer
            self.feature_model = keras.Model(backbone.inputs, mid.output) if mid is not None else None
            self.feature_layer_name = mid.name if mid is not None else None
            self.backbone_out_shape = tuple(backbone.output.shape[1:])
        else:                                 # CNN tự thiết kế: lớp kích hoạt 4D cuối cùng
            pools = (keras.layers.MaxPooling2D, keras.layers.AveragePooling2D)
            four_d = [l for l in self.layers if len(l.output.shape) == 4]
            self.cam_layer = [l for l in four_d if not isinstance(l, pools)][-1]
            mids = [l for l in four_d if l.output.shape[1] == target_size]
            self.feature_layer_name = mids[-1].name if mids else None
            self.feature_model = None
            self.backbone_out_shape = tuple(self.cam_layer.output.shape[1:])

    def _forward_with_cam(self, x: np.ndarray):
        """Lan truyền thủ công qua chuỗi lớp, ghi lại bản đồ đặc trưng trung gian + gradient Grad-CAM."""
        import tensorflow as tf

        captured = {}
        with tf.GradientTape() as tape:
            h = tf.convert_to_tensor(x)
            features = None
            for layer in self.layers:
                if layer is self.backbone and self.feature_model is not None:
                    captured["mid"] = self.feature_model(h, training=False)
                h = layer(h, training=False)
                if self.feature_layer_name and layer.name == self.feature_layer_name:
                    captured["mid"] = h
                if layer is self.cam_layer:
                    features = h
                    tape.watch(features)
            probs = h
            cls = int(tf.argmax(probs[0]))
            score = probs[0, cls]
        grads = tape.gradient(score, features)
        weights = tf.reduce_mean(grads, axis=(1, 2))                       # (1, C)
        cam = tf.nn.relu(tf.reduce_sum(features * weights[:, None, None, :], axis=-1))[0].numpy()
        cam = cam / (cam.max() + 1e-8) if cam.max() > 0 else cam
        mid = captured.get("mid")
        return probs[0].numpy(), cam, (np.asarray(mid[0]) if mid is not None else None)

    # ---------------------------------------------------------------- dự đoán
    def predict(self, path: str) -> dict:
        from dlcol.preprocessing import preprocess_image, read_image_rgb

        t = {}
        t0 = time.perf_counter()
        original = read_image_rgb(path)
        t["read"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        letterboxed, box = preprocess_image(path, self.cfg["preprocess"])
        t["letterbox"] = time.perf_counter() - t0

        size = self.img_size
        out = {"original_shape": original.shape[:2], "letterbox_size": letterboxed.shape[0], "img_size": size}
        if self.is_image:
            import tensorflow as tf

            t0 = time.perf_counter()
            x = tf.image.resize(letterboxed, (size, size), method="area", antialias=True).numpy()
            model_input = np.clip(x, 0, 255).astype(np.uint8)
            x = x[None].astype(np.float32)                                  # [0, 255]
            t["resize"] = time.perf_counter() - t0

            t0 = time.perf_counter()
            probs, cam, mid = self._forward_with_cam(x)
            t["model"] = time.perf_counter() - t0
            out["feature_maps"] = feature_grid(mid) if mid is not None else None
            out["feature_shape"] = tuple(mid.shape) if mid is not None else None
        else:
            from dlcol.features import content_mask, extract_features, feature_matrix

            t0 = time.perf_counter()
            interp = cv2.INTER_AREA if letterboxed.shape[0] > size else cv2.INTER_CUBIC
            model_input = cv2.resize(letterboxed, (size, size), interpolation=interp)
            mask = content_mask(box["h"], box["w"], size)
            t["resize"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            feats = extract_features(model_input, mask, self.feature_params)
            vec = feature_matrix({k: v[None] for k, v in feats.items()}, self.spec["feature_set"])
            t["features"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            probs = self.M.to_probabilities(self.model.predict(vec, verbose=0), self.spec)[0]
            t["model"] = time.perf_counter() - t0
            gray = cv2.cvtColor(model_input, cv2.COLOR_RGB2GRAY)
            hog = self.feature_params["hog"]
            out["hog_image"] = hog_glyphs(gray, hog["cell"], hog["bins"])
            out["color_chart"] = color_feature_chart(model_input, mask, feats["lab"])
            out["feature_dim"] = int(vec.shape[1])
            cam = None

        t0 = time.perf_counter()
        display = fit_max_side(original)
        if cam is not None:                    # chiếu Grad-CAM (lưới vuông) ngược về vùng ảnh thật
            scale = size / letterboxed.shape[0]
            top, left = round(box["top"] * scale), round(box["left"] * scale)
            hh, ww = max(1, round(box["h"] * scale)), max(1, round(box["w"] * scale))
            cam_full = cv2.resize(cam.astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC)
            cam_content = cam_full[top:top + hh, left:left + ww]
            out["cam_input"] = overlay_cam(model_input, cam_full)
            out["cam_original"] = overlay_cam(display, cam_content)
            out["cam_grid"] = cam.shape
        t["explain"] = time.perf_counter() - t0

        idx = int(np.argmax(probs))
        out.update({
            "original": display, "letterbox": letterboxed, "model_input": model_input,
            "probs": {c: float(p) for c, p in zip(self.classes, probs)},
            "label": self.classes[idx], "confidence": float(probs[idx]), "timings": t,
        })
        return out

    def warmup(self) -> None:
        if self._warm:
            return
        dummy = np.zeros((self.img_size, self.img_size, 3), np.float32)
        if self.is_image:
            self._forward_with_cam(dummy[None])
        self._warm = True
