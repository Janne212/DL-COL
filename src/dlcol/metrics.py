"""Độ đo đánh giá, lịch sử theo epoch và danh sách ảnh bị phân loại nhầm.

Độ đo (mục "Độ đo đánh giá" của báo cáo): Accuracy, Precision, Recall, F1-score (macro, weighted
và từng lớp), AUC-ROC (one-vs-rest, từng lớp + macro). Bổ sung cho bối cảnh y khoa (bỏ sót tổn
thương nguy hiểm hơn chẩn đoán nhầm):
    specificity_<lớp>     TN / (TN + FP) của từng lớp
    lesion_sensitivity    tỉ lệ ảnh OPMD/OC được dự đoán KHÁC Normal (không bị bỏ sót)
    lesion_specificity    tỉ lệ ảnh Normal được dự đoán đúng là Normal
    balanced_accuracy     trung bình recall các lớp (= macro recall)
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score

try:  # callback chỉ cần khi huấn luyện; phần tính độ đo dùng được không cần Keras
    import keras

    _CallbackBase = keras.callbacks.Callback
except ImportError:  # pragma: no cover
    keras = None
    _CallbackBase = object


def _safe_auc(y_true_bin: np.ndarray, score: np.ndarray) -> float:
    if y_true_bin.min() == y_true_bin.max():     # lớp không có mặt (hoặc chỉ có nó) -> không xác định
        return float("nan")
    return float(roc_auc_score(y_true_bin, score))


def classification_metrics(y_true: np.ndarray, proba: np.ndarray, classes: list[str]) -> dict:
    """Mọi độ đo cho một tập. ``proba``: (n, K) xác suất; nhãn dự đoán = argmax."""
    y_true = np.asarray(y_true, dtype=int)
    proba = np.asarray(proba, dtype=float)
    y_pred = proba.argmax(1)
    labels = list(range(len(classes)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    present = s > 0                              # macro chỉ trên các lớp có mặt trong tập
    out = {
        "n": int(len(y_true)),
        "accuracy": float((y_pred == y_true).mean()) if len(y_true) else float("nan"),
        "balanced_accuracy": float(r[present].mean()) if present.any() else float("nan"),
        "macro_precision": float(p[present].mean()) if present.any() else float("nan"),
        "macro_recall": float(r[present].mean()) if present.any() else float("nan"),
        "macro_f1": float(f[present].mean()) if present.any() else float("nan"),
        "weighted_precision": float(np.average(p, weights=s)) if s.sum() else float("nan"),
        "weighted_recall": float(np.average(r, weights=s)) if s.sum() else float("nan"),
        "weighted_f1": float(np.average(f, weights=s)) if s.sum() else float("nan"),
    }
    aucs = []
    for k, name in enumerate(classes):
        tp = cm[k, k]
        fp = cm[:, k].sum() - tp
        fn = cm[k, :].sum() - tp
        tn = cm.sum() - tp - fp - fn
        auc = _safe_auc((y_true == k).astype(int), proba[:, k])
        aucs.append(auc)
        out.update({
            f"precision_{name}": float(p[k]),
            f"recall_{name}": float(r[k]),
            f"f1_{name}": float(f[k]),
            f"specificity_{name}": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
            f"auc_{name}": auc,
            f"support_{name}": int(s[k]),
        })
    out["auc_macro"] = float(np.nanmean(aucs)) if not np.all(np.isnan(aucs)) else float("nan")
    lesion = y_true > 0
    out["lesion_sensitivity"] = float((y_pred[lesion] > 0).mean()) if lesion.any() else float("nan")
    out["lesion_specificity"] = float((y_pred[~lesion] == 0).mean()) if (~lesion).any() else float("nan")
    out["confusion_matrix"] = cm.tolist()
    return out


# Độ đo theo dõi mỗi epoch trên tập val (tiền tố ``val_`` trong history.csv).
EPOCH_KEYS = ("macro_precision", "macro_recall", "macro_f1", "balanced_accuracy", "auc_macro",
              "lesion_sensitivity", "weighted_f1")
EPOCH_CLASS_KEYS = ("precision", "recall", "f1")


def epoch_metrics(y_true: np.ndarray, proba: np.ndarray, classes: list[str]) -> dict:
    m = classification_metrics(y_true, proba, classes)
    row = {f"val_{k}": m[k] for k in EPOCH_KEYS}
    for key in EPOCH_CLASS_KEYS:
        row.update({f"val_{key}_{c}": m[f"{key}_{c}"] for c in classes})
    return row


def predictions_frame(df: pd.DataFrame, proba: np.ndarray, classes: list[str]) -> pd.DataFrame:
    """Dự đoán từng ảnh: nhãn thật/dự đoán, xác suất từng lớp, loại lỗi."""
    y_pred = proba.argmax(1)
    true_idx = df["label"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    out = pd.DataFrame({
        "filename": df["filename"].to_numpy(),
        "patient_id": df["patient_id"].to_numpy(),
        "label": df["label"].to_numpy(),
        "pred": np.array(classes)[y_pred],
    })
    out["correct"] = out["label"] == out["pred"]
    for k, c in enumerate(classes):
        out[f"prob_{c}"] = proba[:, k].round(6)
    out["confidence"] = proba.max(1).round(6)                         # xác suất của lớp dự đoán
    out["prob_true"] = proba[np.arange(len(df)), true_idx].round(6)   # xác suất của lớp đúng
    out["error_type"] = np.where(out["correct"], "", out["label"] + "→" + out["pred"])
    # Bỏ sót tổn thương: ảnh OPMD/OC bị đoán là Normal (lỗi nặng nhất trong sàng lọc).
    out["missed_lesion"] = (true_idx > 0) & (y_pred == 0)
    out["processed_path"] = df["processed_path"].to_numpy()
    out["source_path"] = df["source_path"].to_numpy()
    return out


def misclassified_frame(pred: pd.DataFrame) -> pd.DataFrame:
    """Các ảnh bị nhầm, sắp theo mức nghiêm trọng: bỏ sót tổn thương trước, rồi độ tự tin giảm dần."""
    wrong = pred[~pred["correct"]].copy()
    return wrong.sort_values(["missed_lesion", "label", "confidence"], ascending=[False, True, False])


class EpochMetricsLogger(_CallbackBase):
    """Sau mỗi epoch: dự đoán tập val, tính độ đo, GHI NGAY một dòng vào ``history.csv``.

    Ghi theo từng epoch nên lần chạy bị dừng giữa chừng vẫn còn lịch sử. Gồm: loss/accuracy của
    train (theo batch tăng cường) và val (Keras), các độ đo ở ``EPOCH_KEYS`` trên val, learning rate,
    thời gian epoch, giai đoạn huấn luyện (``stage``: train | finetune).
    """

    def __init__(self, val_inputs, y_val: np.ndarray, classes: list[str], csv_path: Path,
                 to_proba, stage: str = "train", rows: list | None = None, epoch_offset: int = 0):
        super().__init__()
        self.val_inputs = val_inputs
        self.y_val = np.asarray(y_val)
        self.classes = classes
        self.csv_path = Path(csv_path)
        self.to_proba = to_proba
        self.stage = stage
        self.rows = rows if rows is not None else []
        self.epoch_offset = epoch_offset
        self._start = 0.0

    def on_epoch_begin(self, epoch, logs=None):
        self._start = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        logs = dict(logs or {})
        proba = self.to_proba(self.model.predict(self.val_inputs, verbose=0))
        lr = self.model.optimizer.learning_rate
        row = {"epoch": self.epoch_offset + epoch + 1, "stage": self.stage,
               **{k: float(v) for k, v in logs.items()},
               **epoch_metrics(self.y_val, proba, self.classes),
               "lr": float(keras.ops.convert_to_numpy(lr)),
               "epoch_time_s": round(time.perf_counter() - self._start, 3)}
        self.rows.append(row)
        pd.DataFrame(self.rows).to_csv(self.csv_path, index=False, encoding="utf-8")
