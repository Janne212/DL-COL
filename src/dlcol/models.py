"""Toàn bộ mô hình thực nghiệm (3 nhóm phương pháp của báo cáo) + hàm dựng tương ứng.

    Nhóm         | Tên (dùng cho --models)              | Mô hình
    -------------|--------------------------------------|---------------------------------------
    handcrafted  | {hsv, lab, hog, combined}_softmax    | Softmax Regression trên đặc trưng thủ công
                 | {hsv, lab, hog, combined}_svm        | SVM tuyến tính đa lớp (hinge Crammer–Singer)
    cnn          | oralcnn_s                            | CNN tự thiết kế — Bảng 2 (src/oralcnn_s.py)
    transfer     | convnext_tiny, efficientnet_b4,      | Backbone ImageNet + GAP -> Dropout -> Dense(3)
                 | densenet121                          |

Mọi mô hình học sâu nhận ảnh có giá trị điểm ảnh GỐC [0, 255] và tự chuẩn hoá bên trong
(OralCNN-S: Rescaling 1/255 như Bảng 2; ConvNeXt/EfficientNet: lớp tiền xử lý có sẵn của Keras;
DenseNet: Rescaling + Normalization theo mean/std ImageNet) -> file ``model.keras`` tự chứa đủ.

Softmax Regression và SVM được cài bằng một lớp Dense trên đặc trưng đã chuẩn hoá (lớp
Normalization học mean/std từ tập train) và huấn luyện bằng CÙNG thiết lập với các mô hình còn lại
(Adam, lr 0.001, batch 32, tối đa 100 epoch, EarlyStopping) nên có lịch sử theo epoch để so sánh.
"""

from __future__ import annotations

import sys

import keras
import numpy as np
from keras import layers, ops, regularizers

from . import PROJECT_ROOT

_FEATURE_NAMES = {"hsv": "HSV hist", "lab": "Lab moments", "hog": "HOG", "combined": "Kết hợp"}
_CLASSIFIER_NAMES = {"softmax": "Softmax", "svm": "SVM"}
_TRANSFER = {
    "convnext_tiny": "ConvNeXt-Tiny",
    "efficientnet_b4": "EfficientNet-B4",
    "densenet121": "DenseNet-121",
}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def model_spec(name: str) -> dict:
    """Mô tả một mô hình theo tên: nhóm, tên hiển thị, loại đầu vào, đầu ra (xác suất / điểm)."""
    if name == "oralcnn_s":
        return {"name": name, "group": "cnn", "display": "OralCNN-S", "input": "image", "output": "proba"}
    if name in _TRANSFER:
        return {"name": name, "group": "transfer", "display": _TRANSFER[name], "input": "image",
                "output": "proba", "arch": name}
    feature, _, classifier = name.rpartition("_")
    if feature in _FEATURE_NAMES and classifier in _CLASSIFIER_NAMES:
        return {"name": name, "group": "handcrafted", "input": "features",
                "display": f"{_FEATURE_NAMES[feature]} + {_CLASSIFIER_NAMES[classifier]}",
                "feature_set": feature, "classifier": classifier,
                # SVM trả về điểm quyết định; xác suất = softmax(điểm) khi đánh giá.
                "output": "scores" if classifier == "svm" else "proba"}
    raise ValueError(f"Không có mô hình '{name}'.")


def to_probabilities(outputs: np.ndarray, spec: dict) -> np.ndarray:
    """Đầu ra mô hình -> vector xác suất từng lớp (softmax cho điểm SVM)."""
    outputs = np.asarray(outputs, dtype=np.float64)
    if spec["output"] == "scores":
        z = outputs - outputs.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)
    return outputs


# ----------------------------------------------------------------------------- loss
@keras.saving.register_keras_serializable(package="dlcol")
def multiclass_hinge(y_true, y_pred):
    """Hinge đa lớp Crammer–Singer cho nhãn nguyên: max(0, 1 + max_{j≠y} s_j − s_y)."""
    y_true = ops.cast(ops.reshape(y_true, (-1,)), "int32")
    onehot = ops.one_hot(y_true, ops.shape(y_pred)[-1], dtype=y_pred.dtype)
    true_score = ops.sum(y_pred * onehot, axis=-1)
    other_best = ops.max(ops.where(onehot > 0, ops.full_like(y_pred, -1e9), y_pred), axis=-1)
    return ops.maximum(0.0, 1.0 + other_best - true_score)


def loss_for(spec: dict):
    return multiclass_hinge if spec["output"] == "scores" else "sparse_categorical_crossentropy"


def compile_model(model: keras.Model, spec: dict, learning_rate: float) -> keras.Model:
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                  loss=loss_for(spec),
                  metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")])
    return model


# ----------------------------------------------------------------------------- nhóm 1
@keras.saving.register_keras_serializable(package="dlcol")
class ClipValues(layers.Layer):
    """Chặn giá trị trong [-limit, limit] (winsorize z-score)."""

    def __init__(self, limit: float = 5.0, **kwargs):
        super().__init__(**kwargs)
        self.limit = float(limit)

    def call(self, inputs):
        return ops.clip(inputs, -self.limit, self.limit)

    def get_config(self):
        return {**super().get_config(), "limit": self.limit}


def build_feature_classifier(spec: dict, x_train: np.ndarray, num_classes: int, l2: float,
                             zscore_clip: float = 5.0) -> keras.Model:
    """Chuẩn hoá z-score (mean/std của tập train) -> chặn ±``zscore_clip`` -> Dense(num_classes).

    softmax: kích hoạt softmax + cross-entropy  (= Softmax Regression / hồi quy logistic đa lớp)
    svm    : đầu ra tuyến tính + hinge đa lớp + L2 (= SVM tuyến tính đa lớp, lề mềm)

    Bin histogram gần như rỗng ở tập train có độ lệch chuẩn ≈ 0: chia cho nó sẽ phóng đại giá trị
    ở val/test lên hàng nghìn lần. Vì vậy chiều có phương sai ≈ 0 giữ nguyên thang đo (variance=1)
    và z-score được chặn trong [-5, 5].
    """
    x_train = np.asarray(x_train, dtype=np.float64)
    mean, var = x_train.mean(0), x_train.var(0)
    var = np.where(var < 1e-12, 1.0, var)
    inputs = keras.Input(shape=(x_train.shape[1],), name="features")
    x = layers.Normalization(axis=-1, mean=mean.astype(np.float32), variance=var.astype(np.float32),
                             name="standardize")(inputs)
    if zscore_clip:
        x = ClipValues(zscore_clip, name="clip_zscore")(x)
    activation = "softmax" if spec["classifier"] == "softmax" else None
    outputs = layers.Dense(num_classes, activation=activation, kernel_regularizer=regularizers.L2(l2),
                           name=spec["classifier"])(x)
    return keras.Model(inputs, outputs, name=spec["name"])


# ----------------------------------------------------------------------------- nhóm 2
def build_oralcnn(img_size: int, num_classes: int, use_bn: bool = True, use_dropout: bool = True) -> keras.Model:
    """OralCNN-S đúng Bảng 2 (299.123 tham số) — dựng bằng ``src/oralcnn_s.py``."""
    src = str(PROJECT_ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from oralcnn_s import build_oralcnn_s

    return build_oralcnn_s(img_size=img_size, num_classes=num_classes, use_bn=use_bn, use_dropout=use_dropout)


# ----------------------------------------------------------------------------- nhóm 3
def build_transfer(arch: str, img_size: int, num_classes: int, weights: str | None = "imagenet",
                   dropout: float = 0.3, freeze_backbone: bool = True) -> keras.Model:
    """Backbone ImageNet (không có top) -> GAP -> Dropout -> Dense(num_classes, softmax).

    Backbone luôn được gọi với ``training=False`` để BatchNorm giữ thống kê ImageNet, kể cả khi
    mở băng ở giai đoạn tinh chỉnh (khuyến nghị của Keras cho transfer learning).
    """
    weights = None if weights in (None, "none", "None") else weights
    shape = (img_size, img_size, 3)
    inputs = keras.Input(shape=shape, name="image")          # điểm ảnh [0, 255]
    x = inputs
    if arch == "convnext_tiny":
        base = keras.applications.ConvNeXtTiny(include_top=False, weights=weights, input_shape=shape,
                                               include_preprocessing=True)
    elif arch == "efficientnet_b4":
        base = keras.applications.EfficientNetB4(include_top=False, weights=weights, input_shape=shape)
    elif arch == "densenet121":
        base = keras.applications.DenseNet121(include_top=False, weights=weights, input_shape=shape)
        x = layers.Rescaling(1.0 / 255, name="rescale")(x)
        x = layers.Normalization(mean=list(IMAGENET_MEAN), variance=[s ** 2 for s in IMAGENET_STD],
                                 name="imagenet_norm")(x)
    else:
        raise ValueError(f"Kiến trúc transfer không hỗ trợ: {arch}")
    base.trainable = not freeze_backbone
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="head_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return keras.Model(inputs, outputs, name=arch)


def backbone_of(model: keras.Model) -> keras.Model:
    for layer in model.layers:
        if isinstance(layer, keras.Model):
            return layer
    raise ValueError("Mô hình không có backbone lồng bên trong.")


def unfreeze_last_layers(model: keras.Model, n_layers: int) -> int:
    """Mở băng ``n_layers`` lớp cuối của backbone (BatchNorm vẫn đóng băng). Trả về số lớp mở."""
    base = backbone_of(model)
    base.trainable = True
    opened = 0
    for i, layer in enumerate(base.layers):
        trainable = i >= len(base.layers) - n_layers and not isinstance(layer, layers.BatchNormalization)
        layer.trainable = trainable
        opened += int(trainable and bool(layer.weights))
    return opened


def build_model(spec: dict, exp_cfg: dict, num_classes: int, img_size: int,
                x_train: np.ndarray | None = None) -> keras.Model:
    """Dựng mô hình (chưa compile) theo ``spec`` và configs/experiments.yaml."""
    if spec["group"] == "handcrafted":
        hc = exp_cfg["handcrafted"]
        return build_feature_classifier(spec, x_train, num_classes, float(hc["l2"]),
                                        float(hc.get("zscore_clip", 5.0) or 0))
    if spec["group"] == "cnn":
        cnn = exp_cfg.get("cnn", {})
        return build_oralcnn(img_size, num_classes, cnn.get("use_bn", True), cnn.get("use_dropout", True))
    tl = exp_cfg["transfer"]
    return build_transfer(spec["arch"], img_size, num_classes, tl.get("weights", "imagenet"),
                          float(tl.get("head_dropout", 0.3)), bool(tl.get("freeze_backbone", True)))


def count_params(model: keras.Model) -> tuple[int, int]:
    """(tổng số tham số, số tham số huấn luyện được)."""
    trainable = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    return int(model.count_params()), trainable
